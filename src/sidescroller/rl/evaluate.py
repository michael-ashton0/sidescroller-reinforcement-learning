"""Reproducible headless policy comparison; never trains or updates weights."""
import argparse
from dataclasses import replace
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import torch

from sidescroller.env import ShooterEnv
from sidescroller.experiments.config import load_config
from sidescroller.experiments.runs import git_state, write_json
from sidescroller.rl.model import DQN
from sidescroller.rl.policy import load_policy, select_action
from sidescroller.settings import TILEMAP
from sidescroller.observations import MODES, BASELINE_NAMES, observation_metadata, observation_space

ACTION_NAMES = ['left', 'right', 'jump', 'jump_left', 'jump_right', 'shoot', 'throw']
OBSERVATION_NAMES = BASELINE_NAMES


def state_snapshot(env, observation):
    p = env.game.player
    row = p.rect.centery // TILEMAP.TILE_SIZE
    col = p.rect.centerx // TILEMAP.TILE_SIZE + 1
    data = env.game.world_data
    probes = [dict(row=r, col=col, tile=(data[r][col] if
              0 <= r < len(data) and 0 <= col < len(data[r]) else None))
              for r in (row, row + 1)]
    return dict(position=[p.rect.centerx, p.rect.centery],
                velocity=[float(p.vel_x * p.direction.value), float(p.vel_y)],
                displacement=[getattr(p, 'dx', 0), getattr(p, 'dy', 0)], in_air=bool(p.in_air),
                health=p.health, observation=observation.tolist(), terrain_probes=probes)


def evaluate_episode(env, model, seed, epsilon=0.0, trajectory=None, policy_id='policy'):
    observation, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    total_return = 0.0
    counts = [0] * env.action_space.n
    explored = 0
    max_progress = 0
    start_x = env.game.player.rect.centerx
    initial_exit_dx = float(observation[0])
    while True:
        before = state_snapshot(env, observation) if trajectory is not None else None
        action, q_values, exploratory = select_action(model, observation, rng, epsilon,
                                                     env.action_space.n)
        observation, reward, terminated, truncated, info = env.step(action)
        counts[action] += 1
        explored += int(exploratory)
        total_return += reward
        progress = env.game.player.rect.centerx - start_x
        max_progress = max(max_progress, progress)
        if trajectory is not None:
            record = dict(policy=policy_id, seed=seed, step=env.step_count,
                          before=before, action=action, q_values=q_values,
                          exploratory=exploratory, reward=reward,
                          after=state_snapshot(env, observation),
                          terminated=bool(terminated), truncated=bool(truncated), **info)
            trajectory.write(json.dumps(record, allow_nan=False) + '\n')
        if terminated or truncated:
            return dict(policy=policy_id, seed=seed, outcome=info['outcome'],
                        level_complete=info['level_complete'], alive=info['alive'],
                        terminated=bool(terminated), truncated=bool(truncated),
                        termination_causes=info['termination_causes'],
                        steps=env.step_count, episode_return=total_return,
                        final_progress_px=progress, max_progress_px=max_progress,
                        max_progress_fraction=(max_progress / initial_exit_dx
                                               if initial_exit_dx > 0 else None),
                        final_exit_dx=float(observation[0]),
                        action_counts=counts, exploratory_actions=explored)


def summarize(episodes):
    outcomes = Counter(e['outcome'] for e in episodes)
    causes = Counter(c for e in episodes for c in e['termination_causes'])
    counts = [sum(e['action_counts'][i] for e in episodes) for i in range(7)]
    summary = dict(policy=episodes[0]['policy'], episodes=len(episodes),
                   successes=outcomes['success'], deaths=outcomes['death'],
                   truncations=outcomes['truncation'],
                   success_rate=outcomes['success'] / len(episodes),
                   termination_causes=dict(causes), action_counts=counts,
                   action_distribution=[n / sum(counts) for n in counts])
    for field in ('steps', 'episode_return', 'final_progress_px', 'max_progress_px',
                  'max_progress_fraction'):
        values = [e[field] for e in episodes if e[field] is not None]
        summary['mean_' + field] = float(np.mean(values)) if values else None
    summary['std_return'] = float(np.std([e['episode_return'] for e in episodes]))
    return summary


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def comparison_text(summaries):
    lines = ['Policy | Success | Death | Truncated | Mean progress px (max) | Mean steps | Mean return | Right %',
             '--- | --- | --- | --- | --- | --- | --- | ---']
    for s in summaries:
        lines.append(f"{s['policy']} | {s['successes']}/{s['episodes']} ({s['success_rate']:.1%}) | "
                     f"{s['deaths']} | {s['truncations']} | {s['mean_max_progress_px']:.1f} | "
                     f"{s['mean_steps']:.1f} | {s['mean_episode_return']:.2f} | "
                     f"{s['action_distribution'][1]:.1%}")
    return '\n'.join(lines) + '\n'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--observation', choices=MODES)
    parser.add_argument('--policy', choices=['random', 'untrained'], action='append', default=[])
    parser.add_argument('--checkpoint', type=Path, action='append', default=[])
    parser.add_argument('--episodes', type=int, help='Default 20, or number of explicit seeds')
    parser.add_argument('--seed', type=int, default=0, help='First consecutive evaluation seed')
    parser.add_argument('--seeds', nargs='+', type=int, help='Explicit unique ordered episode seeds')
    parser.add_argument('--model-seed', type=int, default=0, help='Untrained network initialization')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--selection', choices=['greedy', 'epsilon-greedy'], default='greedy')
    parser.add_argument('--epsilon', type=float, default=0.05)
    parser.add_argument('--trajectories', action='store_true')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    config = load_config(args.config)
    config = replace(config, observation=replace(config.observation,
                     mode=args.observation or config.observation.mode))
    episodes = args.episodes if args.episodes is not None else (len(args.seeds) if args.seeds else 20)
    seeds = args.seeds if args.seeds is not None else list(range(args.seed, args.seed + episodes))
    max_steps = args.max_steps if args.max_steps is not None else config.training.max_steps
    if (episodes <= 0 or len(seeds) != episodes or len(set(seeds)) != episodes
            or any(not 0 <= s < 2**32 for s in seeds) or max_steps <= 0
            or not 0 <= args.epsilon <= 1 or not 0 <= args.model_seed < 2**32):
        parser.error('Require positive episodes/limit, unique uint32 seeds matching episodes, and epsilon in [0,1]')
    epsilon = args.epsilon if args.selection == 'epsilon-greedy' else 0.0
    policies = list(dict.fromkeys(args.policy))
    if not policies and not args.checkpoint:
        policies = ['random', 'untrained']
    specs = [dict(id=p, kind=p) for p in policies]
    for i, path in enumerate(args.checkpoint):
        specs.append(dict(id=f'checkpoint-{i + 1}:{path.name}', kind='checkpoint',
                          path=str(path.resolve()), sha256=sha256(path)))
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.training.torch_threads)
    # CPU is deliberate: comparisons use a fixed inference backend.
    metadata = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    git=git_state(), python=platform.python_version(),
                    platform=platform.platform(),
                    dependencies={name: importlib.metadata.version(name) for name in
                                  ('numpy', 'pygame', 'gymnasium', 'torch')},
                    config=config.resolved(), seeds=seeds, max_steps=max_steps,
                    selection=args.selection, effective_epsilon=epsilon,
                    model_seed=args.model_seed, device='cpu', policies=specs,
                    action_names=ACTION_NAMES, observation_names=observation_metadata(config.observation.mode)['feature_names'],
                    observation=observation_metadata(config.observation.mode),
                    source_sha256={str(p.relative_to(Path(__file__).parents[1])): sha256(p)
                                   for p in sorted(Path(__file__).parents[1].rglob('*.py'))},
                    level_sha256={p.name: sha256(p) for p in
                                  sorted((Path(__file__).parents[1] / 'assets/levels').glob('*.csv'))})
    write_json(args.output / 'suite.json', metadata)
    all_episodes, summaries = [], []
    for spec in specs:
        torch.manual_seed(args.model_seed)
        model = (load_policy(spec['path'], observation_mode=config.observation.mode) if spec['kind'] == 'checkpoint' else
                 DQN(observation_space(config.observation.mode).shape[0], 7).eval() if spec['kind'] == 'untrained' else None)
        env = ShooterEnv(max_episode_steps=max_steps, reward_settings=config.reward,
                         observation_mode=config.observation.mode)
        stream = None
        try:
            if args.trajectories:
                index = len(summaries)
                stream = (args.output / f'trajectory-{index}.jsonl').open('w')
            records = [evaluate_episode(env, model, seed, epsilon, stream, spec['id']) for seed in seeds]
            all_episodes.extend(records)
            summaries.append(summarize(records))
        finally:
            if stream is not None:
                stream.close()
            env.close()
    write_json(args.output / 'results.json', dict(episodes=all_episodes, summaries=summaries))
    write_csv(args.output / 'episodes.csv', all_episodes)
    write_csv(args.output / 'comparison.csv', summaries)
    report = comparison_text(summaries)
    (args.output / 'comparison.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()

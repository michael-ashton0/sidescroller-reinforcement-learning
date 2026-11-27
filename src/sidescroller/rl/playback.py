"""Visualize weights, a saved training run, or an exact evaluation trajectory."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pygame
from pygame._sdl2.video import Window
import torch

from sidescroller.env import ShooterEnv
from sidescroller.experiments.config import load_config, saved_config
from sidescroller.rl.model import DQN
from sidescroller.rl.policy import load_policy, select_action
from sidescroller.settings import FPS
from sidescroller.observations import MODES, observation_space


def show_playback_window():
    """Raise the SDL window; command-line launches can otherwise stay behind apps."""
    driver = pygame.display.get_driver()
    print(f'Display driver: {driver}', flush=True)
    if driver in ('dummy', 'offscreen'):
        print('No visible window with this display driver. Run playback from a desktop terminal '
              'with SDL_VIDEODRIVER unset: env -u SDL_VIDEODRIVER sidescroller-play --run RUN_DIRECTORY',
              flush=True)
        return
    pygame.display.set_caption('Sidescroller policy playback')
    window = Window.from_display_module()
    window.show()
    try:
        window.focus()
    except pygame.error as exc:
        # Window managers may reject focus requests; continue rendering the window.
        print(f'Could not focus playback window: {exc}', flush=True)
    return window


def visualize_episode(model=None, device='cpu', config=None, *, epsilon=0.0,
                      records=None, random_policy=False, fps=FPS):
    config = config or load_config()
    if model is None and records is None and not random_policy:
        torch.manual_seed(config.training.seed)
        model = DQN(observation_space(config.observation.mode).shape[0], 7)
    if model is not None:
        model.to(device).eval()
    env = ShooterEnv(render_mode='human', max_episode_steps=config.training.max_steps,
                     reward_settings=config.reward, observation_mode=config.observation.mode)
    clock = pygame.time.Clock()
    total_reward = 0.0
    try:
        state, info = env.reset(seed=config.training.seed)
        env.render()
        # SDL window events can reference this wrapper; retain it through env.close().
        playback_window = show_playback_window()
        rng = np.random.default_rng(config.training.seed)
        step = 0
        while True:
            if any(event.type == pygame.QUIT or
                   (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
                   for event in pygame.event.get()):
                print('Outcome: user_aborted (replay verification incomplete)')
                return total_reward
            if records is not None:
                if step >= len(records):
                    raise ValueError('Trajectory ended before environment episode')
                record = records[step]
                if record['step'] != step + 1:
                    raise ValueError('Trajectory steps must be consecutive from 1')
                np.testing.assert_array_equal(state, record['before']['observation'])
                action = record['action']
            else:
                action, _, _ = select_action(model, state, rng, epsilon)
            state, reward, terminal, truncated, info = env.step(action)
            step += 1
            total_reward += reward
            if records is not None:
                np.testing.assert_array_equal(state, record['after']['observation'])
                if (reward != record['reward'] or terminal != record['terminated']
                        or truncated != record['truncated']):
                    raise ValueError(f'Replay diverged at step {step}')
            env.render()
            if fps:
                clock.tick(fps)
            if terminal or truncated:
                if records is not None and step != len(records):
                    raise ValueError('Environment ended before trajectory')
                print(f"Outcome: {info['outcome']}; causes: {info['termination_causes']}; "
                      f"steps: {step}; return: {total_reward}")
                if records is not None:
                    print('Verified recorded actions, observations, rewards and ending flags')
                return total_reward
    finally:
        env.close()


def main(model_path, config=None, **kwargs):
    config = config or load_config()
    return visualize_episode(load_policy(model_path, config.training.device, config.observation.mode),
                             config.training.device, config, **kwargs)


def evaluation_replay(directory, policy_id, seed):
    """Replay recorded actions without needing the checkpoint or policy RNG."""
    directory = Path(directory)
    suite = json.loads((directory / 'suite.json').read_text())
    if seed not in suite['seeds']:
        raise ValueError('Seed is not in the recorded suite')
    indexes = [i for i, p in enumerate(suite['policies']) if p['id'] == policy_id]
    if len(indexes) != 1:
        raise ValueError('Choose a policy ID from suite.json: ' +
                         ', '.join(p['id'] for p in suite['policies']))
    path = directory / f'trajectory-{indexes[0]}.jsonl'
    if not path.exists():
        raise ValueError('No trajectory recorded; rerun evaluation with --trajectories')
    with path.open() as stream:
        records = [r for line in stream if (r := json.loads(line))['seed'] == seed]
    if not records or any(r['policy'] != policy_id for r in records):
        raise ValueError('Missing or inconsistent trajectory')
    config = saved_config(suite['config'])
    config = replace(config, training=replace(config.training, seed=seed, episodes=1,
                                              max_steps=suite['max_steps'], device='cpu'))
    return config, records


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_path', nargs='?', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path, help='Training directory: restore config and final weights')
    source.add_argument('--evaluation', type=Path, help='Evaluation directory: replay recorded actions')
    parser.add_argument('--policy', help='Exact policy ID in suite.json')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--observation', choices=MODES)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--fps', type=int, default=FPS, help='0 runs without frame pacing')
    args = parser.parse_args()
    try:
        if args.fps < 0:
            raise ValueError('fps must be nonnegative')
        if args.evaluation:
            if (args.model_path or args.run or args.config or args.max_steps is not None
                    or args.observation is not None or args.epsilon is not None or args.policy is None or args.seed is None):
                raise ValueError('Evaluation replay requires --policy and --seed; settings come from the suite')
            config, records = evaluation_replay(args.evaluation, args.policy, args.seed)
            visualize_episode(config=config, records=records, fps=args.fps)
        else:
            if args.policy or (args.run and (args.model_path or args.config)):
                raise ValueError('Use a weights path with --config, or --run; --policy requires --evaluation')
            if args.run:
                config = saved_config(json.loads((args.run / 'config.json').read_text()))
                path = args.run / 'checkpoints/final.pt'
            else:
                if args.model_path is None:
                    raise ValueError('Supply a weights path, --run, or --evaluation')
                config, path = load_config(args.config), args.model_path
            if args.observation:
                config = replace(config, observation=replace(config.observation, mode=args.observation))
            changes = {k: v for k, v in dict(seed=args.seed, max_steps=args.max_steps).items() if v is not None}
            config = replace(config, training=replace(config.training, episodes=1, **changes))
            epsilon = args.epsilon if args.epsilon is not None else 0.0
            if not 0 <= epsilon <= 1:
                raise ValueError('epsilon must be in [0, 1]')
            print(f'Weights: {path}; seed: {config.training.seed}; epsilon: {epsilon}; '
                  f'limit: {config.training.max_steps}')
            main(path, config, epsilon=epsilon, fps=args.fps)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        pygame.quit()


if __name__ == '__main__':
    cli()

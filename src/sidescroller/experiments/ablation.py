"""Plan or run the fixed-budget observation ablation, separately from CI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from dataclasses import replace

from sidescroller.experiments.config import load_config, ObservationSettings
from sidescroller.experiments.runs import write_json
from sidescroller.observations import MODES


KEYS = {'base_config', 'modes', 'training_seeds', 'episodes', 'max_steps',
        'checkpoint_every', 'evaluation_every', 'evaluation_seed', 'evaluation_episodes'}


def plan_study(path, output):
    path, output = Path(path).resolve(), Path(output).resolve()
    with path.open('rb') as stream:
        spec = tomllib.load(stream)
    if set(spec) != KEYS:
        raise ValueError(f'Study must specify exactly: {sorted(KEYS)}')
    modes, seeds = spec['modes'], spec['training_seeds']
    if (not isinstance(modes, list) or set(modes) != set(MODES) or len(modes) != len(MODES)
            or not isinstance(seeds, list) or len(seeds) < 3
            or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError('Use all four modes and at least three unique independent training seeds')
    base_path = (path.parent / spec['base_config']).resolve()
    base = load_config(base_path)
    overrides = {k: spec[k] for k in ('episodes', 'max_steps', 'checkpoint_every',
                                     'evaluation_every', 'evaluation_seed', 'evaluation_episodes')}
    jobs = []
    ranges = []
    for seed in seeds:
        config = replace(base, training=replace(base.training, seed=seed, **overrides))
        t = config.training
        if not t.checkpoint_every or not t.evaluation_every:
            raise ValueError('Study requires periodic checkpoints and evaluation')
        training_range = set(range(seed, seed + t.episodes))
        evaluation_range = set(range(t.evaluation_seed, t.evaluation_seed + t.evaluation_episodes))
        if training_range & evaluation_range or any(training_range & previous for previous in ranges):
            raise ValueError('Training replicate and held-out evaluation seed ranges must be disjoint')
        ranges.append(training_range)
        for mode in modes:
            config = replace(config, observation=ObservationSettings(mode))
            directory = output / f'{mode}-seed-{seed}'
            command = [sys.executable, '-m', 'sidescroller.rl.train', '--config', str(base_path),
                       '--observation', mode, '--seed', str(seed), '--run-dir', str(directory)]
            for key, value in overrides.items():
                command.extend(('--' + key.replace('_', '-'), str(value)))
            jobs.append(dict(mode=mode, seed=seed, run_dir=str(directory), command=command,
                             config=config.resolved()))
    return dict(study=spec, primary_metric='greedy success rate',
                training_replicates=len(seeds), jobs=jobs)


def summarize_study(plan):
    """Retain replicate-level results; aggregate across training seeds, not episodes."""
    import numpy as np
    records = []
    for job in plan['jobs']:
        files = sorted((Path(job['run_dir']) / 'evaluations').glob('episode-*.json'))
        for path in files:
            result = json.loads(path.read_text())
            records.append(dict(mode=job['mode'], training_seed=job['seed'],
                                episode=result['episode'], summary=result['summary']))
    aggregates = []
    for mode, episode in sorted({(r['mode'], r['episode']) for r in records}):
        group = [r for r in records if r['mode'] == mode and r['episode'] == episode]
        rates = [r['summary']['success_rate'] for r in group]
        aggregates.append(dict(mode=mode, episode=episode, training_replicates=len(group),
                               mean_success_rate=float(np.mean(rates)),
                               std_success_rate=float(np.std(rates, ddof=1)) if len(group) > 1 else None,
                               complete=len(group) == plan['training_replicates']))
    return dict(replicates=records, aggregates=aggregates,
                note='Primary comparison is final milestone across independent training seeds; '
                     'evaluation episodes share one fixed level. Inspect replicate spread and secondary metrics.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/observations-ablation.toml'))
    parser.add_argument('--output', type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true', help='Launch long sequential training jobs')
    action.add_argument('--summarize', action='store_true', help='Summarize an existing saved study')
    args = parser.parse_args()
    if args.summarize:
        plan = json.loads((args.output / 'study.json').read_text())
        result = summarize_study(plan)
        write_json(args.output / 'comparison.json', result)
        print(json.dumps(result, indent=2))
        return
    plan = plan_study(args.plan, args.output)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'study.json', plan)
    for job in plan['jobs']:
        subprocess.run(job['command'], check=True)
    write_json(args.output / 'comparison.json', summarize_study(plan))


if __name__ == '__main__':
    main()

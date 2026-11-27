"""Representation geometry, compatibility and controlled-training regressions."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
import numpy as np
import torch
from sidescroller.env import ShooterEnv
from sidescroller.experiments.config import ExperimentConfig, ObservationSettings, saved_config
from sidescroller.observations import MODES, observation_metadata, terrain_features
from sidescroller.rl.model import DQN
from sidescroller.rl.policy import save_policy, load_policy
from sidescroller.rl.evaluate import evaluate_episode
from sidescroller.rl.playback import visualize_episode
from sidescroller.settings import Direction, TILEMAP


class ObservationTests(unittest.TestCase):
    def test_all_modes_reset_and_baseline_prefix(self):
        expected = None
        for mode in MODES:
            with self.subTest(mode=mode):
                env = ShooterEnv(observation_mode=mode, max_episode_steps=30)
                try:
                    first, _ = env.reset(seed=37)
                    if expected is None:
                        expected = first
                    np.testing.assert_array_equal(first[:9], expected)
                    self.assertTrue(env.observation_space.contains(first))
                    self.assertEqual(len(first), observation_metadata(mode)['dimension'])
                    actions = [1, 4, 0, 2, 5] * 4
                    sequence = [env.step(action)[0] for action in actions]
                    again, _ = env.reset(seed=37)
                    np.testing.assert_array_equal(first, again)
                    for action, obs in zip(actions, sequence):
                        actual = env.step(action)[0]
                        np.testing.assert_array_equal(actual, obs)
                        self.assertTrue(env.observation_space.contains(actual))
                finally:
                    env.close()

    def test_motion_signed_velocity_and_air_ground_transitions(self):
        env = ShooterEnv(observation_mode='motion', max_episode_steps=100)
        try:
            obs, _ = env.reset(seed=1)
            self.assertEqual(obs[-1], 0)  # Engine spawns airborne.
            for _ in range(40):
                obs, _, term, trunc, _ = env.step(5)
                if obs[-1]:
                    break
            self.assertEqual(obs[-1], 1)
            self.assertEqual(obs[-2], 0)
            obs, *_ = env.step(4)
            self.assertEqual(obs[-1], 0)
            self.assertLess(obs[-2], 0)
            self.assertGreater(obs[-3], 0)
            saw_falling = False
            for _ in range(60):
                obs, *_ = env.step(5)
                saw_falling |= obs[-2] > 0
                if obs[-1]:
                    break
            self.assertTrue(saw_falling)
            self.assertEqual(obs[-1], 1)
            p = env.game.player
            p.vel_x = 3.5
            p.direction = Direction.LEFT
            self.assertEqual(env._get_observation()[0][-3], -3.5)
        finally:
            env.close()

    def test_geometry_support_gap_water_obstacle_and_occlusion(self):
        env = ShooterEnv(observation_mode='terrain')
        try:
            env.reset(seed=0)
            size = TILEMAP.TILE_SIZE
            env.game.world_data = [[-1] * 12 for _ in range(10)]
            p = env.game.player
            p.rect.update(2 * size, 2 * size, size, 2 * size)
            data = env.game.world_data
            def probe():
                return np.array(terrain_features(env.game)).reshape(4, 6)
            empty_observation = env._get_observation()[0]
            empty = probe()
            self.assertEqual(empty[1].tolist(), [1, 0, 0, 0, 1, 1])
            data[4][3] = 0  # Exactly at feet and immediately outside right edge.
            solid_observation = env._get_observation()[0]
            np.testing.assert_array_equal(empty_observation[:9], solid_observation[:9])
            self.assertFalse(np.array_equal(empty_observation, solid_observation))
            solid = probe()
            self.assertEqual(solid[1].tolist(), [1, 0, 1, 0, 0, 0])
            data[4][3] = 9
            self.assertEqual(probe()[1].tolist(), [1, 0, 0, 1, 1, 0])
            data[4][3] = 0
            data[5][3] = 9
            self.assertEqual(probe()[1, 3], 0)  # Water behind solid is occluded.
            data[3][3] = 0
            self.assertEqual(probe()[1, 1], 1)  # Body-level obstacle.
            data[3][3] = -1
            data[4][3] = -1
            data[5][3] = -1
            data[7][3] = 0
            self.assertEqual(probe()[1, 5], .75)
            data[7][3] = -1
            data[8][3] = 0
            self.assertEqual(probe()[1, 2], 0)  # At exclusive horizon, invisible.
            # Air flag does not overwrite measured geometry; raising feet changes depth.
            data[4][3] = 0
            p.in_air = False
            grounded = probe()
            p.in_air = True
            np.testing.assert_array_equal(probe(), grounded)
            p.rect.y -= size
            self.assertEqual(probe()[1, 5], .25)
            p.direction = Direction.LEFT
            self.assertEqual(probe()[1, 5], .25)  # Explicit world-right probes.
        finally:
            env.close()

    def test_boundaries_do_not_wrap_or_clamp(self):
        env = ShooterEnv(observation_mode='motion_terrain')
        try:
            env.reset(seed=0)
            size = TILEMAP.TILE_SIZE
            env.game.world_data = [[0] * 5 for _ in range(5)]
            p = env.game.player
            for x, y in [(-3 * size, size), (5 * size, size), (size, -8 * size),
                         (size, 5 * size)]:
                p.rect.update(x, y, size, size)
                probes = np.array(terrain_features(env.game)).reshape(4, 6)
                self.assertEqual(probes[0].tolist(), [0, 0, 0, 0, 1, 1])
                self.assertTrue(((probes >= 0) & (probes <= 1)).all())
        finally:
            env.close()

    def test_checkpoint_representation_is_checked_not_just_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'policy.pt'
            for mode in MODES:
                dim = observation_metadata(mode)['dimension']
                model = DQN(dim, 7)
                save_policy(model, path, mode)
                loaded = load_policy(path, observation_mode=mode)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, loaded.state_dict()[key], rtol=0, atol=0)
                for other in set(MODES) - {mode}:
                    with self.assertRaisesRegex(ValueError, 'representation'):
                        load_policy(path, observation_mode=other)
                payload = torch.load(path, weights_only=True)
                payload['observation']['feature_names'][0] = 'same_shape_wrong_semantics'
                torch.save(payload, path)
                with self.assertRaisesRegex(ValueError, 'representation'):
                    load_policy(path, observation_mode=mode)
            torch.save(DQN(9, 7).state_dict(), path)
            load_policy(path)
            with self.assertRaisesRegex(ValueError, 'Historical'):
                load_policy(path, observation_mode='motion')

    def test_config_metadata_roundtrip_and_historical_defaults(self):
        for mode in MODES:
            config = replace(ExperimentConfig(), observation=ObservationSettings(mode))
            self.assertEqual(saved_config(config.resolved()), config)
            data = config.resolved()
            data['observation_metadata']['scaling'][0] = 'changed'
            with self.assertRaisesRegex(ValueError, 'representation'):
                saved_config(data)
        old = ExperimentConfig().resolved()
        del old['observation']
        del old['observation_metadata']
        self.assertEqual(saved_config(old).observation.mode, 'baseline')
        with self.assertRaises(ValueError):
            replace(ExperimentConfig(), observation=ObservationSettings('unknown'))

    def test_variant_recorded_replay(self):
        for mode in MODES[1:]:
            env = ShooterEnv(observation_mode=mode, max_episode_steps=4)
            stream = io.StringIO()
            try:
                expected = evaluate_episode(env, None, 13, trajectory=stream)
            finally:
                env.close()
            config = replace(ExperimentConfig(), observation=ObservationSettings(mode))
            config = replace(config, training=replace(config.training, seed=13, max_steps=4))
            records = [json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual(visualize_episode(config=config, records=records, fps=0),
                             expected['episode_return'])

    def test_milestones_do_not_change_training(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in MODES:
                runs = []
                for periodic in (False, True):
                    run = Path(folder) / f'{mode}-{periodic}'
                    command = [sys.executable, '-m', 'sidescroller.rl.train', '--episodes', '2',
                               '--max-steps', '6', '--batch-size', '2', '--seed', '23',
                               '--observation', mode, '--run-dir', str(run)]
                    if periodic:
                        command += ['--checkpoint-every', '1', '--evaluation-every', '1',
                                    '--evaluation-episodes', '2']
                    result = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    runs.append(run)
                self.assertEqual((runs[0] / 'episodes.jsonl').read_text(),
                                 (runs[1] / 'episodes.jsonl').read_text())
                a = load_policy(runs[0] / 'checkpoints/final.pt', observation_mode=mode)
                b = load_policy(runs[1] / 'checkpoints/final.pt', observation_mode=mode)
                for key, value in a.state_dict().items():
                    torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
                evaluation = Path(folder) / f'eval-{mode}'
                result = subprocess.run([sys.executable, '-m', 'sidescroller.rl.evaluate',
                    '--observation', mode, '--checkpoint', str(runs[1] / 'checkpoints/final.pt'),
                    '--policy', 'untrained', '--episodes', '1', '--max-steps', '4',
                    '--output', str(evaluation)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                suite = json.loads((evaluation / 'suite.json').read_text())
                self.assertEqual(suite['observation'], observation_metadata(mode))
                result = subprocess.run([sys.executable, '-m', 'sidescroller.rl.playback',
                    '--run', str(runs[1]), '--fps', '0'], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for episode in (1, 2):
                    self.assertTrue((runs[1] / f'checkpoints/episode-{episode:06d}.pt').exists())
                    data = json.loads((runs[1] / f'evaluations/episode-{episode:06d}.json').read_text())
                    self.assertEqual(data['selection'], 'greedy')
                    self.assertEqual(data['observation']['mode'], mode)
                    self.assertEqual(data['seeds'], [100000, 100001])


class AblationTests(unittest.TestCase):
    def test_plan_is_fixed_except_observation_and_seed_and_creates_no_runs(self):
        from sidescroller.experiments.ablation import plan_study
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'study'
            plan = plan_study(root / 'configs/observations-ablation.toml', output)
            self.assertFalse(output.exists())
            self.assertEqual(len(plan['jobs']), 20)
            control = plan['jobs'][0]['config']
            for job in plan['jobs']:
                config = job['config']
                self.assertEqual(config['reward'], control['reward'])
                self.assertEqual(config['simulation_constants'], control['simulation_constants'])
                self.assertEqual({k: v for k, v in config['training'].items() if k != 'seed'},
                                 {k: v for k, v in control['training'].items() if k != 'seed'})
            path = Path(folder) / 'bad.toml'
            source = (root / 'configs/observations-ablation.toml').read_text()
            # Resolve base config for the relocated test plan.
            source = source.replace('"baseline.toml"', '"' + str(root / 'configs/baseline.toml') + '"')
            for old, new in [('10000', '0'), ('100000', '10000'),
                             ('"motion", ', ''), ('checkpoint_every = 100', 'checkpoint_every = 0')]:
                path.write_text(source.replace(old, new))
                with self.assertRaises(ValueError):
                    plan_study(path, output)

    def test_summary_retains_replicates_and_marks_incomplete_groups(self):
        from sidescroller.experiments.ablation import summarize_study
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = []
            for seed, rate in [(0, 0.0), (10000, 1.0)]:
                run = root / str(seed)
                (run / 'evaluations').mkdir(parents=True)
                result = dict(episode=100, summary=dict(success_rate=rate, mean_steps=5,
                                                        termination_causes={}, action_counts=[0] * 7))
                (run / 'evaluations/episode-000100.json').write_text(json.dumps(result))
                jobs.append(dict(mode='baseline', seed=seed, run_dir=str(run)))
            summary = summarize_study(dict(jobs=jobs, training_replicates=3))
            self.assertEqual(summary['aggregates'][0]['mean_success_rate'], .5)
            self.assertFalse(summary['aggregates'][0]['complete'])
            self.assertEqual(len(summary['replicates']), 2)

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from sidescroller.env import ShooterEnv
from sidescroller.rl.evaluate import evaluate_episode, summarize
from sidescroller.rl.model import DQN
from sidescroller.rl.policy import load_policy, select_action
from sidescroller.settings import RewardSettings, TILEMAP, SCREEN_HEIGHT

os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'


def constant_policy(action):
    model = DQN(9, 7).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.out.bias[action] = 1
    return model


class EvaluationTests(unittest.TestCase):
    def test_outcomes_follow_game_state_even_with_misleading_rewards(self):
        env = ShooterEnv(max_episode_steps=1, reward_settings=RewardSettings(
            completion=-1000, death=1000))
        try:
            env.reset(seed=3)
            next(iter(env.game.groups['exit'])).rect.center = env.game.player.rect.center
            _, reward, terminated, truncated, info = env.step(2)
            self.assertLess(reward, 0)
            self.assertEqual(info['outcome'], 'success')
            self.assertTrue(info['level_complete'])
            self.assertEqual((terminated, truncated), (True, False))
            # Simultaneous exit and death keeps both raw facts; success takes priority.
            env.reset(seed=3)
            next(iter(env.game.groups['exit'])).rect.center = env.game.player.rect.center
            env.game.player.health = 0
            info = env.step(2)[4]
            self.assertEqual(info['outcome'], 'success')
            self.assertFalse(info['alive'])
            self.assertEqual(info['termination_causes'], ['level_complete', 'health_depleted'])
            env.reset(seed=3)
            env.game.player.health = 0
            _, reward, _, truncated, info = env.step(2)
            self.assertGreater(reward, 0)
            self.assertEqual(info['outcome'], 'death')
            self.assertFalse(truncated)
            env.reset(seed=3)
            self.assertEqual(env.step(2)[4]['outcome'], 'truncation')
            env.reset(seed=3)
            env.game.player.rect.top = SCREEN_HEIGHT + 1
            self.assertIn('fell_out_of_world', env.step(2)[4]['termination_causes'])
            env.reset(seed=3)
            next(iter(env.game.groups['water'])).rect.center = env.game.player.rect.center
            self.assertIn('water', env.step(2)[4]['termination_causes'])
        finally:
            env.close()

    def test_observation_cannot_distinguish_ground_and_empty_terrain(self):
        env = ShooterEnv()
        try:
            env.reset(seed=3)
            p = env.game.player
            p.in_air = False
            col = p.rect.centerx // TILEMAP.TILE_SIZE + 1
            row = p.rect.centery // TILEMAP.TILE_SIZE
            observations = []
            for tile in (0, -1, TILEMAP.WATER_TILE_FIRST):
                for r in (row, row + 1):
                    env.game.world_data[r][col] = tile
                observations.append(env._get_observation()[0])
            np.testing.assert_array_equal(observations[0], observations[1])
            np.testing.assert_array_equal(observations[0][6:8], [0, 0])
            np.testing.assert_array_equal(observations[2][6:8], [1, 1])
            p.in_air = True
            env.game.world_data[row][col] = -1
            env.game.world_data[row + 1][col] = -1
            np.testing.assert_array_equal(env._get_observation()[0][6:8], [1, 1])
        finally:
            env.close()

    def test_selection_loading_and_no_weight_updates(self):
        model = constant_policy(1)
        obs = np.zeros(9, dtype=np.float32)
        action, q, explored = select_action(model, obs, np.random.default_rng(7))
        self.assertEqual(action, 1)
        self.assertEqual(q, [0, 1, 0, 0, 0, 0, 0])
        self.assertFalse(explored)
        rng = np.random.default_rng(7)
        actions = [select_action(model, obs, rng, 1)[0] for _ in range(100)]
        self.assertGreater(len(set(actions)), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.pt'
            torch.save(model.state_dict(), path)
            loaded = load_policy(path)
            self.assertEqual(select_action(loaded, obs, rng)[1], q)
            before = {k: v.clone() for k, v in loaded.state_dict().items()}
            env = ShooterEnv(max_episode_steps=4)
            try:
                trace = io.StringIO()
                record = evaluate_episode(env, loaded, 7, trajectory=trace)
                steps = [json.loads(line) for line in trace.getvalue().splitlines()]
                self.assertEqual(len(steps), record['steps'])
                self.assertEqual(steps[0]['before']['observation'], env.reset(seed=7)[0].tolist())
                self.assertEqual(steps[0]['q_values'], q)
                self.assertEqual(steps[-1]['outcome'], record['outcome'])
                self.assertEqual(sum(record['action_counts']), record['steps'])
                for k, value in loaded.state_dict().items():
                    self.assertTrue(torch.equal(value, before[k]))
            finally:
                env.close()

    def test_human_and_headless_mechanics_match(self):
        records = []
        for mode in (None, 'human'):
            env = ShooterEnv(render_mode=mode, max_episode_steps=30)
            try:
                observation, _ = env.reset(seed=9)
                trajectory = []
                for action in [4, 1, 0, 2, 5, 6] * 5:
                    env.render()
                    observation, reward, terminated, truncated, info = env.step(action)
                    trajectory.append((observation.tolist(), reward, terminated, truncated, info))
                records.append(trajectory)
            finally:
                env.close()
        self.assertEqual(records[0], records[1])

    def test_repeatable_random_and_epsilon_trajectories(self):
        for model, epsilon in ((None, 0), (constant_policy(1), 0.4)):
            env = ShooterEnv(max_episode_steps=50)
            try:
                traces, results = [], []
                for _ in range(2):
                    stream = io.StringIO()
                    results.append(evaluate_episode(env, model, 17, epsilon, stream))
                    traces.append(stream.getvalue())
                self.assertEqual(results[0], results[1])
                self.assertEqual(traces[0], traces[1])
            finally:
                env.close()

    def test_comparison_cli_and_aggregate_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = root / 'right.pt'
            torch.save(constant_policy(1).state_dict(), weights)
            command = [sys.executable, '-m', 'sidescroller.rl.evaluate', '--policy', 'random',
                       '--policy', 'untrained', '--checkpoint', str(weights), '--checkpoint', str(weights),
                       '--seeds', '7', '11', '--max-steps', '8', '--trajectories']
            results = []
            for index in range(2):
                output = root / str(index)
                result = subprocess.run(command + ['--output', str(output)], cwd=folder,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                suite = json.loads((output / 'suite.json').read_text())
                self.assertTrue(suite['level_sha256'])
                self.assertEqual(suite['seeds'], [7, 11])
                results.append(json.loads((output / 'results.json').read_text()))
                self.assertEqual(len(results[-1]['episodes']), 8)
                self.assertTrue((output / 'comparison.csv').read_text())
                self.assertTrue((output / 'episodes.csv').read_text())
                self.assertIn('Right %', (output / 'comparison.md').read_text())
            self.assertEqual(results[0], results[1])
            episodes = results[0]['episodes']
            first, second = episodes[4:6], episodes[6:8]
            self.assertEqual([{k: v for k, v in e.items() if k != 'policy'} for e in first],
                             [{k: v for k, v in e.items() if k != 'policy'} for e in second])
            summary = summarize(first)
            self.assertEqual(summary['truncations'], 2)
            self.assertEqual(summary['action_distribution'][1], 1)
            self.assertEqual(summary['mean_steps'], 8)
            result = subprocess.run(command + ['--output', str(root / '0')], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            for flags in (['--episodes', '3'], ['--epsilon', 'nan'], ['--max-steps', '0']):
                result = subprocess.run(command + flags + ['--output', str(root / 'invalid')],
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0)

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sidescroller.env import ShooterEnv
from sidescroller.experiments.config import ExperimentConfig, saved_config
from sidescroller.rl.evaluate import evaluate_episode
from sidescroller.rl.playback import evaluation_replay, visualize_episode, cli
from sidescroller.rl.model import DQN

os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'


class PlaybackTests(unittest.TestCase):
    def test_recorded_replay_and_divergence(self):
        env = ShooterEnv(max_episode_steps=8)
        stream = io.StringIO()
        try:
            expected = evaluate_episode(env, None, 17, trajectory=stream, policy_id='random')
        finally:
            env.close()
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            suite = dict(config=ExperimentConfig().resolved(), seeds=[17], max_steps=8,
                         policies=[dict(id='random', kind='random')])
            (directory / 'suite.json').write_text(json.dumps(suite))
            (directory / 'trajectory-0.jsonl').write_text(stream.getvalue())
            config, records = evaluation_replay(directory, 'random', 17)
            self.assertEqual(config.training.max_steps, 8)
            self.assertEqual(visualize_episode(config=config, records=records, fps=0),
                             expected['episode_return'])
            records[0]['reward'] += 1
            with self.assertRaisesRegex(ValueError, 'diverged'):
                visualize_episode(config=config, records=records, fps=0)
            for policy, seed in [('missing', 17), ('random', 18)]:
                with self.assertRaises(ValueError):
                    evaluation_replay(directory, policy, seed)
            (directory / 'trajectory-0.jsonl').unlink()
            with self.assertRaisesRegex(ValueError, 'trajectories'):
                evaluation_replay(directory, 'random', 17)

    def test_run_uses_saved_config_and_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / 'config.json').write_text(json.dumps(ExperimentConfig().resolved()))
            with patch('sys.argv', ['play', '--run', folder, '--seed', '11', '--epsilon', '0.2']), \
                 patch('sidescroller.rl.playback.main') as play:
                cli()
            path, config = play.call_args.args
            self.assertEqual(path, directory / 'checkpoints/final.pt')
            self.assertEqual(config.training.seed, 11)
            self.assertEqual(play.call_args.kwargs['epsilon'], 0.2)

    def test_saved_constants_are_checked(self):
        data = ExperimentConfig().resolved()
        data['simulation_constants']['physics']['GRAVITY'] = 99
        with self.assertRaisesRegex(ValueError, 'constants'):
            saved_config(data)

    def test_play_after_uses_final_checkpoint_after_close(self):
        from sidescroller.rl.train import main
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'run'
            def check_play(path, config):
                import pygame
                self.assertTrue(path.is_file())
                self.assertFalse(pygame.display.get_init())
                self.assertEqual(json.loads((run / 'result.json').read_text())['status'], 'complete')
                raise RuntimeError('simulated display failure')
            with patch('sys.argv', ['train', '--episodes', '1', '--max-steps', '2',
                                    '--run-dir', str(run), '--play-after']), \
                 patch('sidescroller.rl.playback.main', side_effect=check_play), \
                 self.assertRaisesRegex(RuntimeError, 'display failure'):
                main()
            self.assertEqual(json.loads((run / 'result.json').read_text())['status'], 'complete')

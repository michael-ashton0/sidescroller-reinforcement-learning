"""Short, reproducible DQN training; with explicit experiment configuration."""
import argparse
import random
import os
from dataclasses import replace
from sidescroller.experiments.config import load_config
from sidescroller.experiments.runs import create_run, append_metrics, write_json
from pathlib import Path
import numpy as np
import torch
from sidescroller.rl.model import DQN, ReplayBuffer
from sidescroller.env import ShooterEnv
from sidescroller.observations import MODES, observation_metadata
from sidescroller.rl.policy import load_policy, save_policy


def optimize(online, target, replay, batch_size=64, gamma=0.99):
    device = next(online.parameters()).device
    states, actions, rewards, next_states, terminated = (
        tensor.to(device) for tensor in replay.sample(batch_size))
    qvalues = online(states).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        targets = rewards + gamma * target(next_states).max(1).values * (1 - terminated)
    return online.backpropagate(qvalues, targets)


def train_episode(env, online_net, stable_net, epsilon, replay, batch_size=64, seed=None, gamma=0.99):
    state, _ = env.reset(seed=seed)
    device = next(online_net.parameters()).device
    total_reward, losses = 0.0, []
    while True:
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = online_net(torch.as_tensor(state, device=device)[None]).argmax().item()
        next_state, reward, terminated, truncated, info = env.step(action)
        # Time limits end interaction but still bootstrap from the final observation.
        replay.push((state, action, reward, next_state, terminated))
        total_reward += reward
        state = next_state
        if len(replay) >= batch_size:
            loss = optimize(online_net, stable_net, replay, batch_size, gamma)
            if not np.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss: {loss}')
            losses.append(loss)
        if terminated or truncated:
            return dict(reward=total_reward, steps=env.step_count,
                        outcome=info['outcome'], level_complete=info['level_complete'],
                        alive=info['alive'], termination_causes=info['termination_causes'],
                        terminated=terminated, truncated=truncated, updates=len(losses),
                        loss=float(np.mean(losses)) if losses else None)


def evaluate_milestone(env, model, config, directory, episode, checkpoint):
    """Reuse the sequential environment; isolate all global training RNG streams.

    Next training episode resets with its own seed. Preserve action-space RNG too
    so adding diagnostics cannot affect exploration or optimization.
    """
    import copy
    from sidescroller.rl.evaluate import evaluate_episode, summarize, sha256
    t = config.training
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    action_state = copy.deepcopy(env.action_space.np_random.bit_generator.state)
    was_training = model.training
    try:
        model.eval()
        seeds = list(range(t.evaluation_seed, t.evaluation_seed + t.evaluation_episodes))
        records = [evaluate_episode(env, model, seed, policy_id=f'episode-{episode}') for seed in seeds]
        output = directory / 'evaluations'
        output.mkdir(exist_ok=True)
        write_json(output / f'episode-{episode:06d}.json', dict(
            episode=episode, selection='greedy', effective_epsilon=0.0, seeds=seeds,
            checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
            config=config.resolved(), observation=observation_metadata(config.observation.mode),
            episodes=records, summary=summarize(records)))
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        env.action_space.np_random.bit_generator.state = action_state
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    for flag in ('episodes', 'max-steps', 'batch-size', 'seed'):
        parser.add_argument('--' + flag, type=int)
    parser.add_argument('--device')
    parser.add_argument('--observation', choices=MODES)
    for flag in ('checkpoint-every', 'evaluation-every', 'evaluation-seed', 'evaluation-episodes'):
        parser.add_argument('--' + flag, type=int)
    parser.add_argument('--output', type=Path, help='Optional additional weights export')
    parser.add_argument('--run-dir', type=Path, help='New run directory; must not already exist')
    parser.add_argument('--load', type=Path, help='Load weights only, not full training state')
    parser.add_argument('--play-after', action='store_true', help='Show final greedy policy after saving training')
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        overrides = {key: getattr(args, key) for key in
                     ('episodes', 'max_steps', 'batch_size', 'seed', 'device',
                      'checkpoint_every', 'evaluation_every', 'evaluation_seed', 'evaluation_episodes')
                     if getattr(args, key) is not None}
        config = replace(config, training=replace(config.training, **overrides),
                         observation=replace(config.observation, mode=args.observation or config.observation.mode))
    except ValueError as exc:
        parser.error(str(exc))
    t = config.training
    random.seed(t.seed)
    np.random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.set_num_threads(t.torch_threads)
    directory = create_run(config, args.run_dir, args.config, args.load)
    env = None
    original_video_driver = os.environ.get('SDL_VIDEODRIVER')
    try:
        env = ShooterEnv(max_episode_steps=t.max_steps, reward_settings=config.reward,
                         observation_mode=config.observation.mode)
        obs_size = env.observation_space.shape[0]
        online = (load_policy(args.load, t.device, config.observation.mode, t.learning_rate)
                  if args.load else
                  DQN(obs_size, env.action_space.n, lr_alpha=t.learning_rate).to(t.device))
        online.train()
        target = DQN(obs_size, env.action_space.n, lr_alpha=t.learning_rate).to(t.device)
        target.load_state_dict(online.state_dict())
        target.eval()
        replay = ReplayBuffer(t.replay_capacity)
        epsilon = t.epsilon_start
        for episode in range(1, t.episodes + 1):
            metrics = train_episode(env, online, target, epsilon, replay,
                                    t.batch_size, seed=t.seed + episode - 1, gamma=t.gamma)
            append_metrics(directory, dict(episode=episode, seed=t.seed + episode - 1,
                                           epsilon=epsilon, **metrics))
            print(f'Episode {episode}: {metrics} epsilon={epsilon:.3f}', flush=True)
            if episode % t.target_update_episodes == 0:
                target.load_state_dict(online.state_dict())
            epsilon = max(t.epsilon_min, epsilon * t.epsilon_decay)
            evaluate = t.evaluation_every and (episode % t.evaluation_every == 0 or episode == t.episodes)
            save = t.checkpoint_every and (episode % t.checkpoint_every == 0 or episode == t.episodes)
            if save or evaluate:
                milestone = directory / f'checkpoints/episode-{episode:06d}.pt'
                save_policy(online, milestone, config.observation.mode)
            if evaluate:
                evaluate_milestone(env, online, config, directory, episode, milestone)
        checkpoint = directory / 'checkpoints/final.pt'
        save_policy(online, checkpoint, config.observation.mode)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            save_policy(online, args.output, config.observation.mode)
        write_json(directory / 'result.json', {'status': 'complete', 'episodes': t.episodes,
                   'checkpoint': str(checkpoint),
                   'weights_export': str(args.output.resolve()) if args.output else None})
        print(f'Saved weights: {checkpoint}')
    except BaseException as exc:
        write_json(directory / 'result.json', {'status': 'failed', 'error': type(exc).__name__,
                                              'message': str(exc)})
        raise
    finally:
        if env is not None:
            env.close()
    # Playback is separate from training status: a display failure must not mark
    # successfully saved training as failed. Close headless Pygame first.
    if args.play_after:
        from sidescroller.rl.playback import main as play
        import pygame
        if original_video_driver is None:
            os.environ.pop('SDL_VIDEODRIVER', None)
        else:
            os.environ['SDL_VIDEODRIVER'] = original_video_driver
        try:
            play(checkpoint, config)
        finally:
            pygame.quit()


if __name__ == '__main__':
    main()

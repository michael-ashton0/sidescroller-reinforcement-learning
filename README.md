# Sidescroller reinforcement learning

A reinforcement learning project built on a Pygame shooter, with a Gymnasium environment and a PyTorch DQN agent.

## Project origins and contributions

This project began as a school assignment. My teacher provided the majority of the
human-playable shooter. The game
was a starting point for the assignment, and I do not claim to have created
it from scratch.

My work focused on creating the agent environment and reinforcement learning
components: adapting the game for Gymnasium, defining observations, actions,
and rewards, and implementing the DQN training and playback workflow. The
repository now also includes packaging, experiment configuration, run tracking,
and regression tests.

The [MIT license](LICENSE) credits him, Prof Tallman; I kept that.

## Setup

This was performed on Python 3.12

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Structure

```text
src/sidescroller/
  game/             engine, soldiers, weapons, controller, interactive game
  env.py            Gymnasium wrapper and Shooter-v0 registration
  rl/               model, replay buffer, training, playback
  experiments/      validated TOML configuration and run output helpers
  settings.py       original physics, timing, tile, and reward defaults
  assets/           img/, audio/, levels/
configs/baseline.toml
tests/              correctness tests and pre-refactor golden trajectory
runs/               experiment outputs
```

## Training and playback

ex:
```sh
sidescroller-train --config configs/baseline.toml --episodes 2 --max-steps 100 --batch-size 16 --seed 7
sidescroller-play runs/<run-id>/checkpoints/final.pt --config configs/baseline.toml
sidescroller-game
```

## Evaluation and diagnostics

Headless and consistent policy comparison can be done with the following:

```sh
sidescroller-evaluate --config configs/baseline.toml \
  --policy random --policy untrained \
  --checkpoint checkpoints/dqn_1000.pt \
  --checkpoint runs/<500-episode-run>/checkpoints/final.pt \
  --seed 1000 --episodes 20 --max-steps 1000 --trajectories \
  --output runs/eval-greedy
```

Repeat with a new output directory and `--selection epsilon-greedy --epsilon 0.1`
to measure performance with exploration. Explicit `--seeds 1000 1007 1011`
can replace the consecutive seed range. Output directories must be new.
`python -m sidescroller.rl.evaluate` is the equivalent module command.

Outputs include suite provenance, per-episode JSON/CSV, aggregate JSON/CSV,
a readable comparison, and optional step trajectories. Success uses the game's
actual `level_complete` state.

See [methodology and output definitions](docs/evaluation.md) and the
[checkpoint findings](docs/phase2a-findings.md), including reproduced greedy
water deaths and exploratory completions. Phase 2B adds configurable observations while preserving the baseline.
See the [observation engineering report and controlled experiment](docs/phase2b-observations.md).

## Training details

Equivalent module commands are:
- `python -m sidescroller.rl.train`
- `python -m sidescroller.rl.playback`

Training accepts:
- `--episodes`
- `--max-steps`
- `--batch-size`
- `--seed`
- `--device` 
overrides, applied after TOML loading. `--config` is optional; omission
uses the same baseline defaults. `--run-dir runs/my-run` selects a new directory
and refuses to overwrite an existing run. 

Default directories use timestamps + unique suffix beneath the caller's 
`runs/` directory. `--output PATH` optionally exports an extra copy of 
the final weights for older workflows.

`--load PATH` loads **model weights only** with device mapping. It starts a new
run, fresh optimizer, replay, epsilon schedule, and random streams. Weight files 
now include representation metadata and a `state_dict`; legacy bare state dictionaries
remain supported for baseline. See `sidescroller.rl.policy.load_policy`. Playback
takes a positional weights path
and `--config`, using its seed, device, step limit, and reward settings. 

Training defaults to CPU. The environment selects dummy video automatically for headless 
construction; audio is not initialized. Human playback requires display/audio hardware unless 
dummy drivers are explicitly selected. Concurrent headless/human environments are unsupported.

## Configuration and outputs

`configs/baseline.toml` is the control center for training hyperparameters and all five reward
coefficients. 

Network inputs derive from the observation space (9/12/33/36 for baseline/motion/terrain/combined).
Hidden units remain 256/128/64, with 7 actions. Use `--observation MODE` or
`[observation] mode = "MODE"` in TOML. Baseline values are not normalized.

Each run contains:

- `config.json`: settings after CLI overrides, simulation constants, observation mode,
  dimension, feature names and scaling.
- `metadata.json`: source checkout Git commit and dirty flag, base seed, dependency
  and Python versions, source config path, optional loaded weights, and checkpoint path.
- `episodes.jsonl`: episode index, actual episode seed, epsilon, return, steps,
  ending reason, update count, and mean loss.
- `checkpoints/final.pt`: portable model weights, with no optimizer/replay state.
- `result.json`: completion and export paths, or failure information.
- Optional `checkpoints/episode-NNNNNN.pt` and `evaluations/episode-NNNNNN.json`:
  enable with `--checkpoint-every N` and `--evaluation-every N`. Evaluation uses
  fixed `--evaluation-seed` and `--evaluation-episodes`, always greedily.

Seeds cover Python/replay, NumPy, Torch, action sampling, and the
independent enemy RNG.

## Verification and scope

### Tests and their documentation was generated by ChatGPT, I validated them but do not claim to have written them

The golden fixture `tests/fixtures/baseline.json` was captured **before moving
modules**, from baseline `df869a6` (merged as `b6d738b`). Two seeds run a predefined
action sequence through movement, jumps, shooting, throwing, and death. Tests
compare every observation, reward, ending flag, player/enemy state, projectile
state, and camera offset exactly, including execution from an unrelated directory.
The fixture is a regression oracle; do not regenerate it to accommodate changes.

Tests also cover Gymnasium API validity, configurable limits, resource lifecycle,
reward components, replay, a hand-computed Bellman target, real parameter updates,
configuration rejection, run metadata, weights reload, and dummy-driver playback.
CI installs the package, runs unittest, runs two 100-step training episodes, and
evaluates random, untrained, and the resulting saved policy on identical seeds.
Evaluation artifacts are uploaded for inspection.
Failures or nonfinite losses fail the job. No extended training is part of this phase.

## Convenient playback and investigating a discrepancy

```sh
# Save training, then immediately watch its final greedy policy
sidescroller-train --config configs/baseline.toml --play-after

# Restore an existing run's saved settings and final weights
sidescroller-play --run runs/<run-id>

# Explore deliberately (defaults remain greedy)
sidescroller-play --run runs/<run-id> --seed 1000 --epsilon 0.1

# Reproduce one recorded evaluation episode, with verification
sidescroller-play --evaluation runs/eval-greedy \
  --policy 'checkpoint-1:dqn_1000.pt' --seed 1000
```

For the last command, select the exact policy ID and seed from `results.json`.
The evaluation must have used `--trajectories`. Recorded playback restores suite
settings, replays saved actions, and checks observations, rewards, and ending
flags; it needs no checkpoint. It rejects configuration/epsilon/limit overrides.
`--fps 0` disables frame pacing. Escape stops playback without completing verification.

When visual playback differs from reported success, first replay a successful
recorded episode, then compare a greedy episode of the same checkpoint. This
separates exploratory success from greedy behavior without guessing from return.
See [the diagnostic workflow](docs/evaluation.md#practical-diagnostic-workflow).

CI uses `configs/ci.toml`, a fixed fixture independent of experiment settings in
`configs/baseline.toml`. Keep CI short and explicit; valid experimental config
changes should not require changing regression expectations.

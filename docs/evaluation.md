# Evaluation methodology

`sidescroller-evaluate` (or `python -m sidescroller.rl.evaluate`) performs inference
only, on CPU, with the selected observation representation and custom DQN.
The default remains the original nine inputs. Use `--observation MODE` or the
config's `[observation]` section; checkpoint metadata must match exactly.
See [Phase 2B observation definitions and scaling](phase2b-observations.md). Each requested policy receives the
same ordered episode seeds, reward coefficients, level, and step budget.
Environments run sequentially because Pygame owns global display state.

## Running a suite

```sh
sidescroller-evaluate --config configs/baseline.toml \
  --policy random --policy untrained \
  --checkpoint checkpoints/dqn_1000.pt \
  --checkpoint runs/<run-id>/checkpoints/final.pt \
  --seed 1000 --episodes 100 --max-steps 1000 \
  --trajectories --output runs/evaluation-greedy
```

Use the same arguments with `--selection epsilon-greedy --epsilon 0.1` and a
different output directory for an exploratory suite. Keep the greedy suite as
the primary measure of the learned policy. Use multiple independently trained
checkpoints before claiming a training method is better.

- `--policy random` samples all seven actions uniformly. It has no Q-values;
  `--selection`/`--epsilon` do not change this policy.
- `--policy untrained` initializes the existing DQN once using `--model-seed`
  (default 0); it remains fixed across episodes. This seed is separate from the
  environment/action seeds. Sweep model seeds in separate suites to assess
  initialization variability.
- Repeat `--checkpoint PATH` for arbitrary weights files, including two files
  with the same basename. Indexed IDs and SHA-256 hashes disambiguate them.
  Loading uses `weights_only=True`, device mapping, and strict `load_state_dict`;
  incompatible architectures fail rather than partially loading weights.
- Without policy/checkpoint flags, both random and untrained baselines run.
- `--seed` defaults to 0 and expands to consecutive seeds; `--episodes` defaults
  to 20. Alternatively, `--seeds` accepts unique explicit ordered uint32 seeds.
  If `--episodes` is also supplied, it must match the seed count.
- Greedy is the default and means epsilon 0; epsilon-greedy defaults to 0.05.
  Every exploratory decision samples uniformly over all actions, including the
  greedy one. Argmax ties select the first index, as in training/playback.
- `--config` uses the same TOML schema as training. `--max-steps` overrides its
  limit. Evaluation intentionally uses CPU; the effective limit, device, seeds,
  epsilon, and model initialization seed are explicit in `suite.json`.
- A new `--output` directory is required; existing directories are never reused.
  A failed evaluation may leave a partial suite/trajectory without results.

Each environment reset gets the specified seed, which seeds the environment RNG,
enemy RNG, and action space. Evaluation uses its own NumPy action RNG reset to
that episode seed. This isolates policy randomness from enemy randomness and
policy order. Repeat suites reproduce exactly on the tested dependency/platform
combination. Epsilon-greedy uses a different random draw sequence from a fully
random policy; it does not reproduce historical training's global NumPy/action
space streams. Evaluation neither updates weights nor samples replay.

## Outcomes and measurements

Success means `game.level_complete`, set by exit collision. Death means the
player is no longer alive. Truncation means the step limit was reached without
a terminal game state. `terminated` alone conflates success and death.
Reward magnitude never determines an outcome. If exit and death occur together,
the exclusive outcome is success, and both raw flags and causes remain visible.
Terminal game states take precedence over the direct environment's time limit.

Death diagnostics record the engine's actual predicates before `death()` clears
health: `health_depleted`, `water`, and `fell_out_of_world`. Multiple causes may
coincide. These are immediate predicates, not attribution to an enemy, bullet,
grenade, or fall damage. Other causes are `level_complete` and `time_limit`.
Evaluation/training/playback construct `ShooterEnv` directly; external Gymnasium
`TimeLimit` wrappers can impose a limit after inner info has been produced.

Per episode, results record outcome, raw ending flags, causes, return, steps,
final/max horizontal progress, final exit offset, counts for all seven actions,
and the number of exploratory selections. Progress is world-center x minus
initial player x in pixels; maximum progress includes the initial zero.
`max_progress_fraction` divides this maximum by the initial closest exit dx.
It is an x-distance proxy, can exceed 1 after passing an exit horizontally,
and does not imply exit contact or level completion.

Summaries provide success/death/truncation counts, success rate, mean progress,
length, return, population return standard deviation, termination-cause counts,
and action distributions pooled over steps (long episodes have more weight).
Use per-episode records to inspect spread and make paired seed comparisons;
an aggregate average alone can hide a consistently failing policy.

## Output files

| File | Contents |
| --- | --- |
| `suite.json` | Effective suite, resolved experiment config/constants, dependency/Python/platform versions, Git state, source/level/checkpoint SHA-256 hashes, action and observation labels |
| `results.json` | All episode records and per-policy summaries |
| `episodes.csv` | One row per policy/seed |
| `comparison.csv` | One row per policy summary |
| `comparison.md` | Readable table, also printed to stdout |
| `trajectory-N.jsonl` | Optional one transition per line; N is zero-based policy order in `suite.json` |

List/dict cells in CSV contain JSON. Returns are named `episode_return` and
`mean_episode_return`. Trajectories contain pre-action and post-action positions,
signed engine velocities, actual frame displacements, in-air/health state,
observations, raw tiles at the two observation probe locations, selected action,
pre-action Q-values, exploratory flag, reward, and ending diagnostics. Positions
are world-coordinate rectangle centers. Horizontal velocity is engine speed
times direction; actual displacement can differ through collisions/rounding.
Random-policy Q-values are null. Step numbering starts at 1; the first `before`
state is reset and the last `after` state is terminal/truncated. Trajectories are
streamed to disk and can be large.

## Diagnosing repeated right movement

Inspect the action counts and the transition just before the first water/death
event. Compare Q(right) with Q(jump-right), probe tile IDs, water observation
bits, and position/displacement. Repeat the exact seed with epsilon 0 and 0.1.
If exploration enables exits while greedy evaluation fails, those completions
do not establish a reliable greedy policy. Compare with random and untrained
baselines under the same exploration setting to look for evidence of useful
learned behavior. Q-values are estimates, not calibrated success probabilities.

The **baseline** observation's last terrain features are **water indicators**, despite the
older `tile` names. They inspect one column right of the player at center row
and the row below, regardless of facing direction. Solid tiles 0–8 and empty
tiles -1 both yield 0; water 9–10 yields 1. Out-of-bounds yields 0, and airborne
forces both bits to 1. Tests confirm that replacing solid terrain with empty
terrain leaves the entire observation unchanged at fixed player state.
There is no explicit support-ahead signal, velocity vector, enemy geometry, or
history. Position may permit memorizing a fixed layout, so this is a limitation
rather than proof that the task is impossible. Additional observation variants append motion and terrain features; baseline stays unchanged.

## Limits of the evidence

All episodes use the same level geometry. Seeds mostly alter enemy behavior and
exploration; early deterministic failures can be identical across many seeds.
These are not independent level layouts. A 0/20 result does not establish a zero
true success probability. Extend seed counts and training replicates for stronger
statistical conclusions; keep evaluation seeds separate from training seeds.

Evaluate different reward-trained policies with one common reward config when
comparing returns. Separately using each historical reward config is useful for
reconstructing its scoring, but those returns cannot be compared directly.
Frozen weights do not encode rewards, training provenance, optimizer state, or
the old environment implementation. Loading successfully does not establish
historical mechanics equivalence. Use matching source commits/configs if known.
Current training and playback share mechanics, limits, and strict loading;
playback is greedy and uses one config seed, while training advances episode
seeds and explores. Render/headless parity and the pre-refactor golden fixture
are regression-tested. Historical logs containing only `terminated` cannot prove
which past episodes completed; the new outcome fields apply to future training.

CI runs automated outcome, seed/trace reproducibility, checkpoint identity,
inference immutability, output, observation-aliasing, and render parity tests,
then evaluates a freshly trained smoke checkpoint alongside both baselines.
CI artifacts validate the harness, not long-run learning quality.

## Practical diagnostic workflow

1. Evaluate the chosen checkpoint with `--trajectories`, fixed seeds, and a new
   output directory. Run separate greedy and epsilon-greedy suites.
2. Open `comparison.md` for outcomes and action proportions. Use `results.json`
   to select a specific policy ID and successful or failing episode seed.
3. Run `sidescroller-play --evaluation DIRECTORY --policy ID --seed SEED`.
   This replays recorded actions, restores the suite's reward/limit/seed settings,
   and verifies observations, rewards, and terminal flags at every transition.
   It never substitutes a fresh greedy rollout for an exploratory success.
4. Compare with `sidescroller-play --run RUN_DIRECTORY --seed SEED`, which runs
   the final saved policy greedily using the run's stored settings. Add
   `--epsilon 0.1` to deliberately explore; this fresh rollout uses evaluation's
   action-selection RNG convention, but may use different settings from your suite.
5. Inspect the recorded transition before failure: action, Q-values, terrain
   probes and observation. Persistent left/right output is a finding about that
   policy, not proof of an architecture bug. Check checkpoint identity and action
   mapping before proposing training changes.

Recorded replay requires a complete trajectory produced with `--trajectories`.
It rejects setting overrides and incompatible saved simulation constants.
Observation/reward/ending divergence fails loudly. It does not verify every
hidden enemy state or guarantee identical pixels across platforms; it also does
not rerun the network or validate its Q estimates. Replay is useful even if the
original checkpoint has moved. For live inference use weights or `--run`.

`--play-after` on training is optional and always shows the final greedy policy
using the resolved training settings. Weights and completion status are saved
before playback, and the headless environment is closed before opening a window.
A playback/display error does not rewrite a successful training result as failed.
Use `--run` later when training on a machine without a display.

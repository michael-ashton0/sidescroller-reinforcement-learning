# Phase 2A checkpoint findings

Both available checkpoints fail greedily at the first water gap. Adding epsilon
0.1 produces actual exit completions. These runs support exploration-dependent
success and some useful learned behavior; they do not demonstrate a reliable
greedy policy or explain every historical training success.

## Reproduction

Evaluated November 7, 2026 using CPU, Python 3.12.8 and the
pinned dependencies. Both suites use level 1, seeds 1000–1019, model seed 0,
1,000-step limits, and the unchanged **baseline evaluation rewards** for all
policies. The 500-episode run trained with different rewards; its evaluation
returns here intentionally use the common baseline scoring.

```sh
python -m sidescroller.rl.evaluate --config configs/baseline.toml \
  --policy random --policy untrained \
  --checkpoint checkpoints/dqn_1000.pt \
  --checkpoint runs/20261108T020727-70a46373/checkpoints/final.pt \
  --seed 1000 --episodes 20 --trajectories --output runs/phase2a-greedy-final

python -m sidescroller.rl.evaluate --config configs/baseline.toml \
  --policy random --policy untrained \
  --checkpoint checkpoints/dqn_1000.pt \
  --checkpoint runs/20261108T020727-70a46373/checkpoints/final.pt \
  --seed 1000 --episodes 20 --selection epsilon-greedy --epsilon 0.1 \
  --trajectories --output runs/phase2a-epsilon01-final
```

Directories must be new when rerunning. Raw suites and trajectories remain in
the ignored `runs/` directories. A compact, structured record of episode results,
summaries, effective settings and hashes is retained in
[phase2a-results.json](phase2a-results.json).

Checkpoint identities (full SHA-256):

- `dqn_1000.pt`: `d906de0b516f8bb5a48df41bfb5e0882b77fa8fdf2cf85be6a99741d50ea670b`
- 500-episode `final.pt`: `fb0902cb224843d006f9f420fc1302c54f34352462e369e869b5a44b92ebce10`

## Results

| Policy                    | Selection | Success / death / truncation | Mean max progress px | Mean steps | Right actions |
| ---                       | ---         | ---         | ---     | ---     | --- |
| Random                    | Uniform     | 0 / 10 / 10 | 27.6    | 757.2   | 14.6% |
| Untrained (model seed 0)  | Greedy      | 0 / 0 / 20  | 0.0     | 1000.0  | 0.0% |
| 1,000-episode checkpoint  | Greedy      | 0 / 20 / 0  | 346.0   | 75.0    | 100.0% |
| 500-episode checkpoint    | Greedy      | 0 / 20 / 0  | 342.0   | 75.0    | 94.7% |
| Untrained (model seed 0)  | Epsilon 0.1 | 0 / 10 / 10 | 0.7     | 838.9   | 1.6% |
| 1,000-episode checkpoint  | Epsilon 0.1 | 2 / 16 / 2  | 1067.7  | 240.7   | 53.5% |
| 500-episode checkpoint    | Epsilon 0.1 | 7 / 13 / 0  | 468.6   | 119.3   | 73.4% |

The random policy is unchanged by the selection flag. The untrained greedy
network repeatedly jumps in place. Every greedy checkpoint death is a water
collision at step 75. For seed 1000, the 1,000-episode policy ends at center
(391, 647); the 500-episode policy ends at (387, 647). The latter spends its
other 5.3% of actions on jump-left.

At the transition immediately before death, the water-below-ahead observation
is already 1. The older checkpoint still estimates Q(right)=63.25 versus
Q(jump-right)=63.10; the newer estimates 185.62 versus 180.09. The repeated
right movement is therefore reproduced by the loaded networks' argmax outputs,
including when the water signal is present.

Exploratory successes use actual `level_complete`, independent of reward sign.
Successful seeds are 1000 and 1011 for the older checkpoint, and 1000, 1002,
1004, 1011, 1016, 1018, 1019 for the newer. Neither baseline completes. This is
limited evidence of useful learned behavior when exploration perturbs the
trajectory, and strong evidence that greedy playback alone misses exploratory
completions. It does not prove which actions caused historical successes.

## Audit and follow-up findings

- Observations cannot directly distinguish solid ground from empty space ahead:
  both terrain probes return 0 for either. They only encode water, are always
  right-facing, and become 1 while airborne. A regression test demonstrates the
  solid/empty aliasing. Position can still permit fixed-layout memorization.
  This limitation alone does not explain ignoring the visible water cue here.
- Current training, evaluation, and playback call the same frame-based engine
  through `ShooterEnv`, using configurable limits. Render/headless trajectories
  match in tests; the pre-refactor golden trajectory remains unchanged.
  Evaluation/playback share strict weights loading and greedy selection;
  training uses the same argmax rule and epsilon-greedy exploration.
- Training seeds each episode with base seed + episode index and advances its
  global action RNGs; playback uses the config's base seed for one greedy
  episode. Evaluation explicitly resets independent action/environment streams
  per seed. Different action streams are intentional, documented differences.
- Historical 500-episode logs have only terminated/truncated flags; they cannot
  establish completion counts. Its metadata records a dirty training checkout.
  The older exported weights have no accompanying training provenance here.
  Current parity tests cannot establish full historical source equivalence.
- The 500-episode training reward settings were progress=1, shoot/throw=-100,
  death=-1000, completion=10000. These are preserved as historical context;
  no reward/architecture/observation/physics changes are part of this work.

Next experiments should examine support/velocity observability, water-approach
Q estimates, exploration dependence, and training variability separately. Use
larger held-out seed suites and multiple training/model initialization seeds
before ranking reward settings. These 20 episodes share a fixed level and many
identical early transitions, so the rates are diagnostic rather than robust
generalization estimates.

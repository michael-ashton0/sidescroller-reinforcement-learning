# Phase 2B observation ablation engineering report

Phase 2B adds four versioned observation representations to investigate the
observability limitations found in [Phase 2A](phase2a-findings.md). Baseline
observations, game physics, seven actions, reward coefficients, hidden layers
256/128/64, exploration schedule, replay and Bellman updates remain unchanged.
Long training experiments are separate from the infrastructure change; smoke
tests establish correctness, not a ranking of representations.

## Observation representations and scaling

| Mode | Inputs | Features |
| --- | ---: | --- |
| `baseline` | 9 | Original nine values, order, float32 conversion and Box bounds |
| `motion` | 12 | Baseline plus signed horizontal velocity, vertical velocity and grounded flag |
| `terrain` | 33 | Baseline plus four probes with six features each |
| `motion_terrain` | 36 | Baseline plus both feature groups |

The baseline prefix is exactly `exit_dx`, `exit_dy`, `start_dx`, `start_dy`,
`alive`, `finished`, `front_right_water`, `front_bottom_water`, `moving`.
Its historical water-only probes and airborne override remain intact.
Motion uses engine `vel_x * direction`, `vel_y` (positive downward), and
`not in_air`. These are engine state, not measured frame displacements;
collision handling and integer rounding can make them differ. Grounded follows
the engine flag, including its spawn/ledge behavior.

**Normalization is fixed for this study:** baseline distances remain raw pixels,
velocities remain raw signed pixels/frame, and flags remain 0/1. New terrain
depth alone is divided by the fixed 180-pixel probe horizon. There is no running
normalizer, clipping of baseline values, or fitted preprocessing. Unequal feature
magnitudes may hamper learning; a normalized representation would be a separate,
explicit experiment with a new representation identity.

## Terrain geometry

Probes use world coordinates and 45-pixel tiles. Probe 0 is at player center x;
probes 1, 2 and 4 are at the right edge plus 0, 1 and 3 tiles, respectively.
The fixed world-right direction is intentional for Level 1 navigation and does
not change when the player turns left. Each column reports, in order:

- `in_bounds`: the column and feet row are present in the tile map.
- `obstacle`: a solid tile overlaps the player's vertical body extent.
- `support`: the first solid-or-water hit below the feet is solid (IDs 0–8).
- `water`: that first hit is water (IDs 9–10).
- `gap`: no solid support before water or the probe horizon, including boundaries.
- `depth`: vertical distance from feet to the hit divided by 180, or 1 for no hit.

Body overlap and feet use half-open rectangle geometry, so a tile touching the
feet is support and a tile above the feet can be a body obstacle. Downward
queries cover `[feet, feet + 180)`; the horizon endpoint is excluded. Solid
surfaces occlude deeper water. Empty, decoration, spawn, enemy, pickup and exit
tiles do not provide support. Out-of-world queries never wrap or clamp to an
edge tile. Airborne queries use actual body/feet positions, with no forced flags.
Work is bounded by four columns, the body extent and four tiles of depth, and
never searches the entire world for a floor.

These are sparse point-column probes, not a swept landing planner. They can
miss terrain between columns, do not sense leftward hazards or enemies, and
report deep reachable and unreachable support alike; depth must help the network
distinguish them. Water occluded by a solid surface is intentionally invisible.
Airborne positions change which surfaces fit inside the fixed horizon. Better
observability may help, but it neither guarantees sufficient state nor solves
exploration, sparse success, optimization, or fixed-layout memorization.

## Interfaces and checkpoint identity

All three CLIs accept `--observation baseline|motion|terrain|motion_terrain`.
Alternatively add `[observation]` with `mode = "motion_terrain"` to a training
TOML. Omission selects baseline. Network input sizes derive from observation
spaces; hidden layers and output actions are unchanged.

```sh
python -m sidescroller.rl.train --config configs/baseline.toml \
  --observation motion_terrain --episodes 2 --max-steps 100 \
  --checkpoint-every 1 --evaluation-every 1 --evaluation-episodes 2 \
  --run-dir runs/observation-smoke
python -m sidescroller.rl.evaluate --config configs/baseline.toml \
  --observation motion_terrain \
  --checkpoint runs/observation-smoke/checkpoints/final.pt \
  --seed 100000 --episodes 20 --trajectories --output runs/observation-evaluation
python -m sidescroller.rl.playback --run runs/observation-smoke
```

Each run's `config.json` and `metadata.json` record mode, version, dimension,
ordered feature names, per-feature scaling and probe semantics. Evaluation
suites record the same representation and retain all Phase 2A metrics/traces.
Run playback restores the saved representation; recorded evaluation replay also
restores it and rejects observation overrides.

New `.pt` exports contain `format_version`, `observation` metadata and
`state_dict`. The shared loader requires exact representation metadata equality
before strict tensor loading. Shape agreement alone is insufficient. Raw legacy
state dictionaries are accepted only as baseline and still undergo strict
architecture checks. This preserves historical checkpoint compatibility while
rejecting silent reinterpretation. External code that formerly called
`torch.load()` directly on new exports should use `load_policy()` or extract
`state_dict`. Exports contain weights only, not optimizer/replay/RNG resume state.

`--checkpoint-every N` and `--evaluation-every N` specify completed-episode
milestones; 0 disables each. Enabled schedules also include the final episode.
Evaluation always saves its associated checkpoint. Milestone results live at
`evaluations/episode-NNNNNN.json`, with checkpoint SHA-256, effective config,
fixed evaluation seeds, per-episode metrics and summaries. Evaluation is greedy,
uses the training device and step limit, and restores global training RNG states
and model mode. The sequential training environment is reset for evaluation and
again with the next training seed. Standalone evaluation remains CPU-only;
the initial study uses CPU throughout. Periodic results are compact metrics;
use standalone `--trajectories` for replayable diagnostic traces.

## Initial controlled experiment

[observations-ablation.toml](../configs/observations-ablation.toml) specifies
20 runs: four modes crossed with training seeds 0, 10000, 20000, 30000 and 40000.
Every run gets 1,000 episodes of at most 1,000 steps, with the same baseline
rewards, optimizer, exploration settings, target updates and hidden layers.
Different input sizes necessarily change first-layer parameter counts and random
initialization draws; using the same seed does not pair identical hidden weights.
The study compares the practical representation packages under fixed hidden
architecture, not equal total parameter counts or equal wall time. Episode caps
are fixed, so successful/failed episodes can yield different interaction totals.

Checkpoints and greedy evaluation occur every 100 episodes and at the end.
Every milestone uses the same 100 held-out seeds, 100000–100099, with a
1,000-step limit on Level 1. Training seed ranges are disjoint between
replicates and from evaluation. Seeds affect enemies and action streams; they
do not generate independent level layouts.

```sh
# Print the resolved 20-job plan without creating runs or launching training.
python -m sidescroller.experiments.ablation \
  --plan configs/observations-ablation.toml --output runs/phase2b-study

# Launch separately when ready for the long study; output must be new.
python -m sidescroller.experiments.ablation \
  --plan configs/observations-ablation.toml --output runs/phase2b-study --execute

# Inspect completed milestones, including a partially completed study.
python -m sidescroller.experiments.ablation \
  --output runs/phase2b-study --summarize
```

The executable plan records full resolved settings and commands in `study.json`.
Each run refuses reuse of an existing directory. A failed job stops the study;
there is no automatic resume. Summarization preserves each replicate's complete
secondary metrics and marks groups with missing training replicates incomplete.

The primary endpoint is **final checkpoint greedy success rate**, reported for
every training seed, then as mean and sample standard deviation across the five
training seeds. Secondary measures are maximum horizontal progress, episode
length, pooled action distribution and termination causes, with milestone curves
for learning dynamics. `comparison.json` retains per-seed summaries for these
measures; per-episode data remain in each run. Do not select a best checkpoint
post hoc or declare a winner from one run. Report variability and paired
per-training-seed differences before interpreting a consistent effect; confidence
intervals should resample training replicates, not treat all evaluation episodes
as independent training runs. Reserve any additional evaluation seeds for a
follow-up confirmation if milestone results guide further design choices.

## Verification

The original golden fixture is unchanged. Tests cover all four dimensions and
baseline prefixes, deterministic resets/trajectories, signed motion and landing
then takeoff, solid/empty/water distinctions, body obstacles, occlusion, bounded
probe depth, world boundaries, airborne geometry, metadata tampering, legacy
weights, variant CLI round trips and exact recorded replay. Enabling milestone
evaluation is tested to leave episode logs and final weights identical for all
four modes. The study planner checks fixed settings and disjoint seed ranges;
summary tests retain replicate details and identify incomplete groups.
CI runs the full tests and short train/evaluate smoke jobs for every mode.

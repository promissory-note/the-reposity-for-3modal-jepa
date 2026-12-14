# ART-JEPA Wave 1 Plan and Status

- Date: 2026-12-12
- Base model: `stage26_jepa26m4_expanded_s42` (26M-class 4-layer, 421 train, 3-seed best)
- Data: stage26 train 421 / val 80 / test 372; stage32 test 382 for P17 held-out
- Hardware: RTX 5070 Laptop 8GB; no concurrent GPU training
- No external LLM, no external pretrained core weights, no new large downloads

## P0 result

See `reports/art/ART_P0_PERFORMANCE_BASELINE.md`.

- Full train step: ~70 ms at micro-batch 2
- Peak GPU memory: ~773 MiB
- Shared predictor: ~6 ms per step
- `prepare_batch`: ~239 ms with `num_workers=0`
- Main wall-clock bottleneck: CPU data pipeline, not GPU or predictor depth
- Consequence: P1 is a representation experiment, not a speed win; P2 adaptive
  computation is low value at this scale; P3 should optimize the data pipeline.

## P0 decisions

| ART module | Decision |
|---|---|
| P0 profiling | done |
| P1 looped predictor | screen now |
| P2 adaptive computation | defer; predictor is only ~6 ms of step |
| P3 shared execution | replace with data-loader workers; M-JEPA multi-mask not applicable |
| P4 learned optimizer | reject for now; 421 windows / 12k steps cannot support meta-training |
| P5 NeDO solver | defer; no differentiable state/action objective yet |

## Wave 1 experiments

All use stage26 421, effective batch 16, 12k max steps, val every 50 optimizer
steps, early-stop patience 8, seed 42, and the validated centered/unified recipe.
`num_workers=2` is enabled for queued runs.

| ID | Change | Status |
|---|---|---|
| A | target fusion fixed 0.2/0.2/0.6 -> adaptive | negative early screen |
| P1-loop2 | shared predictor: 2-layer block x 2 loops | positive 1-seed screen |
| P1-loop4 | shared predictor: 1-layer block x 4 loops | negative on uncentered test |
| R | residual target: predict future minus context anchor | negative early screen |

### A result

Stopped at step 2000 because validation was far behind the fixed baseline:
`0.13703` vs `0.07408`. Stage26 test `0.139697`; stage32 test `0.143200`.
Gates pass only because temporal is also weak; this is a quality regression.

### P1-loop2 result

See `reports/art/ART_P1_LOOP2_REPORT.md`.

- online parameters: 12,648,032 vs 13,637,856 (-7.3%)
- 3-seed mean validation: ~0.0351
- stage26 test 3-seed mean: 0.035343 / centered 0.052604
- baseline 3-seed mean: 0.036381 / 0.054321
- stage32 test 3-seed mean: 0.040087 / centered 0.056956
- current fixed 421 stage32: 0.041820 / 0.054890
- all seeds pass P05/P24/P31 and P17_01/P17_03; P22/P35/P37 fail as expected
- higher seed variance than baseline; candidate parameter-efficiency result

### P1-loop4 result

- best validation 0.039360
- stage26 test 0.039973 / centered 0.051093
- stage32 test 0.045034 / centered 0.055737
- better than baseline only on centered; worse than loop2 on uncentered
- not adopted; loop2 is the better parameter/efficiency point

### Residual skip result

Stopped at step 7385 because validation was behind the fixed baseline:

```text
best validation: 0.047339 at 5600 (baseline best 0.036201)
stage26 test:    0.049047 / centered 0.067284
stage32 test:    0.053522 / centered 0.071818
```

Not adopted. The context-anchor skip did not improve the unified target.

### Adaptive + prior result

Stopped at step 4523 because validation was behind fixed:

```text
best validation: 0.053952 at 4400
stage26 test:    0.052826 / centered 0.072630
stage32 test:    0.057883 / centered 0.076774
```

Not adopted. The target-fusion line is negative in both fixed-prior and
no-prior forms.

Outputs:

```text
checkpoints/art_a_adaptive_421_s42/
checkpoints/art_p1_loop2_421_s42/
checkpoints/art_p1_loop4_421_s42/
checkpoints/art_residual_421_s42/
reports/art/<name>_stage26_test/
reports/art/<name>_stage32_test/
```

Queue: `scripts/run_art_wave1_queue.sh`; logs under `logs/art/`.

## Gates

Every screen must report:

- unified predicted error vs temporal control;
- centered predicted error vs centered temporal control;
- P05/P24/P31/P17 per-source results;
- target rank and temporal rank;
- parameter count and measured step time.

A candidate is retained only if it passes both uncentered and centered gates,
does not regress the informative sources, and is not worse than the fixed
stage26 3-seed baseline. A 1-seed positive screen goes to 3 seeds; a negative
screen is recorded and not adopted.

Wave2b completed: loop2 seeds 43/44 and adaptive+prior seed 42.
See `reports/art/ART_P1_LOOP2_REPORT.md` for the 3-seed loop2 result.

## Wave 2 backlog

- Structured action conditioning: EPIC verb/noun/action IDs from context only;
  no future action labels.
- New participants, not more windows from the same participant; P17_04 retry.
- AR focused fixes: scheduled sampling, per-chunk loss, residual AR, 250 ms AR.
- LM state-to-text retrieval/ranking or FiLM; no caption-weight increase.
- Audio encoder/target audit; no loss-weight-only changes.

## Not doing

- P2 adaptive routing before P1 evidence.
- P4 learned optimizer.
- P5 NeDO solver.
- Artificial multi-mask M-JEPA execution.
- More same-participant windows.
- Linear attention or global motion conditioning.
- Target-side adaptive fusion without a prior (and the prior form also failed).

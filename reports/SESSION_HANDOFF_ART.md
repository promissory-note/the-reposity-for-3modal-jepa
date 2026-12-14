# TAV-JEPA ART Wave 1 Handoff

- Date: 2026-12-12
- Project: `/home/promissory/Documents/TAV-JEPA-C`
- Base best: `checkpoints/stage26_jepa26m4_expanded_s42..44` (26M-class, 421 train, 3 seeds)
- New work: uncommitted; no push
- GPU: RTX 5070 Laptop 8GB; disk ~13 GiB free after cache cleanup

## Starting point

- Best fixed model: stage26 421, 3-seed test 372 predicted
  `0.036381 ± 0.000422`, centered `0.054321 ± 0.003081`.
- Current 421 model on stage32 test 382 (incl. P17):
  `0.041820 / 0.054890`.
- P05/P24/P31/P17 informative; P22/P35/P37 degenerate.
- 584/436 train sets were worse than 421.

## ART P0

See `reports/art/ART_P0_PERFORMANCE_BASELINE.md`.

```text
full train step:      70.2 ms at micro-batch 2 (num_workers=0)
peak GPU memory:      772.5 MiB
shared predictor:     ~6.0 ms
prepare_batch:        239 ms
```

Conclusion: CPU data pipeline dominates wall time; predictor depth is not the
main bottleneck. `num_workers=2` was added and greatly shortened wall time.
P2 adaptive computation is low value; P4 learned optimizer and P5 NeDO solver
are deferred/rejected for the current data scale.

## Implemented architecture flags

`src/tav_jepa/models/jepa.py`:

- `target_fusion_mode: fixed | adaptive`
- `target_fusion_prior: true|false` (adaptive score + log fixed prior)
- `target_fusion_temperature`
- `residual_target` (predictor output + context anchor)
- `shared_predictor_loops` (weight-tied shared predictor block)

`src/tav_jepa/models/predictor.py`:

- `SharedPredictor(recurrent_loops=...)`: block layers =
  `max(1, predictor_layers // recurrent_loops)`, decoder applied
  `recurrent_loops` times; `decode()` shared by normal prediction and AR.

`scripts/train_stage19d_video_pe.py`:

- `--shared-predictor-loops`
- `--target-fusion-mode`, `--target-fusion-temperature`,
  `--target-fusion-prior`
- `--residual-target`
- `--num-workers`

`configs/base.yaml` defaults added, all off/neutral:
`shared_predictor_loops=1`, `target_fusion_mode=fixed`,
`target_fusion_prior=false`, `residual_target=false`.

Tests: `tests/test_art_architecture.py` (3 tests), targeted suite passed.

## Wave 1 results

### A adaptive target fusion: negative screen

Stopped at step 2000 because validation was far behind fixed:

```text
validation: 0.13703 (fixed baseline same step: 0.07408)
stage26 test: 0.139697 / centered 0.223522
stage32 test: 0.143200 / centered 0.226874
```

Not adopted. The no-prior adaptive weights likely over-weight weak targets;
an adaptive+prior variant is queued.

### P1-loop2: positive 3-seed screen

2-layer block applied twice; online params 12,648,032 vs 13,637,856 (-7.3%).

```text
stage26 test 3-seed mean: 0.035343 / centered 0.052604
baseline 3-seed mean:     0.036381 / 0.054321
stage32 test 3-seed mean: 0.040087 / centered 0.056956
fixed 421 stage32:        0.041820 / 0.054890
P05/P24/P31:             pass U/C (all seeds)
P17_01/P17_03:           pass U/C (all seeds)
P22/P35/P37:             fail as expected
```

Loop2 is better than the fixed baseline on the 3-seed stage26 mean and on
stage32 uncentered, with ~1M fewer online params, but with higher seed variance.
Stage32 centered is slightly worse; P17 has only 10 windows, so that difference
is not conclusive.

Baseline seed42: 0.036891 / 0.050320 on stage26; baseline 3-seed mean
0.036381 / 0.054321. Loop2 is a positive parameter-efficiency candidate with
~1M fewer online params; 3 seeds are complete.

Report: `reports/art/ART_P1_LOOP2_REPORT.md`.

### P1-loop4: negative on uncentered

1-layer block applied four times.

```text
best validation: 0.039360
stage26 test:    0.039973 / centered 0.051093
stage32 test:    0.045034 / centered 0.055737
```

Worse than loop2; not adopted.

### Residual skip: negative

Stopped at step 7385.

```text
best validation: 0.047339 at 5600
stage26 test:    0.049047 / centered 0.067284
stage32 test:    0.053522 / centered 0.071818
```

Not adopted.

### Adaptive + prior: negative

Stopped at 4523 because validation was behind fixed:

```text
best validation: 0.053952 at 4400
stage26 test:    0.052826 / centered 0.072630
stage32 test:    0.057883 / centered 0.076774
```

Not adopted. Target-side adaptive fusion is negative in both no-prior and
prior forms.

## Current status

All ART Wave 1 and Wave 2b queues are finished. No training is running.

```text
wave1 queue:  logs/art/wave1_queue.log (finished)
wave2b queue: logs/art/wave2b_queue.log (finished)
```

Each run used 12k max steps, val every 50 optimizer steps, early-stop patience 8,
`num_workers=2`, stage26 421. Evaluations are in
`reports/art/<name>_stage26_test/` and `_stage32_test/`.

Full test suite after ART changes: 242 passed.

## Next decisions

- If loop2 3-seed holds: adopt as a candidate parameter-efficient variant, or
  test loop2 + adaptive prior / action conditioning.
- If loop2 does not hold: keep fixed stage26 best; record loop2 as seed-sensitive.
- Wave 3 (not implemented): structured EPIC verb/noun action conditioning from
  context only; more new participants; AR scheduled sampling/residual/250 ms;
  LM retrieval/FiLM; audio encoder/target audit.
- Do not run P2/P4/P5 now; P2 predictor compute is tiny, P4/P5 are out of scope.
- No commit/push; all ART code and results are uncommitted.

## Key files

```text
reports/art/ART_P0_PERFORMANCE_BASELINE.md
reports/art/ART_WAVE1_PLAN.md
reports/art/ART_P1_LOOP2_REPORT.md
scripts/profile_art_p0.py
scripts/run_art_wave1_queue.sh
scripts/run_art_wave2b_queue.sh
scripts/train_stage19d_video_pe.py
src/tav_jepa/models/jepa.py
src/tav_jepa/models/predictor.py
tests/test_art_architecture.py
checkpoints/art_a_adaptive_421_s42/
checkpoints/art_p1_loop2_421_s42/
checkpoints/art_p1_loop4_421_s42/
checkpoints/art_residual_421_s42/
```

## HADES audit (2026-12-12)

- `reports/hades/P0_AUDIT_REPORT.md`: repo/checkpoint/data audit.
- `reports/hades/checkpoint_inventory.csv`: all 187 summary records.
- `reports/hades/P1_METRIC_AUDIT_REPORT.md`: metric/baseline/P17 audit.
- `reports/hades/P1_STAGE26_TEST_METRICS.json`: bootstrap baselines.
- `reports/hades/P2_PROXY_PRELIMINARY.md`: short-training proxy audit; preliminary fail.
- `reports/hades/P0_P1_STATUS.md`: checklist and decision.
- Decision: do not start HADES P3 or EGN; move to P5 action/data/LM diagnostics.
- Ollama must be unloaded before GPU evaluation; it used ~6.6 GiB and caused OOM.

## Action conditioning screen (2026-12-12)

- Context-only EPIC verb/noun embeddings added as one memory token.
- Manifests: `data/manifest/action/stage26_action_*.jsonl`.
- Validation improved (0.0316 vs 0.0362), but test regressed:
  stage26 U 0.04268/C 0.09667 vs fixed 0.03689/0.05032.
- Rejected; do not promote. Report: `reports/hades/ACTION_CONDITIONING_REPORT.md`.
- Checkpoint: `checkpoints/action_ctx_421_s42/`.
- Full tests: 243 passed.

## Cleanup and new participant audit (2026-12-13)

- Deleted 212 old asset paths, 27.27 GiB freed.
- Disk now ~34 GiB free.
- Kept stage26 fixed, loop2, action_short, LM; deleted old Stage19–25, negative ART/action, HADES/online weights.
- Downloaded P18_01, P18_10, P32_02 (md5 ok); P32_08 removed because no strict windows.
- New participant audit (28 windows, 3 sources):
  - fixed: U 0.046810 / C 0.059029
  - short action 3 seeds: U 0.047169 / C 0.054012
  - fixed still best U; action better centered; no promotion.
- Report: `reports/hades/NEW_PARTICIPANT_AUDIT.md`
- Tests: 224 passed, 20 skipped due deleted optional real-media fixtures; no failures.

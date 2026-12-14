# HADES Evolution 2-Iteration Pilot

- Date: 2026-12-12
- Status: completed; both iterations rejected
- Base current: `checkpoints/art_p1_loop2_421_s42/checkpoints/best.pt`
- Three modalities: full tri-modal model; no modality removed
- Search: predictor layers / loops / FF
- Protocol: 2 children per iteration, 6k screen, top 1 full 12k
- Promotion: validation U+C must improve and pass temporal gates; test is reported only
- No EGN, no MCTS, no arbitrary graph yet

## Iteration 1

Screen:

```text
l3/loop2/ff512  score 0.098267
l2/loop2/ff512  score 0.102647
current loop2   score 0.083889
```

Final top screen: l3/loop2/ff512

```text
final score 0.095194 vs current 0.083889 -> rejected
```

## Iteration 2

Screen:

```text
l4/loop2/ff256  score 0.104872
l4/loop1/ff512  score 0.108232
```

Final top screen: l4/loop2/ff256

```text
final validation U 0.042351 / C 0.063101
final test       U 0.042324 / C 0.062224
candidate score  0.105451 vs current 0.083889 -> rejected
```

## Result

- Iteration 1 rejected: l3/loop2/ff512.
- Iteration 2 rejected: l4/loop2/ff256.
- Final checkpoint remains the loop2 candidate:
  `checkpoints/art_p1_loop2_421_s42/checkpoints/best.pt`.
- No architecture promotion occurred.
- The two iterations show the current predictor space is flat around loop2
  under full-model validation.
- This is a negative self-evolution result, not a broken pipeline.

## Continuous-learning gate

`scripts/promote_checkpoint_v2.py` was added and dry-run on the existing
`checkpoints/online/candidates/dryrun` candidate against the current stage26
checkpoint. It was rejected for both overall and per-source regressions.
History: `checkpoints/online/promotion_history.jsonl`;
decision: `reports/hades/continuous_gate_dryrun/promotion_decision.json`.

## Notes

- The current loop2 candidate is strong; early mutations did not improve it.
- Screen scores are clearly worse; this is consistent with the earlier finding
  that predictor-head changes have a flat landscape.
- This is a valid negative result for the current search space.

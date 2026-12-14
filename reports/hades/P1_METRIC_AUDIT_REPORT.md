# HADES-JEPA P1 Metric Audit Report

- Date: 2026-12-12
- Scope: evaluation audit only; no training
- Data: `data/manifest/stage26_trimodal_test.jsonl` (372 samples, 1488 slots)
- Checkpoints:
  - `stage26_jepa26m4_expanded_s42` (fixed baseline)
  - `art_p1_loop2_421_s42` (loop2 candidate)
- Machine-readable results: `reports/hades/P1_STAGE26_TEST_METRICS.json`

## 1. Metric definitions

### 1.1 Prediction error

`src/tav_jepa/evaluation/metrics.py:masked_latent_error`

For all valid slots:

```text
normalize prediction and target to unit L2
cosine_loss = mean(1 - cos(pred, target))
smooth_l1  = SmoothL1(pred_norm, target_norm)
error      = cosine_loss + smooth_l1
```

It is not a pure MSE. It ranges roughly [0, 2] for random directions and is
scale-normalized. Lower is better.

### 1.2 Uncentered vs centered

- `centered_predicted` subtracts the global target feature mean, computed once
  over all valid target slots in the split.
- It is **not** per-sample subtraction and **not** per-source subtraction.
- This isolates sample-specific deviations from the global mean.
- `mean` baseline is the global mean expanded to every slot; `centered_mean`
  is therefore very large (the model must predict deviations).

### 1.3 Temporal-shifted control

`scripts/evaluate_stage19d.py:_temporal_shift_permutation`

- Groups samples by video.
- Sorts by anchor time.
- For each sample, picks a donor target at least 5 seconds away; if none, uses
  the circular half-offset target.
- The target tensor and mask are permuted together.
- This tests whether the model beats a same-video but wrong-time future.

### 1.4 Per-source and source-balanced metrics

- Group by `video_id` from manifest `extra`.
- “Informative” source: temporal-shifted error > 0.01.
- `source_balanced_*`: mean over informative sources, not sample-count weighted.
- This prevents a large source from hiding a failed source.

### 1.5 Target rank

`src/tav_jepa/losses/regularization.py:effective_rank`

- Centers features, computes SVD.
- Uses entropy of squared singular values.
- `mean_energy_fraction` is the fraction of energy in the global mean.
- Low rank or high mean energy indicates low information / static targets.

## 2. Mask and alignment

- Stage26 test: 372 samples, 1488 valid slots = 4 slots/sample.
- Stage32 test: 382 samples, 1528 valid slots.
- The evaluator checks `prediction.shape == target.shape` and
  `mask.shape == prediction.shape[:2]`.
- Temporal target and mask are permuted with the same index tensor.
- Mean and random baselines use the same mask.
- No future input is passed to the predictor in this audit; the future is only
  encoded by the EMA target inside the model call.

## 3. Simple baselines on stage26 test

Both models use their own target encoder for baselines; therefore mean/temporal
values can differ slightly between checkpoints even on the same manifest.

### Fixed stage26 seed42

```text
predicted:              0.036891
mean:                   0.566932
temporal_shifted:       0.183782
random:                 1.005715
shuffled_target:        0.182134
centered_predicted:     0.050320
centered_mean:          1.002604
centered_temporal:      0.216074
centered_random:        1.006126
centered_shuffled:      0.214555
```

### ART P1-loop2 seed42

```text
predicted:              0.036776
mean:                   0.603594
temporal_shifted:       0.184641
random:                 1.005371
shuffled_target:        0.181913
centered_predicted:     0.046449
centered_mean:          1.002604
centered_temporal:      0.210225
centered_random:        1.005465
centered_shuffled:      0.207757
```

The model is far better than mean/random/shuffled, and clearly better than the
temporal-shift control on both uncentered and centered metrics.

## 4. Paired bootstrap

2,000 bootstrap resamples over samples; negative difference = model better.

### Fixed stage26 seed42

```text
predicted - temporal:          -0.1471  CI [-0.1684, -0.1260]  P(model better)=1.00
centered - centered temporal:  -0.1656  CI [-0.1899, -0.1419]  P(model better)=1.00
predicted - mean:              -0.5300  CI [-0.5352, -0.5248]
centered - centered mean:      -0.9523  CI [-0.9533, -0.9511]
```

### ART P1-loop2 seed42

```text
predicted - temporal:          -0.1481  CI [-0.1693, -0.1271]  P(model better)=1.00
centered - centered temporal:  -0.1637  CI [-0.1870, -0.1405]  P(model better)=1.00
predicted - mean:              -0.5668  CI [-0.5719, -0.5618]
centered - centered mean:      -0.9561  CI [-0.9577, -0.9544]
```

The improvement over mean/random/persistence is stable at the sample level.
However, the sample bootstrap is too optimistic for temporal/persistence
comparisons because samples within a video are correlated.

### Cluster bootstrap by video / participant

`scripts/evaluate_evolution.py` now resamples whole videos/participants:

```text
fixed seed42:
  predicted - temporal:          -0.1472  CI [-0.3199, +0.0033]
  centered - centered temporal:  -0.1661  CI [-0.3692, +0.0108]
  predicted - mean:              -0.5302  CI [-0.5448, -0.5160]

loop2 seed42:
  predicted - temporal:          -0.1482  CI [-0.3195, +0.0010]
  centered - centered temporal:  -0.1641  CI [-0.3590, +0.0055]
  predicted - mean:              -0.5670  CI [-0.5774, -0.5581]
```

With only 6 video/participant clusters, the temporal comparison is not
statistically significant at the cluster level. The model is clearly better
than mean/random/persistence, but “better than temporal” requires more
participants/sources. This is a core reason architecture selection is noisy.

This does not solve architecture-selection noise; that is P2.

## 5. Per-source results

### Fixed stage26 seed42

```text
P05_03   U 0.0449  C 0.0565  pass
P24_08   U 0.0455  C 0.0550  pass
P31_08   U 0.0393  C 0.0589  pass
P22_115  U 0.0303  C 0.0706  fail (degenerate temporal)
P35_109  U 0.0315  C 0.0717  fail (degenerate temporal)
P37_102  U 0.0321  C 0.0723  fail (degenerate temporal)
```

### ART P1-loop2 seed42

```text
P05_03   U 0.0470  C 0.0640  pass
P24_08   U 0.0475  C 0.0580  pass
P31_08   U 0.0445  C 0.0674  pass
P22_115  U 0.0286  C 0.0568  fail (degenerate temporal)
P35_109  U 0.0294  C 0.0579  fail (degenerate temporal)
P37_102  U 0.0305  C 0.0598  fail (degenerate temporal)
```

The failed sources are the known degenerate sources: their temporal control is
already very low, so the model is not adding dynamic information there. They
must not be used alone to claim overall success or failure.

## 6. Target rank

From the loop2 stage26 test evaluation:

```text
unified target: n=1488 rank=7.47 (fixed) / 7.40 (loop2)
video target:   n=1488 rank=11.00 cosine=0.2588 centered_cosine=-0.0034
audio target:   n=1488 rank=3.34  cosine=0.6513 centered_cosine=0.0099
text target:    n=1144 rank=8.86  cosine=0.7566 centered_cosine=0.0076
```

Mean energy fraction is near zero for the unified target, so this is not merely
a global-mean target. But rank is far below the 192-dimensional capacity, and
audio is especially low-rank. This supports the earlier diagnosis: target
information, not model capacity, is the main limitation.

## 7. P17 clarification

`P17` is an EPIC participant, not a metric.

```text
stage32 test 382 = stage26 test 372 + P17_01 (3) + P17_03 (7)
P17_total = 10 windows = 40 valid slots
```

- P17_01 is consistently passed.
- P17_03 is passed in the gate but has high absolute error (~0.245–0.313).
- Ten windows are too few and too noisy for architecture selection.
- Use P17 only as final held-out evidence, not as the search validation set.

## 8. Verdict

**P1 passes conditionally.**

- The model is clearly better than mean/random/persistence controls.
- Temporal control is not significant under source-level cluster bootstrap
  with only 6 sources; more participants are needed for decisive claims.
- Centered and per-source controls are meaningful and should be mandatory.
- Target rank confirms low-rank audio and low-rank unified targets.
- The new `scripts/evaluate_evolution.py` now includes mean, persistence,
  temporal, random, shuffled, cluster bootstrap by video/participant, per-source,
  per-modality, and centered metrics. It should become the official evaluator
  after a small compatibility check.
- P17 must not be treated as a metric or a search set.

Before P3:

1. Adopt `scripts/evaluate_evolution.py` as the official evaluator (already
   implements random/shuffled/persistence and cluster bootstrap CIs).
2. Keep P05/P24/P31/P17 as final held-out, not selection data.
3. Use validation 80 for selection; report seed variance.
4. Run P2 retrospective short-training correlation using existing logs.

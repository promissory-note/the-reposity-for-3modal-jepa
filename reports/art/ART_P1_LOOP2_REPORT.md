# ART P1-loop2: Weight-Tied Looped Shared Predictor

- Date: 2026-12-12
- Base recipe: 26M-class 4-layer, 421 train / 80 val / 372 test, seed 42
- Change: shared predictor uses a 2-layer block applied twice, instead of a
  4-layer independent decoder
- Everything else unchanged: private predictors, encoders, target bank, losses,
  fixed target fusion, centered loss, effective batch 16
- Result status: positive 3-seed screen; candidate parameter-efficient variant

## Parameters

```text
baseline online: 13,637,856
loop2 online:    12,648,032
reduction:          989,824 (-7.3%)
shared predictor baseline: 2,018,432
shared predictor loop2:    ~1,028,608 (2-layer block x 2 loops)
```

## Validation

Best validation: `0.036701` at step 8400 (early stop at 11600).

```text
baseline seed42 best validation: 0.036201 at step 10400
```

## Stage 26 test 372, 3 seeds

```text
seed  predicted  centered
42    0.036776   0.046449
43    0.036723   0.056981
44    0.032530   0.054383
mean  0.035343   0.052604
std   0.002436   0.005487
```

Baseline 3-seed mean:

```text
predicted:          0.036381 ± 0.000422
centered:           0.054321 ± 0.003081
```

The looped predictor improves the 3-seed mean on both metrics at the cost of
higher seed variance. All three seeds pass U/C.

Interpretation: the 3-seed mean is ~2.9% better uncentered and ~3.2% better
centered, with ~1M fewer online parameters. The seed variance is higher than
the fixed baseline, so this is a candidate parameter-efficiency result rather
than a decisive quality win.

## Per-source, stage26 test (seed 42)

```text
P05_03   U 0.04704  C 0.06403  pass U/C
P24_08   U 0.04750  C 0.05796  pass U/C
P31_08   U 0.04453  C 0.06736  pass U/C
P22_115  U 0.02864  C 0.05676  fail U/C (degenerate)
P35_109  U 0.02941  C 0.05792  fail U/C (degenerate)
P37_102  U 0.03054  C 0.05984  fail U/C (degenerate)
```

## Stage 32 test 382 (P17 held-out), 3 seeds

```text
seed  predicted  centered
42    0.041888   0.051352
43    0.040640   0.060665
44    0.037733   0.058852
mean  0.040087   0.056956
std   0.002132   0.004938
```

Current fixed 421 model on the same manifest: `0.041820 / 0.054890`.

All seeds pass P17_01 and P17_03. The loop2 3-seed mean is better uncentered
(0.040087 vs 0.041820) but slightly worse centered (0.056956 vs 0.054890);
the centered difference is within seed variance and comes from 10 P17
validation windows, so it is not conclusive.

## Loop4 comparison

```text
loop4 best validation: 0.039360
loop4 stage26 test:    0.039973 / centered 0.051093
loop4 stage32 test:    0.045034 / centered 0.055737
```

Loop4 is worse than loop2 on uncentered quality and worse than the baseline on
uncentered stage26/stage32, although its centered score is still better than the
fixed baseline on stage26. Loop2 is the better parameter-efficiency point.

## Caveats

- Three seeds are complete, but seed variance is higher than the baseline.
- Training used `num_workers=2`; efficiency comparison must be measured under
  the same loader settings. The observed wall-clock reduction is mostly from
  data-loader workers, not from the looped predictor.
- The 2-layer block x 2 loops has fewer shared-predictor parameters but the
  same nominal depth (4 applications). This is a parameter-efficiency result,
  not yet a FLOPs or latency win.
- P22/P35/P37 remain degenerate and are not evidence against the looped
  predictor.

## Next

- Controlled step-time/latency measurement with identical data loader settings.
- Compare loop2 with/without adaptive target fusion or action conditioning.
- Consider loop2 as the new parameter-efficient candidate, not as a settled
  quality improvement.

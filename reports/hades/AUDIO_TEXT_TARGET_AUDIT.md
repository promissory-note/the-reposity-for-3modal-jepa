# Audio/Text Target Audit

- Date: 2026-12-13
- Base: stage26 fixed seed42, stage26 test 372
- Purpose: explain why audio/text are not used by the model.

## Target rank

```text
unified target rank ≈ 7.47 / 192
video target rank   ≈ 8.48
text target rank    ≈ 3.25
audio target rank   ≈ 2.11
```

Mean energy fraction is low, so this is not a pure global-mean target.  
But audio/text future features are extremely low-rank.

## Modality ablation

```text
full:       U 0.036891 / C 0.050320
drop video: U 0.150462 / C 0.186992
drop audio: U 0.036984 / C 0.050742
drop text:  U 0.036996 / C 0.049472
```

The model is functionally video-centric.

## Action conditioning

Short-lookback action is the current best 3-seed candidate:

```text
stage26 U 0.034155 / C 0.049569
stage32 U 0.039567 / C 0.054439
```

This confirms that adding a relevant condition can improve the same model, even
when audio/text targets are weak.

## Conclusion

1. Audio/text are not ignored because of fusion weights alone.
2. Their future targets are too low-rank / uninformative.
3. Equal fusion and stronger modality dropout both failed.
4. Next must be:
   - audio encoder/target audit (order sensitivity, pooling);
   - text target informativeness;
   - cross-modal auxiliary prediction;
   - new participants/data.
5. Do not continue fusion-weight or dropout sweeps.

Artifacts:

```text
reports/hades/MODALITY_ABLATION_REPORT.md
reports/hades/WAVE_MODALITY_REPORT.md
reports/hades/ACTION_CONDITIONING_REPORT.md
```

## Audio order audit

`scripts/audit_audio_order.py` on stage26 test:

```text
audio target rank:                 2.11
reversed-audio target cosine:      0.9891
original unified error:            0.036891
shuffled context-audio error:      0.036878
shuffle delta:                    -0.000013
```

Interpretation:

- reversing the future audio barely changes the target (cosine 0.989);
- shuffling context audio barely changes prediction error;
- the audio encoder/target is effectively order-insensitive;
- the model is not using audio at all.

This is stronger than "audio has low weight": the audio representation itself
collapses temporal order.

Artifacts:

```text
scripts/audit_audio_order.py
reports/hades/AUDIO_ORDER_AUDIT.json
```

## Audio mel-diff experiment

Added `audio_input_mode=mel_diff` (mel + temporal difference) on top of
short-lookback action.

```text
stage26: U 0.035971 / C 0.056180
stage32: U 0.041186 / C 0.060616
```

Short-lookback baseline:

```text
stage26: U 0.034155 / C 0.049569
stage32: U 0.039567 / C 0.054439
```

Mel-diff improves audio target rank slightly (2.11 -> 3.31) and reversed-target
cosine (0.989 -> 0.978), but prediction is worse and shuffled context audio
still has zero effect (`delta=0.000004`).

Conclusion: mel-diff is rejected. Audio order alone is not enough; the model
still does not use audio context, and the unified target remains video-dominated.

## Text order audit

`scripts/audit_text_order.py` on stage26 test:

```text
text target rank:                 3.68
reversed-text target cosine:      0.7088
original unified error:           0.036891
shuffled context-text error:      0.036918
shuffle delta:                    0.000027
```

Interpretation:

- text target is order-sensitive (cosine 0.709), unlike audio;
- but shuffling context text has almost no effect on prediction;
- the model's video path ignores text context even though the target has
  temporal structure.

This means audio and text need different fixes:

- audio: encoder/target order is broken;
- text: target has order, but context text is not used by the predictor.

Artifacts:

```text
scripts/audit_text_order.py
reports/hades/TEXT_ORDER_AUDIT.json
```

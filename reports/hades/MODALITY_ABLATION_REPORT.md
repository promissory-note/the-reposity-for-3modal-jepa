# Modality and Action Ablation on stage26-fixed

- Date: 2026-12-13
- Base: stage26 fixed seed42, stage26 test 372
- Action model: action token seed42, action manifests
- Evaluation: `scripts/evaluate_evolution.py` with context-modality / action removal

## Fixed model

```text
full:        U 0.036891 / C 0.050320
drop video:  U 0.150462 / C 0.186992
drop audio:  U 0.036984 / C 0.050742
drop text:   U 0.036996 / C 0.049472
```

Interpretation:

- Video is the dominant modality; removing it causes a large collapse.
- Audio contributes almost nothing on this test.
- Text contributes almost nothing on this test.
- The architecture is tri-modal, but the learned model is effectively video-centric.

## Action model

Action token seed42 with actions:

```text
full action:       U 0.032525 / C 0.049644
drop actions:      U 0.042683 / C 0.096671
```

Interpretation:

- Action conditioning is genuinely used; removing it causes a large regression.
- This explains why action token improves uncentered test error.
- The action model was trained with context-only verb/noun labels.

## Action dropout

Action token + action dropout 0.3, seed42:

```text
stage26: U 0.033770 / C 0.057688
stage32: U 0.038067 / C 0.061632
```

Dropout at 0.3 did not improve over action token without dropout
(`0.032525 / 0.049644` on stage26). Do not adopt 0.3 blindly.

## Conclusions

1. The current fixed model is not truly using audio/text; this is a real multimodal failure.
2. Video-only is doing almost all the work.
3. Action conditioning is useful, but needs a better regularization scheme than 0.3 dropout.
4. Audio target/encoder needs a separate fix; increasing audio loss weight alone is unlikely to help.
5. Evaluation should always include modality ablation; a tri-modal architecture can still be functionally unimodal.

Artifacts:

```text
reports/hades/ablation_fixed_drop_video/
reports/hades/ablation_fixed_drop_audio/
reports/hades/ablation_fixed_drop_text/
reports/hades/ablation_action_drop_actions/
reports/hades/action_drop_stage26/
reports/hades/action_drop_stage32/
```

# Action Conditioning on stage26-fixed

- Date: 2026-12-13
- Base: stage26 fixed 421, 26M 4-layer, tri-modal
- Data: EPIC context-only verb/noun classes
- Two injection modes: action memory token, action FiLM
- Default remains stage26 fixed until 3-seed confirmation

## Data coverage

```text
train 391/421 = 92.9%
validation 80/80 = 100.0%
test 357/372 = 96.0%
stage32 test 362/382 = 94.8%
```

Manifests:

```text
data/manifest/action/stage26_action_train.jsonl
data/manifest/action/stage26_action_validation.jsonl
data/manifest/action/stage26_action_test.jsonl
data/manifest/action/stage32_action_test.jsonl
```

Only context events are used. Future action labels are not injected.

## Evaluator bug fixed

The first action evaluation used `load_data_config()` inside `prepare_batch`,
so the checkpoint's `context_action_condition` was not applied and action
inputs were silently omitted. `scripts/evaluate_evolution.py` and
`scripts/evaluate_stage23_unified.py` now merge the checkpoint model config
into the batch config before `prepare_batch`.

This means the earlier negative action-token result was an inference bug, not a
model result.

## Action token with actions

Seed 42:

```text
stage26 test 372: U 0.032525 / C 0.049644
stage32 test 382: U 0.036942 / C 0.053790
fixed stage26:    U 0.036891 / C 0.050320
fixed stage32:    U 0.041820 / C 0.054890
```

Per-source stage26:

```text
P05 U 0.0432 / C 0.0572  (fixed 0.0449 / 0.0565)
P24 U 0.0423 / C 0.0566  (fixed 0.0455 / 0.0550)
P31 U 0.0384 / C 0.0530  (fixed 0.0393 / 0.0589)
P22/P35/P37 fail as expected
```

P17_01/P17_03 pass the temporal gate; P17_03 absolute error remains high.

Cluster bootstrap vs temporal still has an upper CI near zero because there are
only six sources; treat this as encouraging, not final.

Seeds 43/44 complete:

```text
seed42 stage26 U 0.032525 / C 0.049644
seed43 stage26 U 0.032945 / C 0.056067
seed44 stage26 U 0.037696 / C 0.054293
3-seed mean: U 0.034389 / C 0.053335

seed42 stage32 U 0.036942 / C 0.053790
seed43 stage32 U 0.038424 / C 0.060580
seed44 stage32 U 0.043381 / C 0.059874
3-seed mean: U 0.039582 / C 0.058081
```

Comparison:

```text
fixed 3-seed: U 0.036381 / C 0.054321
loop2 3-seed: U 0.035343 / C 0.052604
action token: U 0.034389 / C 0.053335
```

Action token has the best uncentered mean, but centered is slightly worse than
loop2 and stage32 centered is worse. Seed variance is high. It is a candidate,
not a new default.

Action token + loop2 (one seed):

```text
stage26: U 0.032507 / C 0.049603
stage32: U 0.036968 / C 0.053725
```

This is essentially identical to action token alone, so loop2 does not add a
clear second gain on top of action conditioning.

## Action FiLM with actions

Three seeds:

```text
seed42 U 0.040482 / C 0.044513
seed43 U 0.042289 / C 0.052538
seed44 U 0.036465 / C 0.042725
```

Mean is better centered but worse uncentered than fixed. FiLM is not the
preferred mode so far; token is the stronger candidate.

## Decision

- Action memory token finishes as a 3-seed candidate with the best uncentered
  mean, but worse stage32 centered than loop2/fixed.
- It is not promoted; the fixed/loop2 baseline remains safer.
- Action FiLM is negative on uncentered quality.
- Action + loop2 one-seed check is essentially tied with action token alone.
- Tri-modal paths are unchanged; action is an extra context token.
- Current research default remains stage26 fixed until a candidate wins both
  centered/uncentered across seeds without tradeoff.

Artifacts:

```text
checkpoints/action_ctx_421_s42/
checkpoints/action_film_421_s42..44/
reports/hades/action_token_actions_s42_stage26/
reports/hades/action_token_actions_s42_stage32/
reports/hades/action_film_actions_s4*_stage*/
logs/action/
```

## Action dropout

`context_action_dropout=0.3`, action token, seed42:

```text
stage26 U 0.033770 / C 0.057688
stage32 U 0.038067 / C 0.061632
```

Worse than action token without dropout (`0.032525 / 0.049644`).
0.3 dropout is rejected; try lower dropout or participant-balanced sampling next.

## Modality ablation

See `reports/hades/MODALITY_ABLATION_REPORT.md`:

- drop video: huge collapse;
- drop audio/text: almost no change;
- drop actions: large collapse.

The model is functionally video-centric; audio/text are not actually used.

## Action dropout 0.1

Seed 42:

```text
stage26 U 0.031267 / C 0.054054
stage32 U 0.035794 / C 0.057991
```

Comparison:

```text
action token no dropout: 0.032525 / 0.049644
fixed:                   0.036891 / 0.050320
```

Dropout 0.1 improves uncentered further, but centered is worse.
It is a U-focused screen, not a comprehensive win.

## Short-lookback manifests

Prepared:

```text
data/manifest/action/stage26_action_short_train.jsonl
data/manifest/action/stage26_action_short_validation.jsonl
data/manifest/action/stage26_action_short_test.jsonl
```

Kept only actions ending within the last 1.5s of context.
Next screen if action line continues.

## Action status

- best U: action dropout 0.1 (one seed)
- best C: loop2 / fixed
- no candidate wins both
- action dropout 0.1 needs 3 seeds before promotion

## Short-lookback action (1-seed positive screen)

Only actions ending within the last 1.5s of context are kept.

Seed42:

```text
stage26 test 372: U 0.032341 / C 0.044513
stage32 test 382: U 0.036482 / C 0.048456
```

Comparison:

```text
action token full context: 0.032525 / 0.049644
fixed:                     0.036891 / 0.050320
```

Short-lookback improves both U and C versus the full-context action token on
this seed. P05/P24/P31 pass; P17 passes the temporal gate.

Seeds 43/44 are running. Do not promote until 3-seed confirmation.

## Short-lookback action, 3 seeds (new best candidate)

Only actions ending within the last 1.5s of context are kept.

```text
seed42 stage26 U 0.032341 / C 0.044513
seed43 stage26 U 0.031736 / C 0.052212
seed44 stage26 U 0.038387 / C 0.051983
stage26 mean: U 0.034155 / C 0.049569

seed42 stage32 U 0.036482 / C 0.048456
seed43 stage32 U 0.037025 / C 0.056669
seed44 stage32 U 0.045194 / C 0.058191
stage32 mean: U 0.039567 / C 0.054439
```

Comparison:

```text
fixed:       stage26 U 0.036381 / C 0.054321
             stage32 U 0.041820 / C 0.054890
loop2:       stage26 U 0.035343 / C 0.052604
             stage32 U 0.040087 / C 0.056956
action token:stage26 U 0.034389 / C 0.053335
             stage32 U 0.039582 / C 0.058081
```

Short-lookback action is better than fixed, loop2, and full-context action token
on both U and C means, on both stage26 and stage32.

Per-source P05/P24/P31 pass; P17_01/P17_03 pass the temporal gate.
P17_03 absolute error remains high.

This is now the strongest 3-seed candidate, but not promoted until an
independent new-participant audit.

## Short-lookback + action dropout 0.1

Seed42:

```text
stage26 U 0.033350 / C 0.056884
stage32 U 0.037826 / C 0.061018
```

Worse than short-lookback without dropout (`0.032341 / 0.044513`).
Action dropout with short lookback is rejected.

Participant-balanced sampling is now running.

## Short-lookback + participant-balanced sampling

Stopped at 9.8k because validation was behind short-lookback:

```text
best validation: 0.037851 at 8400
short-lookback:  0.031829 at 8000 (seed42)
```

Not adopted. Participant-balanced sampling alone did not help this dataset.

## Action line conclusion

- best candidate: short-lookback action token (3 seeds)
- short-lookback + dropout 0.1: negative
- short-lookback + participant-balanced: negative
- full-context action token: U good, C worse
- action FiLM / dropout 0.3: negative

Action line is now considered complete unless new participants arrive.

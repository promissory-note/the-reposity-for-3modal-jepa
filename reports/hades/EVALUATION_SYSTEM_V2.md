# Evaluation System v2 and Predictor-Head Evolution Pilot

- Date: 2026-12-12
- Scope: evaluation upgrade + frozen-latent predictor-head search
- No model code was changed to remove modalities; all cached context/targets are
  tri-modal.
- Full JEPA training of the search winner is running separately.

## 1. New evaluator

`scripts/evaluate_evolution.py`

It adds to the previous unified evaluator:

- mean, persistence, temporal, random, shuffled-target baselines;
- centered versions of all main baselines;
- per-source metrics;
- per-modality private-target metrics;
- cluster bootstrap by video and by participant;
- unified target rank / mean-energy diagnostic;
- explicit pass/fail selection fields.

Outputs:

```text
<output-dir>/evolution_evaluation.json
<output-dir>/evaluation_by_source.csv
```

### Sample vs cluster bootstrap

Sample-level bootstrap is overconfident because windows from one video are
correlated. Cluster bootstrap by video/participant gives much wider intervals.

Fixed seed42, stage26 test:

```text
predicted - temporal:
  sample bootstrap:  -0.1471  CI [-0.1684, -0.1260]
  cluster bootstrap: -0.1472  CI [-0.3199, +0.0033]

centered - centered temporal:
  sample bootstrap:  -0.1656  CI [-0.1899, -0.1419]
  cluster bootstrap: -0.1661  CI [-0.3692, +0.0108]
```

The model is clearly better than mean/random/persistence, but with only six
video/participant clusters the temporal comparison is not significant at the
cluster level. This is a major reason architecture selection is noisy.

## 2. Frozen-latent search protocol

To make evolution affordable, first generation freezes:

- all three encoders;
- EMA target encoder;
- context fusion.

It caches:

```text
tri-modal context joint [N, 12, 192]
tri-modal unified target [N, 4, 192]
joint mask / target mask
sample IDs and video IDs
```

Cache: `reports/hades/predictor_head_cache.pt` (~11 MB).

Search only the shared predictor:

```text
predictor_layers ∈ {2, 3, 4}
shared_predictor_loops ∈ {1, 2, 4}
dim_feedforward ∈ {256, 512}
```

This preserves all three modalities: the cached context and target are built
from the tri-modal model; the search changes only the predictor head.

## 3. Pilot search results

Protocol:

1. 8 initial candidates, 3k steps;
2. top 4, 12k steps;
3. mutate top 2 to 4 children, 12k steps;
4. best candidate, 3 seeds.

Cached-latent test results (not full JEPA):

```text
initial best (3k): layers2  U 0.03405  C 0.03576
baseline final:             U 0.01254  C 0.01548
loop2 final:                U 0.01268  C 0.01562
child_0_0 (L4 loop2 ff256): U 0.01194  C 0.01497
```

3 seeds for `child_0_0`:

```text
seed42  U 0.01194  C 0.01497
seed43  U 0.01229  C 0.01518
seed44  U 0.01232  C 0.01529
```

Observations:

- The 3k screen ranked `layers2` first, but after 12k the ranking changed.
- Head-only differences are tiny compared with the full-model seed variance.
- Cached-head errors are much lower than full JEPA errors; this is expected
  because encoders/fusion/target are frozen and the head can fit the fixed
  tri-modal state. It is not a full-model improvement.
- The search winner is `L4, loops=2, ff=256`; it is a candidate, not a result.

## 4. Full-model validation: negative

The search winner (`L4, loops=2, ff=256`) was trained on the full tri-modal
JEPA for 8.5k steps and stopped early because it was clearly behind:

```text
stage26 test 372:
  full ff256: U 0.04282 / C 0.06282
  fixed:      U 0.03689 / C 0.05032
  loop2 ff512 U 0.03678 / C 0.04645

stage32 test 382:
  full ff256: U 0.04750 / C 0.06728
  fixed:      U 0.04182 / C 0.05489
```

The cached-head winner did **not** transfer to full training. It is not adopted.
This is the key lesson: frozen-latent head search is fast, but can overfit the
fixed encoder/fusion features and produce a misleading ranking.

Artifacts:

```text
checkpoints/art_p1_loop2_ff256_421_s42/
configs/stage26_jepa_26m_ff256.yaml
logs/hades/art_p1_loop2_ff256_421_s42.log
reports/hades/evolution_eval_ff256/
reports/hades/evolution_eval_ff256_stage32/
```

## 5. Conclusions

- Evaluation v2 is more honest: cluster bootstrap prevents overclaiming from
  correlated windows.
- Frozen-latent search is fast enough for many candidates.
- But head-only search has a flat landscape: the difference between baseline,
  loop2, layers2, and the best child is small.
- Short-screen ranking is not reliable; P2 still fails.
- The cached-head winner failed full-model validation; head-only search is not
  a reliable final selector.
- The next decision must be based on full-model training, not cached-head
  numbers.
- Evaluation v2 is now usable, but self-evolution needs either:
  1. full-model validation of finalists, or
  2. a validated proxy that includes the effect of trainable encoders/fusion,
     not only frozen head fitting.
- Do not start HADES P3/EGN on the current head-only proxy.

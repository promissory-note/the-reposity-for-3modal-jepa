# HADES Task Book Status

- Date: 2026-12-12
- No training was started for this audit.
- No model code was changed by this audit.

## Checklist

- [x] P0: repo, history, checkpoint, configuration, data and resource audit
- [x] Check Stage 19B.1/19C status: historical; not the current stage
- [x] P1: metric definitions, mask alignment, simple baselines, P17 clarification
- [x] P1: target rank and centered/uncentered conflict check
- [x] P2 preliminary: retrospective short-training rank correlation
- [ ] P2 controlled: matched budgets and 3 seeds per candidate
- [ ] P3: HADES-mini vs random search
- [ ] P4: EGN
- [ ] P5: data/action/participant/LM audit

## Decision

- P0: pass
- P1: pass with caveats; add random/shuffled/bootstrap to the official unified
  evaluator before architecture search.
- P2 preliminary: **fail**; short-training ranking is not reliable enough,
  especially for centered quality.
- Therefore: **do not start P3 and do not train EGN**.
- Next: P5 diagnostics, especially action conditioning and new participants.

## Artifacts

```text
reports/hades/P0_AUDIT_REPORT.md
reports/hades/checkpoint_inventory.csv
reports/hades/P1_METRIC_AUDIT_REPORT.md
reports/hades/P1_STAGE26_TEST_METRICS.json
reports/hades/P2_PROXY_PRELIMINARY.md
reports/hades/P2_PROXY_PRELIMINARY.json
reports/hades/stage26_fixed_s42_eval/
```

## Environment note

Ollama `qwen3.5:9b-16k` was using ~6.6 GiB GPU memory during the first audit
attempt and caused OOM. It was stopped before rerunning. Always unload Ollama
before JEPA evaluation/training.

## Evaluation v2 and evolution pilot

- `scripts/evaluate_evolution.py`: official-style evaluator with mean,
  persistence, temporal, random, shuffled, per-source, per-modality, cluster
  bootstrap by video/participant, and target rank.
- `reports/hades/EVALUATION_SYSTEM_V2.md`: evaluation upgrade and frozen-latent
  predictor-head evolution pilot.
- `reports/hades/predictor_head_search/search_results.json`: full pilot results.
- Cluster bootstrap shows model-vs-temporal is not significant with only six
  video/participant clusters; model-vs-mean/random/persistence is strong.
- Frozen-latent head search is fast but the landscape is flat; full-model
  validation of the winner is in progress.
- Full-model validation of the cached-head search winner (`L4 loop2 ff256`) is
  negative: stage26 U 0.04282/C 0.06282; stage32 U 0.04750/C 0.06728.
- Head-only frozen-latent search does not transfer; do not start HADES P3/EGN
  from it.
- Evaluation v2 artifacts: `reports/hades/evolution_eval_fixed/`,
  `reports/hades/evolution_eval_loop2/`,
  `reports/hades/evolution_eval_ff256/`,
  `reports/hades/evolution_eval_ff256_stage32/`.

## Self-evolution 2-iteration pilot

- Script: `scripts/hades_evolve_jepa.py`
- History: `reports/hades/evolution_2iter/history.json`
- Report: `reports/hades/HADES_EVOLUTION_2ITER.md`
- Iteration 1 rejected: l3/loop2/ff512, validation score 0.095194 vs 0.083889.
- Iteration 2 rejected: l4/loop2/ff256, validation score 0.105451 vs 0.083889.
- Final current remains `checkpoints/art_p1_loop2_421_s42`.
- No promotion; flat predictor landscape under full-model validation.

## Continual learning v2 gate

- `scripts/promote_checkpoint_v2.py` added: evaluation v2, per-source and
  overall regression gate, optional new-data gate, history/backup/rollback.
- Dry-run on existing `checkpoints/online/candidates/dryrun` was rejected for
  overall and per-source regressions.
- Decision: `reports/hades/continuous_gate_dryrun/promotion_decision.json`
- History: `checkpoints/online/promotion_history.jsonl`

## Action conditioning screen

- Enriched manifests: `data/manifest/action/stage26_action_*.jsonl`
- Coverage: train 92.9%, validation 100%, test 96.0%
- Change: context-only verb/noun embeddings as one memory token.
- Best validation improved to 0.031614, but held-out test regressed:
  - stage26 U 0.042683 / C 0.096671 vs fixed 0.036891 / 0.050320
  - stage32 U 0.046827 / C 0.099313 vs fixed 0.041820 / 0.054890
- Decision: rejected; validation overfit / participant shift.
- Report: `reports/hades/ACTION_CONDITIONING_REPORT.md`
- Checkpoint: `checkpoints/action_ctx_421_s42/` (do not promote)
- Full tests after action code: 243 passed.

## Action conditioning final screen

- Memory token with correct action inputs:
  - stage26 3-seed mean U 0.034389 / C 0.053335
  - stage32 3-seed mean U 0.039582 / C 0.058081
  - fixed: 0.036381/0.054321 and 0.041820/0.054890
  - loop2: 0.035343/0.052604 and 0.040087/0.056956
- Best uncentered mean, but centered tradeoff and higher seed variance.
- Action+loop2 one seed is tied with action token.
- Not promoted; research default remains stage26 fixed.
- Evaluator action-input bug fixed.
- Full tests: 244 passed.
- Report: `reports/hades/ACTION_CONDITIONING_REPORT.md`

## Modality/action ablation

- Fixed full U/C 0.036891/0.050320.
- Drop video: 0.150462/0.186992 (large collapse).
- Drop audio: 0.036984/0.050742 (almost no change).
- Drop text: 0.036996/0.049472 (almost no change).
- Action token with actions: 0.032525/0.049644; drop actions: 0.042683/0.096671.
- Conclusion: model is functionally video-centric; audio/text are not used; action is used.
- Action dropout 0.3 negative: stage26 0.033770/0.057688.
- Report: `reports/hades/MODALITY_ABLATION_REPORT.md`

## Modality utilization wave

- modality dropout 0.5: U 0.043960 / C 0.061290; reject.
- equal fusion 1/1/1: U 0.108689 / C 0.168838; reject.
- Drop audio/text still nearly no change in both.
- Conclusion: forcing fusion/dropout does not create audio/text signal; target/audio informativeness is the bottleneck.
- Report: `reports/hades/WAVE_MODALITY_REPORT.md`

## Action dropout 0.1

- stage26 U 0.031267 / C 0.054054
- stage32 U 0.035794 / C 0.057991
- U-focused improvement, centered tradeoff; one seed only.
- Short-lookback manifests prepared.
- Report: `reports/hades/ACTION_CONDITIONING_REPORT.md`

## Short-lookback action

- 1.5s lookback, seed42: stage26 U 0.032341 / C 0.044513;
  stage32 U 0.036482 / C 0.048456.
- Better than full-context action token on this seed.
- Seeds 43/44 running.
- Report: `reports/hades/ACTION_CONDITIONING_REPORT.md`.

## Short-lookback action 3 seeds (new best candidate)

- stage26 mean U 0.034155 / C 0.049569
- stage32 mean U 0.039567 / C 0.054439
- Better than fixed/loop2/action-token means on both splits.
- P05/P24/P31 and P17 pass temporal gates.
- Strongest 3-seed candidate; not promoted until independent audit.
- Report: `reports/hades/ACTION_CONDITIONING_REPORT.md`

## Short-lookback + dropout 0.1

- stage26 U 0.033350 / C 0.056884
- stage32 U 0.037826 / C 0.061018
- Worse than short-lookback alone; rejected.
- Participant-balanced short-lookback is running.

## Action line closing

- short-lookback 3-seed is the best candidate.
- short-lookback + dropout 0.1: negative.
- short-lookback + participant-balanced sampling: validation behind; rejected.
- Action line complete pending new participant audit.

## Audio/Text target audit

- Target ranks: video 8.48, text 3.25, audio 2.11, unified 7.47.
- Drop audio/text barely changes prediction.
- Equal fusion and modality dropout failed.
- Report: `reports/hades/AUDIO_TEXT_TARGET_AUDIT.md`
- Next: audio encoder/target order audit and text informativeness, not more fusion sweeps.

## Audio order audit

- audio target rank 2.11.
- reversed future audio target cosine 0.989.
- shuffled context audio error delta -0.000013.
- Conclusion: audio encoder/target is order-insensitive; model ignores audio.
- Artifact: `reports/hades/AUDIO_ORDER_AUDIT.json`, `scripts/audit_audio_order.py`.

## Audio mel-diff

- audio target rank 2.11 -> 3.31; reversed cosine 0.989 -> 0.978.
- But stage26 U 0.035971/C 0.056180 and stage32 0.041186/0.060616, worse than
  short-lookback.
- Shuffled context audio delta ~0; model still ignores audio.
- Rejected.

## Text order audit

- text target rank 3.68.
- reversed-text target cosine 0.709.
- shuffled context text delta 0.000027.
- Text target is order-sensitive, but context text is ignored by prediction.
- Artifact: `reports/hades/TEXT_ORDER_AUDIT.json`, `scripts/audit_text_order.py`.

## New participant audit (P18/P32)

- Downloaded and md5-verified P18_01, P18_10, P32_02, P32_08.
- 28 strict windows; 3 sources (P32_08 had none).
- fixed: U 0.046810 / C 0.059029; clearly beats temporal.
- short action 3 seeds: U 0.047169 / C 0.054012.
- Action improves centered, slightly worse U; not promoted.
- Report: `reports/hades/NEW_PARTICIPANT_AUDIT.md`.

## Expanded new participant audit

- 6 videos, 74 strict windows; fixed U 0.046652/C 0.058392.
- short action 3 seeds U 0.050991/C 0.057911.
- Fixed better U; action only slightly better C; no promotion.

## P18 training update

- 421 + P18 = 488 train; P32 held-out.
- old stage26 test U 0.040835 / C 0.051852 vs fixed 0.036891 / 0.050320.
- P32 7 windows U 0.047681 / C 0.108877.
- Rejected; P18/P32 remain audit-only.

## Modality-balanced loss

- video weight 5 -> 1:
  full U 0.036895/C 0.053229; drop audio/text still nearly no change.
- Rejected; audio/text remain unused.

## Expanded new participant audit v2

- 13 videos, 118 strict windows, 3-seed.
- fixed U 0.062404 / C 0.072400.
- short action U 0.058592 / C 0.066316.
- Action improves both means across new participants; P18_05 regresses.
- Short action is now the strongest candidate, but still depends on context
  action labels being available at inference.

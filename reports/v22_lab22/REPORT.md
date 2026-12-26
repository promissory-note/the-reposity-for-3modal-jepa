# HADES-JEPA V22.1–V23 Laboratory Report: Phase A Diagnostics and Phase B Same-Budget Screening

## 1. Scope and Provenance

- Source branch/commit: `research/hades-v22-lab` at `87f1cd15e9963f2a3d1663d13aa23d13e17c92f2`
- Baseline code ancestor: `97b1513a4e9e5f1bc3ce69019233b431f1152c65`
- Execution scope: Phase A (diagnostics/preflight) and Phase B (14-arm × 800-update same-budget screen), per `OPENCODE_LAB22.md` and `docs/LAB22.md`.
- Not executed: Phase C confirm/full 80,279-step retraining, Phase D V23 language bridge.
- Constraints respected: old models, weights, caches and data were not modified or deleted; all training arms were run sequentially; no model weights, raw data, captions or credentials are committed; no `REMOTE_RUN.json` was created; no guard/validation fold was evaluated in this screen; the original V21 scoring and veto thresholds were not modified.

Environment:

- GPU: NVIDIA GeForce RTX 5070 Laptop, 8 GB (7.2 GiB process cap), BF16 supported.
- PyTorch `2.11.0+cu128`, CUDA 12.8, transformers `4.57.6`, bitsandbytes `0.49.2`.
- Disk free at start: 39 GiB.
- Tests: `26 passed` (`tests/test_v22.py` + `tests/test_lab22.py`).
- Parameter counts match `docs/LAB22.md` exactly; meta counts are in `counts.json`.
- Original cap327 audit reference: `search score=0.5474786818`, expected `0.54747868`, delta `-2e-9`; no cache/weight mismatch.
- No OOM, non-finite gradient, weight mismatch or forbidden-file condition occurred.

## 2. Original cap327 Audit: Seven-Stage Effective Rank

Audit summary (`audit-metrics.zip`): search score `0.5474786818`, health `0.0179366`, `history_text_n=410`, ranks `video 12.109 / audio 7.336 / text 7.869`.

Effective rank by stage (window-pooled on the search fold):

| Stage | Video | Audio | Text |
|---|---:|---:|---:|
| 1. Raw frontend features | 161.550 | 21.016 | 30.915 |
| 2. Adapter output | 20.688 | 8.771 | 29.930 |
| 3. History context | 12.109 | 7.336 | 7.869 |
| 6. Private prediction | 14.029 | 6.654 | 10.320 |
| 7. Output prediction | 290.071 | 77.524 | 8.791 |

Shared/auxiliary spectra: history `15.310`, future latent `15.765`, EMA target `24.866`, residual `43.226`.

Interpretation: video raw features retain much higher rank (161.6), while adapter/context compress it to ~12-20. Audio context has the lowest rank (7.34), and text context/prediction remain low (7.87/8.79). The output predictions have high video rank but text prediction rank stays below 9.

## 3. History vs Future Latent Linear Probe

Probe command: `probe --fit 512 --limit 64` (world = original cap327; search fold; random fixed candidate retrieval):

- History top-1 retrieval: `0.03125`
- Predicted-latent top-1 retrieval: `0.046875`

The predicted future latent is slightly better than the history latent on this small probe (`+0.015625`). This is a diagnostic signal only, not a performance claim.

## 4. Phase A: 12-Step GPU Smoke Preflight

All 14 arms ran 12 steps each sequentially; all gradients were finite, all head/predictor gradients were non-zero, unlocked modules received gradients, and frozen parameters stayed gradient-free. Peak VRAM stayed within the 7.2 GiB limit; the largest peak was `v22.6` at 5.377 GiB.

Representative final-step pre-clip gradient norms (all arms finite; max pre-clip norm across arms `1.62–2.486`):

| Arm | Relevant pre-clip gradient norms | `spread_connected` |
|---|---|---:|
| v22.1 | `out=0.5555, predictor=1.4884` | False |
| v22.2 | `out=0.5778, predictor=1.3499` | False |
| v22.2-refine | `out=0.5719, predictor=1.5464` | False |
| v22.2-liquid | `out=0.5772, predictor=1.3153` | False |
| v22.5 | `out=0.5748, predictor=1.3267, adapters=0.9789, fusion=1.6899, edge=0.3030, position=0.2683, status=0.0574, subsets=0.0251` | True |
| v22.6 | `out=0.5733, predictor=1.3215, adapters=0.9666, streams=0.4105, fusion=1.6843, edge=0.3016, position=0.2645, status=0.0572, subsets=0.0248` | True |

## 5. Phase B: 800-Update Same-Budget Screen

Important: in the screen, `v22.1` is re-initialized from the H4 anchor and trained for 800 updates (control score `0.532051`), not the full 80k-update original cap327 (`0.547479` in audit). Absolute scores are lower than the 80k baseline; all comparisons are within-screen relative comparisons. Only `search` was evaluated; guard/validation were untouched.

### 5.1 Parameters, VRAM and Timing

| Arm | Trainable params | Peak GiB | Train seconds | Search score | Δ vs v22.1 | Screen blockers |
|---|---:|---:|---:|---:|---:|---|
| v22.1 | 330,557,218 | 4.146 | 234.0 | 0.532051 | 0.000000 | — |
| v22.2 | 328,593,250 | 4.092 | 259.0 | 0.531474 | -0.000577 | score |
| v22.2-parallel | 328,593,250 | 4.092 | 118.0 | 0.531486 | -0.000565 | score |
| v22.2-refine | 328,593,250 | 4.072 | 131.5 | 0.530946 | -0.001104 | text_regression, score |
| v22.2-liquid | 328,595,299 | 4.092 | 124.4 | 0.531585 | -0.000466 | score |
| v22.3 | 328,593,250 | 4.094 | 124.0 | 0.531455 | -0.000596 | score |
| v22.3-audio | 328,593,250 | 4.092 | 191.3 | 0.531770 | -0.000280 | score |
| v22.3-text | 328,593,250 | 4.092 | 172.8 | 0.531687 | -0.000364 | score |
| v22.3-rank | 328,593,250 | 4.094 | 127.7 | 0.531365 | -0.000686 | score |
| v22.4 | 328,593,250 | 4.092 | 124.2 | 0.531364 | -0.000687 | score |
| v22.4-text | 328,593,250 | 4.092 | 122.9 | 0.531373 | -0.000678 | score |
| v22.4-half | 328,593,250 | 4.092 | 122.9 | 0.531841 | -0.000210 | score |
| v22.5 | 391,355,767 | 4.430 | 152.0 | 0.531123 | -0.000928 | score |
| v22.6 | 554,853,631 | 5.377 | 179.2 | 0.530891 | -0.001160 | score |

### 5.2 Search Submetrics and Modality Contributions

| Arm | pair | delta | text | video pair/copy | audio pair/copy | no_text_skill | drops video/audio/text |
|---|---:|---:|---:|---:|---:|---:|---|
| v22.1 | 0.7643 | 0.5105 | 0.5206 | 0.9399/0.9399 | 0.5888/0.6012 | 0.4987 | -0.00339 / -0.00023 / -0.00118 |
| v22.2 | 0.7636 | 0.5094 | 0.5153 | 0.9399/0.9399 | 0.5874/0.6012 | 0.4987 | 0.00010 / 0.00043 / -0.00004 |
| v22.2-parallel | 0.7636 | 0.5098 | 0.5145 | 0.9399/0.9399 | 0.5874/0.6012 | 0.4988 | -0.00029 / 0.00040 / -0.00014 |
| v22.2-refine | 0.7640 | 0.5087 | 0.5084 | 0.9391/0.9399 | 0.5888/0.6012 | 0.4988 | 0.00191 / 0.00009 / -0.00046 |
| v22.2-liquid | 0.7636 | 0.5098 | 0.5161 | 0.9399/0.9399 | 0.5874/0.6012 | 0.4988 | -0.00054 / 0.00044 / -0.00023 |
| v22.3 | 0.7647 | 0.5083 | 0.5153 | 0.9399/0.9399 | 0.5896/0.6012 | 0.4987 | -0.00018 / 0.00030 / -0.00008 |
| v22.3-audio | 0.7643 | 0.5102 | 0.5153 | 0.9399/0.9399 | 0.5888/0.6012 | 0.4988 | 0.0 / 0.00040 / -0.00011 |
| v22.3-text | 0.7636 | 0.5087 | 0.5199 | 0.9399/0.9399 | 0.5874/0.6012 | 0.4987 | 0.00049 / 0.00044 / 0.00024 |
| v22.3-rank | 0.7636 | 0.5094 | 0.5138 | 0.9399/0.9399 | 0.5874/0.6012 | 0.4988 | 0.00009 / 0.00041 / -0.00005 |
| v22.4 | 0.7640 | 0.5091 | 0.5138 | 0.9399/0.9399 | 0.5881/0.6012 | 0.4985 | 0.00093 / 0.00043 / 0.00084 |
| v22.4-text | 0.7636 | 0.5098 | 0.5130 | 0.9399/0.9399 | 0.5874/0.6012 | 0.4988 | -0.00026 / 0.00041 / -0.00017 |
| v22.4-half | 0.7647 | 0.5094 | 0.5176 | 0.9399/0.9399 | 0.5896/0.6012 | 0.4984 | 0.00153 / 0.00037 / 0.00071 |
| v22.5 | 0.7640 | 0.5088 | 0.5115 | 0.9391/0.9399 | 0.5888/0.6012 | 0.4987 | -0.00001 / 0.00031 / 0.00013 |
| v22.6 | 0.7640 | 0.5076 | 0.5115 | 0.9391/0.9399 | 0.5888/0.6012 | 0.4987 | 0.00044 / 0.00027 / -0.00005 |

Contributions:

- Audio drop is positive in all structured arms (`+0.00027` to `+0.00044`), but audio pair remains below audio copy_pair (`0.6012`) everywhere.
- Text drop is slightly negative in most arms; it becomes positive in `v22.3-text` (`+0.00024`), `v22.4` (`+0.00084`), `v22.4-half` (`+0.00071`) and `v22.5` (`+0.00013`).
- Video drop is variable; `v22.4`/`v22.4-half` show positive video contributions (`+0.00093/+0.00153`). Only `v22.4` and `v22.4-half` have positive drops for all three modalities.
- `gain.predictor` remains around `0.07–0.15` across arms; `worst` is 0.5 for all arms; persistence is ~0.499–0.500; health is ~0.0178–0.0181.

### 5.3 Interpretation of Mechanisms

**Whitening (v22.4 series vs v22.2 = 0.531474):**

- v22.4 all-modal alpha=0.25: `0.531364` (`-0.000110`)
- v22.4-text alpha=0.25: `0.531373` (`-0.000101`)
- v22.4-half all-modal alpha=0.5: `0.531841` (`+0.000367`)

No consistent whitening benefit. `v22.4-half` is the highest-scoring new arm but only +0.000367 over v22.2, still below v22.1 control (`0.532051`) and still blocked by `score`. It is not established as effective.

**New losses (v22.3 series vs v22.2):**

- v22.3-rank: `0.531365` (`-0.000109`), no gain.
- v22.3-audio: `0.531770` (`+0.000296`), audio pair `0.5874 -> 0.5888`.
- v22.3-text: `0.531687` (`+0.000213`), text `0.5153 -> 0.5199`, text drop `-0.00004 -> +0.00024`.
- v22.3 combined: `0.531455` (`-0.000019`), no additive gain.

The individual audio/text terms show small positive signals; rank/decorrelation and the combined loss do not show a robust gain, and all remain below control.

**Liquid memory, refinement and parallel decoding:**

- v22.2-liquid: `0.531585` (`+0.000111` vs v22.2); tiny positive signal, not enough to reach control.
- v22.2-refine: `0.530946` (`-0.000528`); text `0.5084`, adds `text_regression`; harmful in this screen.
- v22.2-parallel (no future-slot causal mask): `0.531486` (`+0.000012`), neutral within this budget.
- Causal masked v22.2 vs parallel differs by only `0.000012`, so no measurable benefit/harm from removing the future-slot mask at 800 steps.

**Unlocking upstream:**

- v22.5 (391.4M trainable): `0.531123` (`-0.000928` vs v22.1), worse.
- v22.6 (554.9M trainable): `0.530891` (`-0.001160` vs v22.1), worst open-upstream arm at this budget.
- More trainable parameters did not help under the 800-update budget.

## 6. HADES Selection Outcome

`screen/summary.json` has `"selected": null`.

HADES used the original loose veto relative to the first arm (`v22.1`) and required a score improvement over `v22.1 + 0.005`. Every challenger scored below v22.1 and was rejected by the `score` gate; `v22.2-refine` additionally triggered `text_regression`. Therefore no candidate is selected or promoted. This is a valid negative short-budget screen result, not a failure of the pipeline.

## 7. Artifacts

All files in this directory are small metrics/reports only; no model weights, feature caches, raw videos/audio/captions, credentials or `REMOTE_RUN.json` are included.

- `audit-metrics.zip`: original cap327 audit report, summary, seven-stage spectra and search metrics.
- `probe-metrics.zip`: history/future linear probe report and summary.
- `smoke-metrics.zip`: 14-arm 12-step preflight report, summary, per-arm `result.json` and `steps.jsonl`.
- `screen-metrics.zip`: 14-arm 800-step screen report, summary, lock, per-arm `result.json` and `steps.jsonl`.
- `counts.json`: meta parameter counts for all registered configurations.
- `revision.txt`: source commit.

Local original outputs remain at `/home/promissory/JEPA-lab-msyK43Gr` (not committed; includes all raw run directories and logs). Guard and validation results were intentionally not evaluated or included in this phase-B package.

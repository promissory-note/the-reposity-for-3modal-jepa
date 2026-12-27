# HADES-JEPA V22.7 Study Report

## 1. Provenance and Scope

- Repository: `promissory-note/the-reposity-for-3modal-jepa`
- Branch: `research/hades-v22.7`
- Commit: `beb3a722252795021e4fb09f559bbc82e4810497`
- Baseline ancestor: `6a0bb51afb381698e3acf62e9476d76ccdfb3e5e`
- Mode: single local `study` run (`test`, `count`, `audit`, `smoke`, `baseline`, `screen`).
- Not run: `confirm` full 80,279-step retraining, V23 bridge, extra seeds, deployment, or Git writes during the run.
- Constraints respected: original V21.2-H4 cache, anchor, V22 cap327 world and old results were not modified; scoring and veto thresholds were not changed; all GPU work was one sequential process; no `REMOTE_RUN.json`; no raw data, captions, credentials, caches or model weights are included in this directory.

Runtime:

- Local execution window: 2026-12-27 09:42:58–14:57:56 (Asia/Shanghai), about **5 h 15 min**.
- GPU: NVIDIA RTX 5070 Laptop 8 GB, 7.2 GiB process budget.
- Python stack: PyTorch `2.11.0+cu128`, CUDA 12.8, transformers `4.57.6`, bitsandbytes `0.49.2`.
- Formal updates: **88,000** (3 baselines × 8,000 + 8 screen arms × 8,000, including the concurrent control).
- Preflight updates: **312** (13 configurations × 24 steps).
- Tests: `46 passed`.
- Audit: original cap327 search score `0.5474786818` (reference `0.54747868`), historical delta within tolerance.
- No OOM, non-finite loss/gradient, gradient-missing, hash mismatch or forbidden-file event occurred. Smoke peak VRAM was `5.504 GiB` (`v22.6_cross`); screen peak was `5.432 GiB` (`v22.1_opt`); observed GPU temperature was roughly 42–53 °C.

## 2. Audit: Original cap327 Effective Rank

Search score `0.5474786818`, health `0.0179366`, history text windows `410`; ranks video/audio/text `12.109 / 7.336 / 7.869`.

| Stage | Video | Audio | Text |
|---|---:|---:|---:|
| raw | 161.550 | 21.016 | 30.915 |
| adapter | 20.688 | 8.771 | 29.930 |
| context | 12.109 | 7.336 | 7.869 |
| private | 14.029 | 6.654 | 10.320 |
| pred | 290.071 | 77.524 | 8.791 |
| shared history | 15.310 | — | — |
| shared future | 15.765 | — | — |
| EMA | 24.866 | — | — |
| residual | 43.226 | — | — |

## 3. Phase A: 13-Configuration Smoke Preflight

All 13 configurations completed 24 steps sequentially with finite gradients and correct active/clip tracking. Trainable counts (excluding frozen frontends):

- `v22.1_control`: 330,557,218; peak 4.146 GiB
- `v22.2_control`: 328,593,250; peak 4.092 GiB
- `v22.6_control`: 554,853,631; peak 5.377 GiB
- `v22.6_direction`: 554,853,631; peak 5.377 GiB
- `v22.6_nce`: 554,853,631; peak 5.377 GiB
- `v22.6_cross`: 554,853,631; peak 5.504 GiB
- `v22.6_qq`: 554,853,631; peak 5.377 GiB
- `v22.6_opt`: 554,853,631; peak 5.396 GiB
- `v22.6_curriculum`: 554,853,631; peak 5.377 GiB
- `v22.6_paths`: 555,255,107; peak 5.381 GiB
- `v22.6_swiglu`: 554,465,631; peak 5.416 GiB
- `v22.6_clip`: 554,853,631; peak 5.377 GiB
- `v22.6_fixed-ema`: 554,853,631; peak 5.377 GiB

`swiglu`, `clip` and `fixed-ema` were preflight-only extra controls and were not run for 8,000 steps.

## 4. Phase B: 8,000-Step Baselines

Same data order, seed 43, peak LR 6e-5, 5% warmup and cosine decay. Only `search` was evaluated.

| Model | Score @800 / 4000 / 8000 | Delta @8000 | Text @8000 | Video pair−copy | Audio pair−copy | Future rank @8000 |
|---|---|---|---:|---:|---:|---:|
| v22.1_control | 0.528289 / 0.532352 / **0.535491** | 0.5185 | 0.5283 | +0.0029 | -0.0116 | 14.42 |
| v22.2_control | 0.530622 / 0.533076 / 0.534549 | 0.5149 | 0.5306 | +0.0014 | -0.0130 | 14.94 |
| v22.6_control | 0.530474 / 0.531979 / 0.534595 | 0.5141 | 0.5344 | 0.0000 | -0.0130 | 15.26 |

Final modal drops (video/audio/text):

- v22.1_control: `+0.004258 / -0.000364 / -0.000323`
- v22.2_control: `+0.003163 / -0.000399 / -0.000410`
- v22.6_control: `+0.002559 / -0.000319 / -0.000353`

Global gradient clipping counts: v22.1 `1108/8000 (13.85%)`, v22.2 `1137/8000 (14.21%)`, v22.6 `5124/8000 (64.05%)`.

Increment ranks (video/audio): v22.1 `16.237 / 6.129`, v22.2 `17.114 / 7.495`, v22.6 `17.111 / 8.042`.

Baseline selection: `selected = null`. Both v22.2 and v22.6 were rejected by the loose `score` veto relative to v22.1. Longer training allowed v22.1 to overtake the other two baselines; fully unlocked v22.6 clipped far more often and did not win.

## 5. Phase B: Screen (Base v22.1, 8,000 Steps)

The screen includes a concurrent v22.1 control and seven isolated changes. The rerun control matched the baseline v22.1 control exactly (score, three curve points, stream and sample hashes; difference 0.0).

| Arm | Score | Δ vs control | Delta | Text | Video pair−copy | Audio pair−copy | Drops (v/a/t) | Blockers |
|---|---:|---:|---:|---:|---:|---:|---|---|
| v22.1_control | 0.535491 | 0 | 0.5185 | 0.5283 | +0.0029 | -0.0116 | +0.004258/-0.000364/-0.000323 | — |
| v22.1_direction | 0.535753 | +0.000262 | 0.5217 | 0.5306 | +0.0022 | -0.0152 | +0.006718/-0.000378/-0.000421 | score |
| v22.1_nce | 0.534436 | -0.001055 | 0.5130 | 0.5214 | +0.0022 | +0.0043 | -0.001203/-0.000655/-0.000246 | audio_regression, score |
| v22.1_cross | 0.534828 | -0.000663 | 0.5145 | 0.5321 | +0.0029 | -0.0109 | +0.000233/-0.000388/-0.000043 | score |
| v22.1_qq | 0.535666 | +0.000175 | 0.5184 | 0.5298 | +0.0029 | -0.0109 | +0.003827/-0.000365/-0.000433 | score |
| v22.1_opt | **0.536279** | **+0.000788** | 0.5210 | 0.5306 | +0.0029 | -0.0109 | +0.004717/-0.000386/-0.000060 | score |
| v22.1_curriculum | 0.533604 | -0.001886 | 0.5170 | 0.5191 | +0.0029 | -0.0152 | +0.005658/-0.000175/-0.000572 | score |
| v22.1_paths | 0.535476 | -0.000015 | 0.5180 | 0.5298 | +0.0029 | -0.0123 | +0.003784/-0.000353/-0.000373 | score |

Learning curves (search score @800 / 4000 / 8000):

- direction: `0.526552 / 0.532257 / 0.535753`
- nce: `0.526844 / 0.532673 / 0.534436`
- cross: `0.528901 / 0.532513 / 0.534828`
- qq: `0.527924 / 0.532198 / 0.535666`
- opt: `0.528289 / 0.532149 / 0.536279`
- curriculum: `0.527810 / 0.531189 / 0.533604`
- paths: `0.528017 / 0.532419 / 0.535476`

Future effective rank @800 / 4000 / 8000: direction `13.31/13.34/14.47`, nce `13.38/13.41/14.53`, cross `12.74/12.92/14.02`, qq `13.31/13.38/14.51`, opt `13.26/13.20/14.57`, curriculum `14.98/14.50/14.62`, paths `13.37/13.36/14.46`.

Resources and clipping:

- All non-`opt`/non-`paths` arms: 330,557,218 trainable, peak 4.146–4.658 GiB; `paths` 330,958,694 trainable, peak 4.152 GiB; `opt` 556,817,599 trainable, peak 5.432 GiB.
- Global clip ratios: control `13.85%`, direction `16.76%`, nce `54.79%`, cross `21.35%`, qq `13.99%`, curriculum `13.60%`, paths `14.61%`.
- `opt` group clip ratios: forecast `920/8000 (11.50%)`, fusion `578/6400 (9.03%)`, adapters `1274/4800 (26.54%)`, streams `42/3200 (1.31%)`.
- Active auxiliary steps: direction `8000`; nce `7999`; qq `7997`; cross `2618` cross + `1047` matched; paths `8000`; curriculum CPU prescan `11.26 s`.
- Increment ranks (video/audio): direction `15.99/5.59`, nce `17.41/12.97`, cross `17.13/7.40`, qq `16.40/6.21`, opt `16.22/6.64`, curriculum `13.82/4.54`, paths `16.31/6.10`.

`paths` route usage on search was genuinely multi-branch: route 0 `126`, route 1 `72`, route 2 `220`, route 3 `42` across 460 windows. Evaluation still reports the fixed top-route model; no gain was observed overall.

## 6. Text Mismatch and Participant-Average Results

Wrong-history minus matched-history audio-visual error (positive would indicate matched history is better). Three permutation means, participant-equal macro, and micro:

| Model | Three permutation means | Macro | Micro |
|---|---|---:|---:|
| v22.1_control | -2.478e-5 / -1.249e-5 / -2.475e-5 | -7.55e-6 | -2.067e-5 |
| v22.2_control | -1.930e-5 / -2.649e-5 / -2.137e-5 | -3.318e-5 | -2.239e-5 |
| v22.6_control | -8.828e-6 / -1.518e-5 / -1.708e-5 | -1.325e-5 | -1.370e-5 |
| v22.1_direction | -3.675e-5 / -4.710e-6 / -2.833e-5 | -1.382e-5 | -2.326e-5 |
| v22.1_nce | -2.126e-5 / -2.817e-6 / -1.797e-5 | -9.282e-6 | -1.402e-5 |
| v22.1_cross | -9.228e-6 / -2.010e-5 / -2.331e-5 | +9.618e-7 | -1.755e-5 |
| v22.1_qq | -2.603e-5 / -1.278e-5 / -2.175e-5 | -1.910e-6 | -2.018e-5 |
| v22.1_opt | -1.838e-5 / -1.116e-5 / -4.186e-6 | +8.833e-6 | -1.124e-5 |
| v22.1_curriculum | -4.006e-5 / -3.297e-5 / -4.857e-5 | -3.007e-5 | -4.054e-5 |
| v22.1_paths | -2.400e-5 / -9.976e-6 / -2.407e-5 | -5.275e-6 | -1.935e-5 |

Almost all permutation means and participant macros are negative; only cross/opt have tiny positive macros (~1e-6 to 9e-6). `blank_minus_matched` is also negative in all arms. Near-identical text samples: `14 / 410`. Full per-participant (`by_source`) values are in `screen-metrics.zip`/`summary.json`.

Modal drops at 8,000 steps:

- Video drops positive in every screen arm except nce (`-0.001203`); range up to `+0.006718` (direction).
- Audio drops negative in every screen arm (`-0.000175` to `-0.000655`).
- Text drops negative in every screen arm (`-0.000043` to `-0.000572`).
- No screen arm has all three drops positive.

Relative to copy history (pair minus copy pair):

- Video is consistently better than copy (about `+0.002` to `+0.003`, except `v22.6_control` at 0.0).
- Audio is below copy in almost all arms (about `-0.010` to `-0.015`), except `v22.1_nce` (`+0.0043`), which is still rejected for audio regression because its audio MSE exceeded the allowed 1.02x tolerance and its audio delta dropped.
- Increment sweep (0 = copy, 1 = model): control video pair rises from `0.9399` at 0 to `0.9428` at 1.0; control audio pair falls from `0.6012` at 0 to `0.5896` at 1.0. `nce` improves audio pair at larger scales (up to ~`0.6135`) but with worse audio MSE.

## 7. HADES Selection

- Baseline: `selected = null`; v22.2 and v22.6 failed the loose `score` veto versus v22.1.
- Screen: `selected = null`; the screen base remained v22.1. All seven challengers failed the loose `score` gate (need > control + 0.005). `v22.1_nce` additionally failed `audio_regression`. Best challenger `v22.1_opt` was only `+0.000788` above control.
- Strict diagnostic blockers remain widespread: `audio_drop`, `text_drop`, `audio_persistence`; some arms add `video_persistence` or `video_drop`.
- No confirmation run is allowed or performed. All results are single-seed (`43`), search-only exploratory results; guard and validation were not read.

## 8. Artifacts

All files in this directory are compact metrics/reports; model weights, raw media/captions, caches and credentials are excluded.

- `audit-metrics.zip`: original cap327 audit report, summary and spectra.
- `smoke-metrics.zip`: 13-arm × 24-step preflight report, summary, per-arm results and steps.
- `baseline-metrics.zip`: 3-baseline × 8,000-step report, summary, curves, steps and result metadata.
- `screen-metrics.zip`: 8-arm × 8,000-step screen report, summary, curves, steps and result metadata.
- `counts.json`: meta parameter counts for all 13 smoke configurations.
- `revision.txt`: source commit.

Full local run directory (including baseline weights and all raw logs) is retained separately and is not committed.

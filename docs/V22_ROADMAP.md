# V22 Research Roadmap: From cap327 to Workshop / Findings Readiness

## 1. Original Goal and Revised Direction

Original goal:

- Build a native tri-modal (video + audio + text) JEPA world model that runs locally on the workstation.
- Reach a capability level comparable to a small Qwen-style tri-modal model.

Current agreed revision:

- Absolute end-to-end native training from raw signals is deferred; the 8 GB GPU and single-dataset scale make it impractical to reach a strong model that way.
- Keep the frozen foundation frontends and the V21/V22 latent-prediction setup.
- Continue using the existing V21 `score` / `veto` protocol as the primary predictor metric for now.
- Build on `cap327` to improve model intelligence and tri-modal capability.
- Near-term publication target: a top-conference workshop paper; if the language/task evidence becomes strong enough, extend to ACL/EMNLP Findings.

Non-goals for the next phase:

- Claiming general-purpose Qwen-level chat or open-world generation.
- Replacing the V21 evaluation protocol before the predictor line is stable.
- Training billion-parameter JEPA backbones from scratch on the local GPU.

## 2. Where the Project Currently Stands

### 2.1 Infrastructure and protocol

- Local pipeline runs end to end on the RTX 5070 Laptop 8 GB: dense feature cache, causal windows, participant-disjoint folds, training, scoring and tests.
- Frozen frontends: vision encoder, BEATs-based audio encoder plus physical features, and Qwen3-0.6B text semantic encoder (pinned in `v21/assets.py`).
- V21 scoring protocol: held-out `search`, `guard`, `validation`; copy/persistence baseline; modality-drop, component-ablation, rank, regression and score gates.
- Tests for V22 predictors pass (`3 passed` as of cap327).

### 2.2 Model lineage

- **V13**: still the strongest verified old task-level baseline in the project; it is not directly comparable to the V21/V22 latent score.
- **V14 / V15**: earlier large online/EMA JEPA attempts; useful diagnostics, but no recent comprehensive model-level win; V15 showed rank collapse and weak independent speech/future confirmation.
- **V21.2-H4**: current JEPA anchor and candidate; candidate has higher raw score in places but is rejected by veto.
- **V22 small Transformer / CTM**: predictor-only experiments; capacity and update-count limits dominate.
- **V22 Transformer cap327**: capacity-matched Transformer predictor, 325.5 M predictor parameters, 80,279 updates, frozen core/EMA. It is the best V21/V22 raw score so far.

### 2.3 cap327 measured result

| Model | Search | Guard | Validation |
|---|---:|---:|---:|
| V21.2-H4 anchor | 0.53824 | 0.55621 | 0.55903 |
| V21.2-H4 candidate | 0.54383 | 0.56425 | 0.56927 |
| V22 Transformer cap327 | **0.54748** | **0.56711** | **0.56952** |

Training details:

- Predictor: 325,538,818 parameters.
- Trainable predictor + output heads: 330,557,218 parameters.
- Total model: 561,867,456 parameters.
- Architecture: 2 shared encoder layers, 4 shared decoder layers, 3 modality-specific depth-6 private decoders, width 1024, 16 heads, FFN 2688, horizon/pair residual.
- Optimizer: AdamW8bit, peak LR 6e-5, cosine schedule.
- Updates: 80,279; batch-pairs=1 (2 windows per step); frozen core/EMA.
- Training: 15,541 s (~4.32 h), peak VRAM 4.43 GiB.
- Remaining strict veto issues: `audio_persistence` and tiny negative `audio_drop` / `text_drop`; the old `score` blocker is gone relative to anchor.
- Stored artifacts: `predictor_transformer_cap327/model.pt` (2.1 GB, local only), evaluation JSONs, comparison JSON and training trace.

### 2.4 What has not been achieved yet

- No standard task-level evaluation against Qwen or open-source JEPA baselines.
- No generative text/QA/captioning capability in the model; Qwen3-0.6B currently supplies frozen text features only.
- No multi-seed error bars or second dataset for top-venue evidence.
- Current cap327 still optimises a custom latent score/frozen features and is not a deployable multimodal assistant.

## 3. Technical Next Steps

The detailed architecture is in `docs/V22_TECHNICAL_DESIGN.md`. In execution order:

### Phase A: Structured tri-modal predictor (old score)

1. Implement `StructuredTriModalForecast`: per-modality temporal encoders, cross-modal bottleneck, causal future decoder, modality-specific depth private decoders, horizon-gated pair residuals.
2. Match the cap327 parameter class (~300-330 M predictor) and keep the old V20/V21 loss for the first comparison.
3. Train on the same 80,279 fit pairs with frozen core/EMA; use `search` for decisions and leave `guard`/`validation` for final checks.
4. If this improves cap327 and reduces audio/text failures, run one unfreeze stage: adapters + fusion + EMA target updates (streams frozen first; test VRAM).

### Phase B: Language/task bridge

1. Freeze the best world predictor, precompute `h`, `q`, and modality contexts for task samples in BF16.
2. Add `LatentToQwenAdapter`: projector + gated cross-attention adapters into frozen Qwen3-0.6B with LoRA.
3. Train next-token loss on EPIC future event narration, action/object labels and constructed QA; future text is labels only, never history input.
4. Add standard task evaluation and Qwen baselines under the same splits.

### Phase C: Evidence package

1. Standard EPIC-KITCHENS tasks: action/verb/noun anticipation, next-active-object, retrieval, event confirmation, language descriptions/QA.
2. Baselines: copy, V21.2-H4 anchor, cap327, V22 structured predictor, Qwen3-0.6B projected/LoRA baseline, and stronger open JEPA frozen probes where feasible.
3. Ablations: temporal encoders, cross-modal bottleneck, private decoder depth, horizon residual, loss terms, frozen vs unfrozen upstream/EMA, latent cache vs joint training.
4. At least three seeds for main claims; mean ± std or confidence intervals; fixed participant splits and no leakage.
5. If possible, add a second dataset (another egocentric/video/audio task split) to demonstrate generalization.

## 4. Publication Strategy

### 4.1 Top-conference workshop

Most realistic near-term target for egocentric/multimodal video:

- CVPR/ICCV/ECCV egocentric, EPIC-KITCHENS, video understanding or multimodal SSL workshops.
- Story: capacity-matched tri-modal latent prediction study on EPIC, showing the role of predictor capacity/update budget, modality-private capacity and structured cross-modal attention; downstream task probes and Qwen/JEPA comparisons.
- Workshop papers are shorter (usually 4-8 pages) and often non-archival; good for early feedback and networking. They do not replace a main-conference publication.

### 4.2 Findings (ACL/EMNLP/NAACL)

- Consider only if the language/task bridge produces a genuine multimodal language contribution: event/QA/captioning tasks, Qwen3-0.6B baseline comparisons, multiple seeds and clear analysis of why a JEPA latent representation helps or does not help next-token generation.
- Findings is archival and formally published, but still below main-conference acceptance; venue fit is language/multimodal reasoning, not pure vision-only JEPA.

### 4.3 What would be needed for a main conference

- Strong standard benchmark results across at least two datasets, multiple seeds, strong open JEPA and multimodal LLM baselines, a clear novel method/insight, and sufficient compute/data for credible generalization.
- Not a near-term goal on the current 8 GB single-GPU setup.

## 5. Success Criteria

Near-term (workshop-ready):

- Structured tri-modal predictor matches or beats cap327 on the old V21 score without new blockers.
- Old score reported on search/guard/validation with ablations and at least 2-3 seeds for key comparisons.
- Task-level evaluation on EPIC shows measurable improvement over copy/anchor on at least two tasks.
- Qwen3-0.6B baseline comparison is implemented and honestly reported.
- Code, evaluation scripts, logs and reproducible configs are published; large weights are referenced by checksum or external host where GitHub limits prevent direct upload.

Findings-ready (if pursued):

- A clear multimodal-language result that is not just applying Qwen to projected features.
- Strong task metrics, baselines, ablations, and evidence that the JEPA latent bridge contributes beyond a language-only/readout baseline.
- Standard venue-quality writing and reproducibility package.

## 6. Risks and Decisions

- **Frozen core ceiling**: if unfreezing adapters/fusion/EMA does not materially improve old score, treat cap327 as a controlled predictor result and shift effort to task-level evaluation and language bridge rather than more predictor capacity.
- **Language decoder ignoring latents**: compare adapter/gated cross-attention against language-only and zero-latent baselines; ablate latent tokens.
- **Data leakage**: all future labels are targets; input history must be strictly causal; participant-disjoint folds are mandatory.
- **Compute limits**: do not start billion-parameter JEPA pretraining on local hardware; use cloud/multi-GPU only if a main-conference claim requires it.
- **Score interpretation**: V21 score is compressed by copy-baseline terms and is not a percentage accuracy; standard task metrics are required for publication claims.

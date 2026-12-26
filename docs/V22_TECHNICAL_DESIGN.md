# V22 Technical Design: Structured Tri-Modal Attention and a Decoupled Qwen Bridge

## Scope

This document records the design proposal for the next V22 phase. It is intentionally separate from the implementation and result branch (`research/hades-v22-progress`) so that architectural proposals, experiments and measured evidence can be reviewed independently.

Constraints:

- Stay on the V21/V22 latent prediction protocol and keep the existing V21 `score` / `veto` evaluation as the primary predictor-selection metric for now.
- Do not attempt an absolutely native end-to-end model from raw pixels, waveform and tokens on the 8 GB laptop GPU. Use the existing frozen foundation frontends and cached dense features.
- Reuse the capacity-matched `cap327` Transformer predictor as the starting point.
- Build toward external workshop-quality evidence first, then evaluate whether a Findings / ACL-EMNLP submission is justified.
- Keep participant-disjoint folds and strict causal masking. Future annotations are labels only and never enter the history input.

## Current Baseline: cap327

`cap327` is the capacity-matched Transformer predictor trained on the frozen V21.2-H4 core/EMA:

| Item | Value |
|---|---:|
| Predictor parameters | 325,538,818 |
| Trainable parameters (predictor + out heads) | 330,557,218 |
| Total model parameters | 561,867,456 |
| Architecture | 2 shared encoder layers, 4 shared decoder layers, 3 modality-specific depth-6 private decoders, width 1024, 16 heads, FFN 2688, horizon/pair private residual |
| Training updates | 80,279 |
| Batch | 1 ordered pair (2 windows per step) |
| Optimizer / LR | AdamW8bit / peak 6e-5, cosine decay |
| Training time / peak VRAM | 15,541 s (~4.32 h) / 4.43 GiB |
| Search / guard / validation score | 0.54748 / 0.56711 / 0.56952 |

Reference scores:

| Model | Search | Guard | Validation |
|---|---:|---:|---:|
| V21.2-H4 anchor | 0.53824 | 0.55621 | 0.55903 |
| V21.2-H4 candidate | 0.54383 | 0.56425 | 0.56927 |
| V22 Transformer fullfit (small) | 0.53609 | 0.55424 | 0.55732 |
| V22 Transformer cap327 | **0.54748** | **0.56711** | **0.56952** |

The strict V21 veto still reports `audio_persistence` and tiny negative `audio_drop` / `text_drop` values; the `score` and regression blockers are gone relative to the anchor. The remaining gap to a strong representation model is not just a training-step issue: the frozen core/EMA and the coarse token mixing limit how much cross-modal structure the predictor can express.

## Part 1: Structured Tri-Modal Attention Predictor

The current cap327 encoder concatenates four streams (`video`, `audio`, `text`, fused) into 64 tokens and runs one shared encoder. That already applies attention across modalities, but time modelling and cross-modal interaction are not separated. The next predictor (`StructuredTriModalForecast`) should make the interaction explicit.

### 1.1 Inputs and tokenisation

Inputs from the frozen core remain:

- `h`: `[B, 16, 1024]` fused history state.
- `z[m]`: `[B, 16, 1024]`, masked modality history for `m in {video, audio, text}`.
- `mask`: `[B, 16, 3]` valid-history mask.

For each modality:

```text
token[m, t] = LayerNorm(z[m, t]) + modality_embedding[m] + time_embedding[t]
```

Missing tokens are excluded with a key-padding mask. A fully missing modality must be handled explicitly (zero-value placeholder plus mask) so that softmax never sees an all-masked row.

### 1.2 Per-modality temporal encoders

Each modality gets its own temporal Transformer encoder (2 layers is the starting point) over the 16 observed history bins. This preserves modality-specific temporal dynamics before any cross-modal mixing.

Outputs:

- `memory_m`: `[B, 16, 1024]` per modality.
- `valid_m`: `[B, 16]`, propagated from `mask`.

These encoders are trained jointly with the predictor; the upstream core/EMA remain frozen in the first experiment.

### 1.3 Cross-modal bottleneck

Introduce `K` learnable bottleneck queries (start with `K = 8` or `16`):

```text
bottleneck_queries = learned_bank[K, 1024]
fused_memory = CrossModalAttention(
    queries=bottleneck_queries,
    keys=concat(memory_m for all valid modalities),
    key_padding_mask=concat(valid_m),
)
```

The bottleneck gives every modality a shared integration space without forcing all 48 time tokens into one attention matrix. `fused_memory` is concatenated with the three modality memories to form decoder keys `[B, 3*T + K, 1024]`.

### 1.4 Causal future decoder

Future queries:

```text
base_query[t] = future_query[t] + future_time[t] + h[:, -1]
```

- Use a shared future decoder over the 16 future bins.
- Apply a causal self-attention mask over future query slots so future bin `t` cannot attend to query slots after `t`.
- Cross-attend to the combined `[modality memories, fused bottleneck]` keys.
- Normalise the shared future latent `q` to unit norm as in V20/V21.
- Optional second pass: run one or two refinement rounds by feeding `q` back as an additional future-memory query.

### 1.5 Modality-specific private future decoders

Keep separate decoders for video, audio and text, and give each one cross-modal keys. For modality `m`:

```text
context_m = unit(mean_pool(z[m], mask_m))
pair_m    = unit(pair(q, context_m, bond=2))
horizon_m = 1 + 0.25 * tanh(horizon_parameters)
v_m       = unit(q + context_m + 0.35 * horizon_m * pair_m)
local_m   = PrivateDecoder_m(v_m + private_embedding[m], memory=[memory_m, fused_memory])
```

The horizon-gated pair residual preserves the inductive bias that helped the old anchor predictor and should improve `audio pair`, `delta` and the weak `text` branch.

### 1.6 Parameter-budget target

The target is to stay in the same class as `cap327` (roughly 300–330 M predictor parameters) while redistributing capacity:

- 3 temporal encoders: 2 layers each;
- cross-modal bottleneck: ~2 layers;
- shared future decoder: 2–4 layers;
- modality-specific private decoders: ~5–6 layers each.

Exact counts must be measured on CPU/meta before GPU training. The first implementation must be capacity-checked and smoke-tested under the same 7.2 GiB process limit as cap327.

### 1.7 Losses and controlled ablations

Phase A keeps the old V20/V21 JEPA loss unchanged so that results are directly comparable to cap327:

- shared future latent loss against EMA target;
- private per-modality losses;
- fixed/change/order/spread terms.

Only after that baseline is evaluated, add separate ablations:

1. modality-specific temporal encoders vs shared encoder;
2. bottleneck cross-modal fusion vs concatenated tokens;
3. causal future query decoder + refinement;
4. stronger random modality dropout during training;
5. cross-modal contrastive/retrieval loss;
6. text temporal-order ranking loss (the current loss only ranks video/audio order);
7. hard-video / worst-group reweighting.

All ablations use the same folds, seeds and update budget. `search` is used for selection; `guard` and `validation` are only evaluated for final confirmation.

## Part 2: Decoupled JEPA and Qwen3-0.6B Bridge

### 2.1 Current role of Qwen3-0.6B

Qwen3-0.6B is already integrated as the frozen text semantic encoder in `v21/assets.py` and the dense cache:

- pinned revision from `Qwen/Qwen3-0.6B`;
- `semantic()` uses the last hidden state, normalised to a 1024-d vector per event/text input;
- text feature dimension in `DIMS=(3072, 800, 1024)` is 1024.

It is not currently used as a generative decoder, instruction model or trainable language module.

### 2.2 Why next-token prediction and JEPA should be decoupled

JEPA predicts continuous future latent states in a shared representation space with an EMA target. Autoregressive language modelling predicts discrete next tokens in vocabulary space. Forcing the shared latent to be next-token logits conflates:

- uncertain future world state (continuous / multimodal / stochastic);
- a specific text tokenisation and a specific generated sentence.

The proposed resolution:

```text
world latent (JEPA)  ->  adapter / cross-attention  ->  Qwen3-0.6B decoder (LoRA)  ->  text / answers
```

- JEPA remains the representation and future-prediction learner.
- Qwen next-token loss acts only on the language decoder head.
- The decoder is conditioned on JEPA latents through a gated adapter; it does not replace the JEPA loss.
- Gradients into the world model can be disabled first, then enabled with a small weight and low LR for the adapter/adapters.

### 2.3 Latent-to-Qwen adapter

Module `LatentToQwenAdapter`:

- Source tokens: history fused state `h[16, 1024]`, predicted future `q[16, 1024]`, modality contexts `[3, 1024]`.
- Projection: LayerNorm + MLP to Qwen hidden size (1024), with a learned gate initialised near zero.
- Conditioning mechanism: add gated cross-attention adapters to selected Qwen layers (Flamingo-style), or prepend projected soft memory tokens; cross-attention is preferable for preserving strong language priors.
- Qwen base weights remain frozen. Train only:
  - cross-attention adapters;
  - LoRA on Qwen attention/FFN projections;
  - latent projector.
- Loss:
  - standard next-token cross-entropy on future event descriptions, action/object labels, or QA answers;
  - optional hidden-state alignment/distillation loss against a stronger teacher;
  - optional JEPA consistency term if the world model is later unfrozen.

### 2.4 Memory plan for the 8 GB laptop

Do not train cap327 and Qwen together end-to-end in the first pass.

1. Freeze the winning world predictor.
2. Precompute and cache `h`, `q`, and modality contexts for the task subset in BF16.
3. Train only the adapter/LoRA decoder using cached world latents and Qwen token targets.
4. Keep Qwen base frozen (roughly 1.2 GB in BF16); use a small batch and optional 4/8-bit loading only if required.
5. Once the decoder is stable, optionally unfreeze adapters/fusion/EMA in the world model for a short joint fine-tune and verify that the old V21 score does not regress.

### 2.5 Tasks and baselines

The language bridge should target standard, measurable task-level capabilities rather than free-form chat:

1. **Future event / action / object anticipation** on EPIC-KITCHENS: verb, noun, action, next-active-object.
2. **Event captioning / narration** from the same causal history.
3. **Event confirmation / retrieval** using within-video and cross-video negatives.
4. **Simple multimodal QA** constructed from EPIC annotations (next action/object/audio event), with strict participant and temporal splits.

Required baselines:

- copy/persistence baseline;
- V21.2-H4 anchor and V22 cap327 predictor (with the same readout/tasks);
- text-only or unimodal ablations;
- Qwen3-0.6B with projected frozen features or LoRA under the same task protocol;
- where feasible, a larger Qwen audio-visual model evaluated offline or with quantisation as an external upper reference.

Primary metrics for these tasks are accuracy, top-k accuracy, mAP or recall, plus generation metrics where captions are evaluated. The old V21 score remains reported unchanged for predictor comparison.

### 2.6 Stage ordering

1. Train and evaluate `StructuredTriModalForecast` with the old JEPA loss on 80,279 updates.
2. If it beats or matches cap327 without losing old-score health, freeze it and cache world latents for the task subset.
3. Train the Qwen adapter/LoRA bridge on cached latents.
4. Add the standard task suite and Qwen baselines.
5. Only then consider joint world-language fine-tuning and larger data.

## Risks

- Adding per-modality encoders and bottleneck layers can increase VRAM or step time; measure meta counts and smoke peak memory first.
- Cross-attention adapters can let the language decoder ignore world latents; use gate/ablation checks and compare against a language-only baseline.
- Future text labels can leak if tokenized future narrations are accidentally placed in the input; enforce causal data loading and add an explicit test.
- Optimising only the old V21 score can overfit the custom protocol; keep standard task metrics separate and do not tune on guard/validation.

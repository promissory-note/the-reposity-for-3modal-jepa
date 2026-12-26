# V22 Research Progress: Capacity-Matched Transformer Predictor (`cap327`)

## Summary

This branch records the current V22 progress: a predictor-only, capacity-matched Transformer forecast model (`cap327`) trained on top of the frozen V21.2-H4 anchor core and EMA target. It is the strongest raw V21/V22 score model so far and confirms that predictor capacity, modality-private depth and update budget are major factors in this tri-modal latent prediction setup.

This branch contains code, tests, small evaluation artifacts and a compressed training trace. Large model weights and feature caches are intentionally not committed; local paths and checksums are listed below. The research design for the next phase is on the separate `research/hades-v22-design` branch.

## Model and Training Configuration

`cap327` replaces the original V20/V21 shared/private predictor stacks with a larger `TransformerForecast` configured with:

- width 1024, 16 heads, FFN 2688, dropout 0.1;
- 2 shared history encoder layers;
- 4 shared future decoder layers;
- 3 modality-specific depth-6 private decoders;
- horizon-gated pair residual in each private branch;
- 325,538,818 predictor parameters;
- 330,557,218 trainable parameters including V22 output heads;
- 561,867,456 total model parameters including the frozen V21.2-H4 core and EMA.

Training protocol:

- Anchor core and EMA target frozen; upstream frontends remain frozen.
- Dataset: V21.2-H4 dense cache, `fit` fold only, 80,279 pairs; `search`, `guard` and `validation` held out.
- Updates: 80,279 optimizer steps, one ordered pair per step (`batch-pairs=1`, 2 windows per step).
- Optimizer: AdamW8bit, peak LR 6e-5, V21 cosine schedule.
- Loss: unchanged V20/V21 JEPA loss (`grouped_loss` reduces exactly to the original pair loss when batch is one pair).
- Peak VRAM: 4.43 GiB on RTX 5070 Laptop 8 GB.
- Training time: 15,541 s (~4.32 h) including training; evaluation and saving followed.

Exact predictor kwargs are stored in `result.json` under `predictor_kwargs`.

## Results

V21 held-out score (higher is better):

| Model | Search | Guard | Validation |
|---|---:|---:|---:|
| V21.2-H4 anchor | 0.53824 | 0.55621 | 0.55903 |
| V21.2-H4 candidate | 0.54383 | 0.56425 | 0.56927 |
| V22 small Transformer fullfit | 0.53609 | 0.55424 | 0.55732 |
| **V22 Transformer cap327** | **0.54748** | **0.56711** | **0.56952** |

Differences:

- cap327 vs anchor: search `+0.00924`, guard `+0.01091`, validation `+0.01048`.
- cap327 vs V21.2-H4 candidate: search `+0.00364`, guard `+0.00286`, validation `+0.00024`.
- cap327 vs previous V22 fullfit: search `+0.01139`, guard `+0.01287`, validation `+0.01220`.

Key component changes vs anchor:

- `delta` increased from `0.5286 / 0.5246 / 0.5279` to `0.5674 / 0.5639 / 0.5685`.
- audio `delta` increased from `0.5355 / 0.5413 / 0.5405` to about `0.600 / 0.613 / 0.609`.
- `persistence` increased from `0.5049 / 0.5049 / 0.5057` to `0.5108 / 0.5115 / 0.5123`.
- `text` is `0.5398 / 0.5490 / 0.5279` (anchor `0.5336 / 0.5387 / 0.5293`).
- `pair` is roughly on par or slightly better than anchor; `score` and regression blockers relative to anchor are gone.

Remaining strict V21 veto blockers relative to anchor:

- search: `audio_drop`, `text_drop`, `audio_persistence`;
- guard: `video_drop`, `audio_drop`, `text_drop`, `audio_persistence`;
- validation: `audio_drop`, `text_drop`, `audio_persistence`.

The drop values are small negatives (on the order of `1e-4` to `5e-4`); audio pair remains below `copy_pair` on these folds, so `audio_persistence` is still triggered. These blockers are retained in `comparison_cap327.json` for honest reporting.

Training fit diagnostics (last 1,000 steps):

- loss: 1.1405 (anchor final 10k average about 1.171);
- private loss: 0.4265 (anchor about 0.436);
- shared loss: 0.5179 (anchor about 0.537).

## Code Added or Modified

New V22 files:

- `v22/__init__.py`
- `v22/predictors.py`: `TransformerForecast` (small and per-modality depth configurable), `CTMForecast`, persistence ablation.
- `v22/model.py`: `ForecastCore`, freezing the V21 core/EMA and replacing only the predictor.
- `v22/objective.py`: pair-grouped V20/V21 loss for packed batches.
- `scripts/v22_train_predictor.py`: predictor-only trainer/evaluator with full-fit and resume-free active checkpoints.
- `tests/test_v22.py`: predictor shape, ablation/causality tests and meta parameter-count/budget checks.

This branch also includes the corresponding V21.2-H4 code modifications needed by the V22 cache/evaluation pipeline (modified `v20/*`, `v21/*`, `scripts/v20_audit.py`, `scripts/v21_local.sh`).

Validation:

```text
python -m pytest -q tests/test_v22.py
3 passed
```

## Artifacts in This Branch

`reports/v22_cap327/`:

- `result.json`: full training metadata and in-result metrics;
- `eval_search.json`, `eval_guard.json`, `eval_validation.json`: fold metrics;
- `comparison_cap327.json`: anchor/candidate/previous fullfit/cap327 comparison;
- `prior_comparison_fullfit.json`: previous V22 fullfit comparison;
- `training_trace.jsonl.gz`: compressed 80,279-step training trace (6.8 MB).

Not committed due to repository size limits:

- `predictor_transformer_cap327/model.pt` (~2.1 GB): local asset copy; SHA256 in `result.json`:
  `d1eac43693839c7b466c959a33dc7730aac5df629ba928b1f55839e235daf5a9`
- dense V21.2-H4 cache and source media assets.

## Interpretation

The earlier V22 small Transformer predictor used only 54.7 M predictor parameters and was trained with `batch-pairs=8` for 10,035 optimizer updates. Both the capacity and the number of optimizer updates were much smaller than the anchor predictor. With a ~325.5 M predictor and 80,279 updates, cap327 improves the old score substantially and exceeds both the anchor and the previous candidate on raw score while retaining the same causal folds and held-out evaluation protocol.

This supports the hypothesis that the earlier failure was dominated by training/control mismatch and predictor capacity rather than by the Transformer forecast idea itself. The frozen core/EMA still limits real intelligence, and audio persistence/text remain weak, motivating the next phase: structured tri-modal attention, upstream/EMA adaptation, and a decoupled Qwen language/task bridge described on `research/hades-v22-design`.

## Local Paths

- Worktree: `/home/promissory/Documents/tav-hades-v22`
- Model output: `/home/promissory/JEPA_Assets/V22/predictor_transformer_cap327/`
- Training log (local, not committed): `/home/promissory/JEPA_Assets/V22/train_transformer_cap327.log`

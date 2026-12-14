# ART P0 Performance Baseline

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU
- PyTorch: 2.13.0+cu132 / CUDA 13.2
- Batch: 2 x accum 8
- Train samples: 421
- JEPA online parameters: 13,637,856
- EMA target parameters: 4,570,752
- DataLoader load: 0.084 s
- prepare_batch: 0.239 s
- Full train step: 70.2 ms
- Peak GPU memory: 772.5 MiB
- Free disk: 13.0 GiB

## Component timing

| Component | ms |
|---|---:|
| encode_context_ms | 7.10 |
| predict_ms | 6.04 |
| encode_targets_ms | 8.06 |
| criterion_ms | 9.61 |
| forward_backward_ms | 61.89 |
| optimizer_ms | 0.48 |
| ema_update_ms | 1.45 |

## Notes

- Cache loading is excluded from step timing after install.
- forward/backward timing includes encoder, target encoder, fusion, predictors and loss.
- This is a single-batch microbenchmark, not a full training run.
- No model code was changed by this profile.

## Implications

- The shared predictor is only about 6.0 ms of a 70.2 ms train step; loop-depth
  compute is not the main bottleneck for this batch size.
- `prepare_batch` is about 239 ms with `num_workers=0`, much larger than the
  GPU step. The real wall-clock bottleneck is the CPU data pipeline.
- Peak GPU memory is only about 773 MiB at batch 2. The 8 GB GPU has room for
  larger micro-batches or more expensive predictor blocks.
- Priority consequences: A (target quality) remains the highest-value model
  experiment; P1 looped predictor is a representation test, not a speed win;
  P2 adaptive computation is low value at this scale; data-loader workers are
  worth more than predictor loop savings.
- P3 should focus on the data pipeline first, not artificial multi-mask
  shared execution.

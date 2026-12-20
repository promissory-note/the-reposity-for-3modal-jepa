# HADES V15 模型结构与分模块参数统计

- online: **483,811,068**
- EMA/target: **170,028,864**
- 总参数: **653,839,932**

- 架构: d_model=1024, d_shared=1024, d_private=512, attention_heads=16, dim_feedforward=1280, encoder_dim_feedforward=4096, fusion_dim_feedforward=2048, predictor_dim_feedforward=1408, predictor_layers=6, fusion_layers=3, fusion_queries=12, video_encoder_layers=4, audio_encoder_layers=4, text_encoder_layers=4, time_encoding_bands=512, residual_target=True, zero_init_predictor_output=True

| 顶层模块 | 总参数 | online | EMA/冻结 | 占比 |
|---|---:|---:|---:|---:|
| encoders | 161,353,536 | 161,353,536 | 0 | 24.68% |
| projections | 8,675,328 | 8,675,328 | 0 | 1.33% |
| fusion | 37,818,368 | 37,818,368 | 0 | 5.78% |
| shared_predictor | 68,789,504 | 68,789,504 | 0 | 10.52% |
| private_predictors | 206,366,976 | 206,366,976 | 0 | 31.56% |
| target_encoder | 170,028,864 | 0 | 170,028,864 | 26.00% |
| observations | 61,500 | 61,500 | 0 | 0.01% |
| semantic | 491,904 | 491,904 | 0 | 0.08% |
| tensor_reader | 253,952 | 253,952 | 0 | 0.04% |

## 部署路径预算（预算上限 486,811,068）

| 路径 | 总标量 | 余量 |
|---|---:|---:|
| media events | 485,856,129 | 954,939 |
| text events | 485,856,129 | 954,939 |
| media future | 485,930,881 | 880,187 |
| speech future | 485,932,033 | 879,035 |
| speech linear | 485,849,221 | 961,847 |
| speech phonetic | 485,858,475 | 952,593 |

## 小型权重

| 文件 | 字节 | tensor scalars |
|---|---:|---:|
| balanced.pt | 109,637 | 26,664 |
| error.pt | 59,909 | 14,364 |
| future.pt | 413,341 | 102,012 |
| linear.pt | 78,498 | 19,200 |
| phonetic.pt | 122,675 | 28,454 |
| speech.pt | 1,003,957 | 247,674 |
| temporal.pt | 591,536 | 147,456 |

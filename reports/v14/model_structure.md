# HADES V14 模型结构与分模块参数统计

## 世界主干（JepaCore）

- 架构：d_model=1024, d_shared=1024, d_private=512, attention_heads=16, dim_feedforward=2128, predictor_layers=9, fusion_layers=2, fusion_queries=12, video_encoder_layers=2, audio_encoder_layers=2, text_encoder_layers=2, time_encoding_bands=512
- online 参数：**560,344,252**
- EMA/target 参数：**70,256,928**
- 世界总参数（online+target）：**630,601,180**
- 所有模型参数（含冻结/缓冲之外参数）：**630,601,180**（顶层模块外参数 0）

| 顶层模块 | 总参数 | online 参数 | 冻结/target 参数 | 占总参数比例 |
|---|---:|---:|---:|---:|
| encoders | 61,581,600 | 61,581,600 | 0 | 9.7655% |
| projections | 8,675,328 | 8,675,328 | 0 | 1.3757% |
| fusion | 25,545,888 | 25,545,888 | 0 | 4.0510% |
| shared_predictor | 115,933,904 | 115,933,904 | 0 | 18.3847% |
| private_predictors | 347,800,176 | 347,800,176 | 0 | 55.1537% |
| target_encoder | 70,256,928 | 0 | 70,256,928 | 11.1413% |
| criterion | 0 | 0 | 0 | 0.0000% |
| observations | 61,500 | 61,500 | 0 | 0.0098% |
| semantic | 491,904 | 491,904 | 0 | 0.0780% |
| tensor_reader | 253,952 | 253,952 | 0 | 0.0403% |

### 编码器与投影分模块

| 模块 | 总参数 | online 参数 |
|---|---:|---:|
| encoders.text | 25,539,744 | 25,539,744 |
| encoders.audio | 18,536,544 | 18,536,544 |
| encoders.video | 17,505,312 | 17,505,312 |
| projections.text | 2,891,776 | 2,891,776 |
| projections.audio | 2,891,776 | 2,891,776 |
| projections.video | 2,891,776 | 2,891,776 |

## V12/V14 Recovery 适配器（动态 1024/512/1024 架构）

- state_dict 标量：**247,674**

| 子模块 | 参数 | state_dict 标量 |
|---|---:|---:|
| shared | 65,536 | 65,536 |
| unique | 32,768 | 32,768 |
| mix | 65 | 65 |
| clock | 16,512 | 16,512 |
| transition | 8,256 | 8,256 |
| lift | 65,536 | 65,536 |
| private | 32,768 | 32,768 |
| teacher | 12,480 | 12,480 |
| read | 3,900 | 3,900 |
| gate | 65 | 65 |
| persistence | 195 | 195 |
| risk | 65 | 65 |

## 预算路径核算（部署标量，不含训练优化器状态）

| 路径 | 总标量 | 预算上限 | 余量 |
|---|---:|---:|---:|
| media events | 562,389,313 | 563,344,252 | 954,939 |
| text events | 562,389,313 | 563,344,252 | 954,939 |
| media future | 562,464,065 | 563,344,252 | 880,187 |
| speech future | 562,465,217 | 563,344,252 | 879,035 |
| speech linear | 562,382,405 | 563,344,252 | 961,847 |
| speech phonetic | 562,391,659 | 563,344,252 | 952,593 |

## V13 读取头与发布小权重

- EventReader/FutureReader 隐藏宽度 64；事件向量 2×96；FutureReader center 4×1024，新增 64→1024 latent_head；PrefixHead d_shared=1024、tokens=64（skip 输入 1024）。

| 文件 | 字节 | tensor scalars | SHA-256 |
|---|---:|---:|---|
| balanced.pt | 109,637 | 26,664 | `ea9c84dbb40eb178…` |
| error.pt | 59,909 | 14,364 | `315ccf6a258d0070…` |
| future.pt | 413,341 | 102,012 | `764e4de1ee33ac99…` |
| linear.pt | 78,498 | 19,200 | `1ac119fe49170d7b…` |
| phonetic.pt | 122,675 | 28,454 | `40fee6f584be1337…` |
| speech.pt | 1,005,365 | 247,674 | `a1239cdf5baaac67…` |
| temporal.pt | 591,536 | 147,456 | `3b7f8ec7bcb106b6…` |

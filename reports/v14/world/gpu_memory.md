# V14 世界训练 GPU 显存记录

| 实验 | steps | 峰值 allocated (GiB) | 峰值 reserved (GiB) | 整卡空闲 (GiB) | 说明 |
|---|---:|---:|---:|---:|---|
| 560.3M 成功（accum=1, teacher） | 640 | 5.5713 | 5.7168 | 1.0989 | 640 步，272.4s |
| 560.3M 失败（accum=16） | 8 | 6.886 | ~6.80 | 0.02 | 第 8 步 OOM；失败日志保留 |
| 探测 accum=1（3 步） | 3 | 5.5711 | 5.7148 | 1.1014 | 每微批一步 |
| 探测无 teacher accum=16（2 步） | 2 | 6.7218 | 6.7969 | 0.0194 | 累积梯度常驻，接近 OOM |

逐步记录见 `world/train_steps.jsonl`；完整 metrics 见 `world/metrics.json`。

# 实验记录 (EXPERIMENTS)

最近更新：2026-12-15 23:22 CST

## 环境与固定设置

- 环境：conda `/home/promissory/miniconda3/envs/tav-jepa-c/bin/python`，`PYTHONPATH=src`
- 设备：`cuda` (RTX 5070 Laptop 8GB)，bf16 AMP（`runtime.mixed_precision=true`, `prefer_bf16=true`）
- 真实数据：`data/real/stage26_trainval.jsonl`（train 421 + validation 80；test 单独锁定）
- 政策：`--policy completed`（离线事件结束上界；原始清单无 `available_at`，不是实测在线可用性）
- 视频：通过 `configs/real_stage26.yaml` 使用只读旧缓存 `TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt`（路径 realpath 对齐，缓存命中率 100%）；音频从原 MP4 即时解码（PTS 裁剪→resample→mel）
- 分词器：`data/processed/stage17_epic_tokenizer.model`（vocab 4096, pad 0）
- 真实数据清单构建：`scripts/build_real_manifests.py`；解码/mask 审计：`scripts/audit_real_data_decode.py`

## 已执行命令

### 核心测试

```bash
PYTHONPATH=src PATH=/home/promissory/miniconda3/envs/tav-jepa-c/bin:$PATH bash scripts/test_core.sh
# 结果: 161 passed, 8 skipped (原快照 153/11；本机 CUDA 可用导致 3 个 CUDA skip 变为通过)
```

### CUDA 合成 smoke

```bash
python -m tav_jepa.experiment --demo --small --device cuda --steps 12 \
  --memory liquid --cross 0.1 --shadow --out runs/gpu_smoke_002
```

- 首次 `runs/gpu_smoke_001` 失败：AMP bf16 下 `torch.lerp` dtype 不一致（已修复，见 ISSUES #2）
- `runs/gpu_smoke_003`（新基础设施）：12 steps，val every 4，best.pt/last.pt/validation csv/training_curves.svg 正常生成
- `runs/resume_test`：6 steps → resume auto 到 12 steps 成功

### 真实数据 smoke / 队列

```bash
# 2-step real smoke（自动 batch 探测通过）
python -m tav_jepa.experiment --manifest data/real/stage26_trainval.jsonl \
  --config configs/real_stage26.yaml --policy completed --device cuda \
  --memory off --cross 0 --steps 2 --seed 42 --num-workers 2 --auto-batch \
  --out runs/real_smoke_001

# 30-step liquid+cross0.1 real smoke（验证脚本）
python -m tav_jepa.experiment --manifest data/real/stage26_trainval.jsonl \
  --config configs/real_stage26.yaml --policy completed --device cuda \
  --memory liquid --cross 0.1 --steps 30 --seed 42 --val-every 10 \
  --early-stop-patience 3 --num-workers 2 --auto-batch --out runs/real_smoke_002
```

## 消融设计 A–E（seed 42 短程筛选）

公共参数：`--steps 400 --val-every 50 --early-stop-patience 8 --num-workers 2 --auto-batch --policy completed --device cuda --seed 42`

| ID | 目录 | memory | cross |
|---|---|---|---|
| A | `runs/real_ablation/A_off_cross0_s42` | off | 0.0 |
| B | `runs/real_ablation/B_gate_cross0_s42` | gate | 0.0 |
| C | `runs/real_ablation/C_liquid_cross0_s42` | liquid | 0.0 |
| D | `runs/real_ablation/D_off_cross01_s42` | off | 0.1 |
| E | `runs/real_ablation/E_liquid_cross01_s42` | liquid | 0.1 |

- 队列脚本：`scripts/run_real_ablation_screen.sh`
- 日志：`logs/real_ablation/*.log`, 队列状态 `logs/real_ablation/queue.log`
- 选择指标只看 validation（`metrics.json` 中 paired U/C_train 与 diagnostics/validation_metrics.csv 的 `loss_total`），**不使用 test 选型**

## 自动显存适配（--auto-batch）

- 探测方法：临时构建同配置 `JepaCore`，在真实准备 batch 上执行一次前向/反向，限制峰值 ≤ 85% 总显存，向下尝试 micro-batch 2→1；保持 effective batch = configured_batch × configured_accum
- 真实 smoke 结果：configured 2×8=16 → selected 2×8=16；probe peak 464.8 MiB / 7682.8 MiB；AMP bf16
- 训练峰值（real_smoke_001 / 002）：651.6 / 656.6 MiB allocated，722-730 MiB reserved

## 基础设施新增/修复

- `Trainer.fit_steps`: 步数上限训练 + 周期 validation + best.pt/last.pt + early stopping + KeyboardInterrupt 保存 last.pt
- `Trainer.resume`: 恢复 model/optimizer/scheduler/scaler/RNG/global_step/best_validation_loss
- 非有限值恢复：loss 非 finite 跳过该 micro-batch 不反传；grad norm 非 finite 清零梯度并跳过优化器/EMA/步数
- `experiment.py`: `--config` 叠加、`--resume auto|<path>`、自动避免覆盖已有输出目录（`_002`）、`--val-every`, `--early-stop-patience`, `--num-workers`, `--auto-batch`
- 测试：added 3 tests in `tests/test_causal_v2.py`（AMP autocast、video cache adapter+dataset、unique out/resume、fit_steps+resume+early stop、nonfinite skip）；总计 161 passed, 8 skipped

## 追加实验（2026-12-16）

### A/B/C 三种子（400 steps）
`scripts/run_real_memory_seeds.sh`（双 lane 并发，seed 43/44；seed42 来自 screen）
- 输出：`runs/real_ablation/{A_off_cross0_s43,A_off_cross0_s44,B_gate_cross0_s43,B_gate_cross0_s44,C_liquid_cross0_s43,C_liquid_cross0_s44}`
- rich eval：`scripts/evaluate_real.py --checkpoint runs/real_ablation/<name>/checkpoints/best.pt --split validation ...`

### 1000-step 规模验证（A/C，seed 42/43/44）
`scripts/run_real_scale.sh`（seed42，双 lane），`scripts/run_real_scale_missing.sh`（补跑 A_s43、C_s44）
- 输出：`runs/real_scale/{A_off_cross0_1000_s42..44,C_liquid_cross0_1000_s42..44}`
- 公共参数：`--steps 1000 --seed {42,43,44} --val-every 50 --early-stop-patience 8 --num-workers 2 --auto-batch --cross 0 --policy completed --config configs/real_stage26.yaml --manifest data/real/stage26_trainval.jsonl`
- 日志：`logs/real_scale/{queue.log,seed_queue.log,missing_queue.log}`

### 锁定 test 评测
```bash
python scripts/evaluate_real.py \
  --checkpoint runs/real_scale/<name>/checkpoints/best.pt \
  --split test --manifest data/real/stage26_trainval.jsonl \
  --test-manifest data/real/stage26_test.jsonl \
  --device cuda --batch-size 8 --num-workers 2 \
  --output-dir runs/real_scale/<name>/rich_eval_test
```

### 资源事件
- 4 个 1000-step 训练并发导致内存耗尽（每个进程缓存 1.8GiB）；2 个进程被 OOM kill（exit 137），被杀的 A_s43/C_s44 已删除空目录后通过 `run_real_scale_missing.sh` 重跑成功。
- 结论：本机最多 2 个训练进程并发（RAM 约束），GPU 显存充足（~657 MiB/run）。

### 最终测试
- 核心测试：`162 passed, 8 skipped`（新增 real_report/recache/fit_steps/nonfinite 等测试）
- 所有实验均未修改原始项目、未覆盖历史权重、未 push/commit。

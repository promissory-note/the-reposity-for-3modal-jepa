# HADES v3 screen 前 3 名模型（2026-12-16）

来源：`TAV-JEPA-HADES-V3` 分支 `research/hades-v3` 的 `runs/hades_v3/screen`（seed 42，400 步，真实 EPIC-KITCHENS-100 stage26 train 421 / validation 80，`--policy completed`，`--low-vram`，`--max-vram-gib 7.2`）。
本目录收录该轮 `screen` 已完成 trial 中按搜索分数排名前 3 的 `best.pt`（按内部验证损失选出的 checkpoint）及对应配置、指标、诊断文件。`screen` 共 16 个 trial，上传时已完成 12 个；第 13 个 trial 仍在运行，`confirm`（3 seeds × 1000 步）尚未执行，因此这些是**探索性 400 步筛选候选**，不是最终晋升模型。

## 排名（相同 seed 42 / 400 步 / validation 80 窗口）

| 排名 | 目录 | 设计改动 | score ↓ | paired val loss ↓ | 文字 / 音频 / 视觉 MSE ↓ | 文字 / 音频 / 视觉有效秩 | 语义宏召回 | best val loss |
|---|---|---|---|---:|---:|---|---|---:|
| 0（基线） | trial_00 | 无教师 / 无记忆 / 无路由 / depth 4 | 1.0000 | 0.09487 | 0.83830 / 0.03614 / 0.02762 | 1.91 / 9.23 / 3.34 | — | — |
| 1 | `models/trial_03_whitening_teacher/` | 语义教师白化（teacher=3, ZCA whitening） | **0.9944** | **0.09442** | **0.83440** / 0.03618 / **0.02726** | **3.37** / 8.84 / 3.34 | 14.29% | 0.32528 |
| 2 | `models/trial_02_unified_teacher/` | 统一类型教师（teacher=2, unified-type） | 0.9963 | 0.09466 | 0.83698 / 0.03625 / 0.02727 | 1.87 / 8.91 / 3.31 | 17.86% | 0.32873 |
| 3 | `models/trial_08_window_regularization/` | 分路窗口队列正则（regularize=1, window_weight=0.02） | 0.9969 | 0.09463 | 0.83677 / 0.03617 / 0.02739 | 1.91 / 8.60 / 3.36 | — | 0.32487 |

- `score` 为三路误差相对 trial_00 的比值的均值（越低越好），并带最差比值 >1.05 及有效秩比值 <0.8 的入围惩罚；三者在 history 中均为 `eligible=true`。
- 三者均为 seed 42、单 seed、400 步；验证集仅 3 个参与者，语义宏召回基于 7 类 / 15 个已见单标签格，属探索性证据。
- 相对基线改善幅度均 <1.5%；trial_03 的主要变化是文字有效秩由 1.91 升至 3.37（+77%），并伴随文字/视觉 MSE 小幅下降；音频 MSE 与有效秩基本未改善。
- 其余 trial：trial_01 原始教师 0.9987、trial_04 联合教师 0.9987、trial_05 均衡损失 1.0023、trial_06/07 路由 1.0473/1.1207（未入围）、trial_09/10/11 gate/liquid/dual 记忆 1.0039/1.0024/1.0032。

## 目录内容

每个模型目录含：
- `best.pt`：完整训练 checkpoint（含 `model`、`optimizer`、`scheduler`、`config`、`rng_state`，约 175–184 MB，Git LFS 管理）；
- `config.json`：完整配置（含 `hades` 教师/正则设置）；
- `metrics.json`、`validation.jsonl`、`diagnostics/{train_metrics.csv,validation_metrics.csv,training_curves.svg}`、`latents.npz`：该 trial 的训练/验证指标、逐窗口记录与潜变量。
- 根目录 `screen_history.json`：上传时 `runs/hades_v3/screen/history.json` 快照（12 个已完成 trial）。

## 加载

环境：conda `tav-jepa-c`（Python 3.11, PyTorch 2.13.0+cu132）。`best.pt` 为 `torch.load(..., weights_only=False)` 可读的 dict；`JepaCore(ckpt["config"])` 后 `load_state_dict(ckpt["model"])` 已本地验证可严格加载（692 个张量）。

```python
import sys, torch
sys.path.insert(0, "src")
from tav_jepa.models import JepaCore

path = "results/hades_v3_screen_2026-12-16/models/trial_03_whitening_teacher/best.pt"
ckpt = torch.load(path, map_location="cpu", weights_only=False)
model = JepaCore(ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()
print("step:", ckpt["global_step"], "best_val_loss:", ckpt["best_validation_loss"])
```

trial_02 / trial_03 训练时使用了 `--teacher-cache`（由冻结的 `results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt` 生成；对应 `teacher_2.pt` / `teacher_3.pt` 未包含在本目录，如只做推理不需要；复训/复评语义头时需按 `scripts/text_probe_v3.py` / `training/teacher.py` 重新生成）。trial_08 未使用教师缓存（仅窗口队列正则）。

## 校验

见 `SHA256SUMS`。Git LFS 克隆：`git lfs install && git lfs pull --include="results/hades_v3_screen_2026-12-16/models/**/best.pt"`。

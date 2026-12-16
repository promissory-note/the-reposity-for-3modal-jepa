# TAV-JEPA-C V2 真实数据训练报告（2026-12-16）

## 0. 摘要

- 项目：`TAV-JEPA-C V2`（GitHub 分支 `research/causal-liquid-v2`）
- 目标：三模态（video / audio / text）JEPA 世界模型；验证液态记忆（liquid）、普通门控（gate）、跨模态辅助预测（cross）与无记忆（off）在真实 EPIC-KITCHENS-100 stage26 数据上的效果
- 训练：全部从零训练，未使用外部预训练权重；旧版 `TAV-JEPA-C` 的 `best.pt` 与 V2 重建架构不兼容，未加载
- 数据政策：`completed`（离线事件结束时间上界；原清单无 `available_at`，无法做真实在线可用性 `verified` 结论）
- 核心结果：1000 步从零训练后 validation U≈0.030 / cosine≈0.97；locked test U≈0.030。液态记忆相对 off 在 3/3 seeds 上方向一致但仅约 1–2% 改善，远小于 seed 方差，**不构成显著优势**；gate 与 liquid 在 400 步等价；cross 0.1 在短训下对 latent U/C 负面。

## 1. 环境（实际检测）

- GPU：NVIDIA GeForce RTX 5070 Laptop GPU，8151 MiB；Driver 595.112.07 / CUDA 13.2
- PyTorch：`2.13.0+cu132`，CUDA 可用
- Conda：`/home/promissory/miniconda3/envs/tav-jepa-c`（Python 3.11.18，32 CPU cores，RAM 14 GiB）
- 磁盘：实验前约 18 GiB 可用；每训练进程视频缓存常驻约 1.8 GiB（RAM 为主要瓶颈；实测最多 2 个训练进程并发）

## 2. 代码与基础设施修复

- `src/tav_jepa/models/dynamics.py`：修复 CUDA bf16 AMP 下 `torch.lerp` dtype 不匹配崩溃（gate/liquid 两个分支），增加 CPU autocast 复现回归测试
- `src/tav_jepa/data/video_cache.py` + `dataset.py`：支持只读旧视频窗口缓存适配（`os.path.realpath` 对齐符号链接路径；100% 命中 stage26 窗口）
- `src/tav_jepa/training/trainer.py`：
  - 新增 `fit_steps`：步数上限训练 + 周期 validation + `best.pt`/`last.pt` + early stopping + `KeyboardInterrupt` 保存 `last.pt`
  - 非有限 loss 跳过该 micro-batch（连续 100 次报错保护）；grad norm 非有限时清零并跳过优化器/EMA/步数
  - 记录 `grad_norm`、`step_skipped`、GPU 峰值显存、CPU RSS、步耗时
  - `resume` 恢复 model/optimizer/scheduler/scaler/RNG/global_step/best_validation_loss
- `src/tav_jepa/experiment.py`：新增 `--config` 叠加、`--resume auto|<path>`、自动输出目录防覆盖（`_002` 后缀）、`--val-every`、`--early-stop-patience`、`--num-workers`、`--auto-batch`
- `--auto-batch`：在真实 batch 上执行前向/反向探测显存，限制峰值 ≤85% 总显存，保持 effective batch = configured micro-batch × accum；本机实测选择 2×8=16，probe peak 464.8 MiB，bf16 AMP
- `src/tav_jepa/evaluation/real_report.py` + `scripts/evaluate_real.py`：rich 评测（U/C_train、cosine、centered cosine、target/pred std 与 effective rank、collapse、per-modality MSE、跨模态 drop、4 horizon 分格、temporal shift、训练速度与显存）
- 测试：核心测试 **162 passed, 8 skipped**（新增 AMP dtype、video cache、fit_steps/resume/early stop、非有限值、real_report 等测试）

## 3. 真实数据审计（EPIC-KITCHENS-100 stage26）

来源：`reports/REAL_DATA_AUDIT.json`, `reports/REAL_DATA_DECODE_AUDIT.json`；清单：`data/real/stage26_{train,validation,trainval,test}.jsonl`

| split | windows | participants | videos | video/audio decode valid | context text (completed) | future text (completed) | tri-modal observed |
|---|---:|---:|---:|---|---:|---:|---:|
| train | 421 | 19 | 27 | 421/421, 421/421 (coverage 1.0) | 353 (83.8%) | 90 (21.4%) | 79 (18.8%) |
| validation | 80 | 3 | 5 | 80/80, 80/80 (1.0) | 68 (85.0%) | 17 (21.3%) | 15 (18.8%) |
| test | 372 | 6 | 6 | 372/372, 372/372 (1.0) | 319 (85.8%) | 123 (33.1%) | 111 (29.8%) |

- 隔离检查：train/validation/test 的 participant、video、media 均无交集（isolation_ok=true）
- 视频缓存：stage26 全部 1746 个 window 条目 100% 命中且 valid、coverage_min=1.0；原始视频直接解码抽检 24/24 有效
- 全量音频解码：train/val/test 所有窗口 context+future 均 valid、coverage_min=1.0
- 文本边界：原始清单无 `available_at`；`verified` 策略下历史文本/动作可用窗口为 0。`completed` 策略过滤跨界文本（被截断的 `original_stop > cutoff`）后，未来文本监督仅覆盖约 21% 的 train/val 窗口。**未伪造任何时间戳/标签**。

## 4. 实验设置

公共设置：`stage26_trainval.jsonl`（train 421 / validation 80），`--policy completed`，`configs/stage26_jepa_26m.yaml` + `configs/causal_v2.yaml` + `configs/real_stage26.yaml`，effective batch 16（micro 2 × accum 8），bf16 AMP，`--auto-batch`，`--num-workers 2`，grad clip 1.0，EMA decay 0.996，val every 50，early stop patience 8。

| ID | memory | cross | steps | seeds | 用途 |
|---|---|---|---:|---|---|
| A | off | 0.0 | 400 | 42/43/44 | 无记忆基线 |
| B | gate | 0.0 | 400 | 42/43/44 | 普通门控记忆 |
| C | liquid | 0.0 | 400 | 42/43/44 | 液态记忆 |
| D | off | 0.1 | 400 | 42 | 跨模态辅助 |
| E | liquid | 0.1 | 400 | 42 | 液态 + 跨模态 |
| A1000 | off | 0.0 | 1000 | 42/43/44 | 规模验证基线 |
| C1000 | liquid | 0.0 | 1000 | 42/43/44 | 规模验证候选 |

选择指标只看 validation；test 仅在 validation 选型锁定后做一次最终评测。

## 5. 结果

### 5.1 400-step 筛选（validation，rich eval best.pt）

| ID | memory | cross | seed | train sec | best val loss | U ↓ | C_train ↓ | cosine ↑ | obs MSE ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | off | 0 | 42 | 301.4 | 0.4307 | 0.07944 | 0.10115 | 0.9210 | 0.09564 |
| B | gate | 0 | 42 | 316.8 | 0.4311 | 0.07915 | 0.10077 | 0.9213 | 0.09580 |
| C | liquid | 0 | 42 | 316.1 | 0.4322 | 0.07915 | 0.10086 | 0.9213 | 0.09582 |
| D | off | 0.1 | 42 | 355.9 | 0.4401 | 0.08462 | 0.10747 | 0.9158 | 0.09495 |
| E | liquid | 0.1 | 42 | 487.3 | 0.4384 | 0.08374 | 0.10655 | 0.9167 | 0.09487 |

A/B/C 三种子（400 steps，validation）：

| condition | U (mean ± sd) | C_train (mean ± sd) | cosine (mean ± sd) | obs MSE (mean ± sd) |
|---|---:|---:|---:|---:|
| A off | 0.07432 ± 0.00444 | 0.09713 ± 0.00419 | 0.92606 ± 0.00442 | 0.09833 ± 0.00435 |
| B gate | 0.07426 ± 0.00424 | 0.09702 ± 0.00392 | 0.92612 ± 0.00422 | 0.09843 ± 0.00444 |
| C liquid | 0.07411 ± 0.00441 | 0.09695 ± 0.00388 | 0.92627 ± 0.00438 | 0.09838 ± 0.00437 |

结论：400 步下三者几乎等价；liquid vs gate 差异（U 0.00015）远小于 seed sd（≈0.0044）；cross 0.1 使 latent U/C 退化约 5–7%，仅观测 MSE 略低。

### 5.2 1000-step 规模验证（validation，rich eval best.pt）

| condition | seeds | U (mean ± sd) | C_train (mean ± sd) | cosine (mean ± sd) | centered cosine | obs MSE |
|---|---|---:|---:|---:|---:|---:|
| A off | 42/43/44 | 0.03065 ± 0.00355 | 0.04024 ± 0.00416 | 0.96951 ± 0.00353 | 0.95997 ± 0.00414 | 0.09297 ± 0.00304 |
| C liquid | 42/43/44 | **0.03021 ± 0.00298** | **0.03944 ± 0.00306** | **0.96995 ± 0.00296** | **0.96076 ± 0.00304** | **0.09248 ± 0.00276** |

逐 seed U / C_train：

| seed | A off | C liquid |
|---|---|---|
| 42 | 0.03455 / 0.04480 | 0.03342 / 0.04267 |
| 43 | 0.02980 / 0.03927 | 0.02966 / 0.03907 |
| 44 | 0.02761 / 0.03665 | 0.02754 / 0.03659 |

Liquid 在 3/3 seeds 上所有指标方向一致略好，但平均效应约 1–2%，远低于 seed 方差；paired seed 均值 ΔU = −0.00044 ± 0.00059。属于弱正向信号，尚不能宣称显著优势。

### 5.3 锁定 test 集最终评测（372 windows / 6 participants）

Selection 完全基于 validation；test 只在选型后评测一次：

| condition | test U (mean ± sd) | test C_train (mean ± sd) | cosine | centered cosine | obs MSE |
|---|---:|---:|---:|---:|---:|
| A off 1000 | 0.03032 ± 0.00376 | 0.04005 ± 0.00308 | 0.96983 ± 0.00374 | 0.96016 ± 0.00306 | 0.10528 ± 0.00127 |
| C liquid 1000 | **0.02991 ± 0.00305** | **0.03945 ± 0.00207** | **0.97024 ± 0.00304** | **0.96075 ± 0.00206** | 0.10551 ± 0.00161 |

逐 seed test U / C_train：

| seed | A off | C liquid |
|---|---|---|
| 42 | 0.03439 / 0.04282 | 0.03318 / 0.04090 |
| 43 | 0.02960 / 0.04060 | 0.02941 / 0.04037 |
| 44 | 0.02698 / 0.03673 | 0.02714 / 0.03708 |

test 上 liquid 均值略好约 1.4–1.5%，但 s44 反向；与 validation 结论一致：弱正向、不显著。

### 5.4 诊断指标（1000-step 代表值）

- 有效秩：off pred rank 8.15–9.12 vs target 8.95–10.08；liquid pred rank 8.13–9.39 vs target 8.92–10.37；未见严重塌缩（400 步时 rank 收缩更强：pred ~7.6 vs target ~10.5）
- 各 horizon U（seed42 off [0.0276,0.0324,0.0393,0.0292]；liquid [0.0262,0.0315,0.0378,0.0290]）；短/长 horizon 无显著差异
- 跨模态 drop 均值：audio ≈ +0.001–0.007（去掉过去 audio 使误差变差，audio 有贡献）；text ≈ 0；video 主导。text 监督稀疏且贡献弱
- temporal shift baseline：shift_minus_U ≈ 0.18–0.23（真配对显著优于同视频 ≥5s 错位对照）
- 显存：单 run 训练峰值约 652–657 MiB（auto-batch probe 465 MiB）；无 NaN，无 skipped optimizer steps

## 6. 问题与局限

1. 原始清单无文本/动作交付时间 `available_at` → 无法做 `verified` 在线因果评估；当前全部结果基于 `completed` 离线事件结束上界
2. 严格过滤后 future text 仅约 21% 窗口；tri-modal observed 约 19%；text 条件贡献≈0，当前模型实际为 video-centric + 少量 audio
3. 旧版 `best.pt` 与 V2 不得兼容（`private_predictors.*.output_norm` shape 192 vs 96），未迁移权重
4. 验证集仅 3 个 participant（validation 80 窗口），seed 方差大；液态记忆效应量 1–2% << seed 方差，统计功效不足
5. 4 个 1000-step 训练并发曾导致 14 GiB RAM 耗尽（每进程 1.8 GiB 视频缓存），2 个进程被 OOM kill；恢复为最多 2 并发后全部成功重跑
6. 模型非 SOTA；无外部预训练、单一 EPIC 子集、无独立第二数据集

## 7. 结论与下一步

- 工程链路与真实数据训练已跑通并显著收敛（1000 步 validation U≈0.030，test U≈0.030）
- 液态记忆相对 off 有一致但微弱的正向趋势；gate 与 liquid 在 400 步完全等价 → 不足以作为核心创新叙事
- 优先下一步：更多 seeds/participants 验证液态效应；更长预算（2000–3000 步）；修复文本监督（重建未来事件标签/获取真实交付时间）；强化音频目标/编码器；在更长预算下重测 cross 单项；增加音频 mel 缓存/共享缓存以支持更多并发

## 8. 复现与产物

- 代码/文档：`src/tav_jepa/`、`scripts/`、`configs/`、`tests/`、`PROGRESS.md`、`EXPERIMENTS.md`、`RESULTS.md`、`TODO.md`、`ISSUES.md`
- 真实清单：`data/real/stage26_{train,validation,trainval,test}.jsonl`
- 审计：`reports/REAL_DATA_AUDIT.json`、`reports/REAL_DATA_DECODE_AUDIT.json`
- 结果汇总：`reports/real_ablation_summary.{json,md}`、`reports/real_scale_summary.{json,md}`
- 精简结果包：`results/real_stage26_2026-12-16/`（各 run 的 metrics/诊断 CSV/rich eval 报告，不含大权重）
- 模型权重：已通过 Git LFS 上传两个 1000-step 选中权重至 `results/real_stage26_2026-12-16/models/{A_off_cross0_1000_s42,C_liquid_cross0_1000_s42}/best.pt`（约 175–178MB/个，含 optimizer 状态；本地完整权重仍在 `runs/real_scale/*/checkpoints/best.pt`）

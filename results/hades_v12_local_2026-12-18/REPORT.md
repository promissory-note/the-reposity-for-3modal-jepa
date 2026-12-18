# HADES V12 本地训练、消融与复验报告

- 日期：2026-12-18
- Worktree：`/home/promissory/Documents/tav-hades-v12`（独立 worktree，未修改旧工作树/旧权重）
- 分支/提交：`research/hades-v12` @ `e2c104fbf8e6e88d032986dc7f131e294260b123`
- 运行目录：`runs/v12_20261218_1534/`；交付归档：`results/hades_v12_local_2026-12-18/`
- 约束：未读取 test 答案；不自动替换默认模型；未上传原始媒体/教师缓存/第三方模型；保留失败和跳过记录

## 1. 环境与数据预检

- 硬件：NVIDIA GeForce RTX 5070 Laptop GPU，8151 MiB；驱动 595.112.07，CUDA 13.2；PyTorch `2.13.0+cu132`（CUDA 可用，bf16 True）
- Conda：`/home/promissory/miniconda3/envs/tav-jepa-c`（Python 3.11.18）；未重装 PyTorch；`transformers 4.57.6`、`safetensors 0.8.0`、numpy 2.4.6、scipy 1.17.1
- 磁盘：开始约 11 GiB 可用；GPU 空闲约 539 MiB
- LFS 主干：`results/hades_v9_pilot/A_cosine_s42/model.pt` 已拉取（71 MiB；SHA-256 `f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89`，校验通过）
- `sha256sum -c reports/v12/SHA256SUMS`：全部通过（weights/hades_v12 与 reports/v12 文件一致）
- 本地 Qwen2.5-0.5B-Instruct：复用 `/home/promissory/Documents/tav-hades-v8/runs/hades_v9_pilot/qwen_data/qwen`；`model.safetensors` SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` 校验通过
- 真实数据：`data/raw/EPIC-KITCHENS-100 -> /home/promissory/Documents/tav-hades-v8/data/raw/EPIC-KITCHENS-100`（只读链接）；`data/real/stage26_trainval.jsonl` 共 **501** 窗口、32 个媒体文件、**0** 缺失；`DEVICE` 探测 `cuda` 可用
- CREMA-D：`runs/v12_crema_clips/` 共 264 个训练片段（actors 1010–1031）+ 192 个保留片段（actors 1048–1063）全部 SHA-256 校验通过；可复现实验的 456 个 `.flv` 文件齐全（不含原始媒体上传）
- 核心测试：`bash scripts/test_core.sh` → **268 passed, 8 skipped**（18.88 s；skip 为未提供可选媒体/合成素材）

## 2. 各模式运行结果

### 2.1 合成 demo（`runs/v12_20261218_1534/demo`）
- 18 个窗口；三路均有观测（`valid_private = [6, 24, 24]`）；`race/report.json`、`audit.json` 生成；`eligible_for_trial=False`（合成数据准入失败，符合 V12 说明）
- 选中 `slow`，验证 score 2.66575；训练均值对照 0.77148（合成数据不可用于真实结论）

### 2.2 真实 EPIC 三模态 `media`（DEVICE=cuda，BATCH=2）
- 清单：`stage26_trainval.jsonl`（缓存 meta：fit 309 / search 53 / guard 59 / validation 80；participants 严格隔离）；teacher 缓存来自本地 Qwen（688 历史事件 / 198 类，dim 192，white=true，tie=false）
- 缓存与训练：编码 501 窗口（耗时主要在此，包含真实音视频解码/编码）；`full_seconds`=20.30 s；`controller_training_s`=41.78 s；**总墙钟 33 min 39 s**；完成 14 候选搜索、审计、流式、误差/均衡校准与 3-seed repeat；无 OOM/NaN/跳步
- 搜索选中：**`r8`**；validation score **0.76943**，per-modality MSE text 0.77682 / audio 0.01947 / video 0.01096，teacher_cosine 0.09278，latent 0.01811
- 准入判定：`eligible_for_trial=False`（selected candidate 虽优于 simple：guard candidate score 0.62180 vs simple 0.63684、3 人中 2 人改善、无模态回退；但未通过全部 baseline 门控，`mean` 决策 `no_modality_regression=False`，故整体未准入）
- 受控复验 `repeat.json`（seed 42/45/46，固定配方）：simple 0.78265；no_teacher **0.77650**；full 0.77759；add 0.77756；no_liquid 0.77964；no_mask 0.77669；no_geometry 0.77961；no_skip 0.77870；no_replay 0.77353；r8 0.77415；no_teacher 相对 simple 改善约 0.8%
- 审计 `audit.json`：full 权重（text/audio/video）= [0.0824, 0.4611, 0.4565]，simple = [0.0701, 0.5145, 0.4154]；同人错位 score 0.90437
- 校准：`error` accepted=True（residual mean 0.013442 vs original 0.018106，rank 11.37）；`balanced` accepted=True（residual mean 0.013428，rank 14.27）
- 连续学习 `continual/stream.json`：initial 0.60622 → without_replay 0.56746 → adaptive 0.57944；decision accepted=False（wins 2/3，no_modality_regression=False）

### 2.3 真实 EPIC 文字 `text`（CPU 默认）
- 清单 `stage26_trainval.jsonl`：fit 259 / search 44 / guard 50 / validation 68（no_context=80）；teacher 缓存 688 历史事件 / 198 类
- 耗时约 **1 min 59 s**（`full_seconds`=10.28 s，`controller_training_s`=21.67 s）；14 候选搜索/审计/流式/校准/repeat 完成
- 搜索选中：**`mask_obs`**；validation score **0.66434**，per-modality text MSE 0.81525；**`eligible_for_trial=False`**（candidate guard score 0.43326 差于 simple 0.39991；各项 baseline 门控未通过）
- `repeat.json`（3 seeds）：simple 0.66225；no_teacher **0.66149**；full 0.66106；add 0.66357；r8 0.65937；no_liquid 0.66249；no_mask 0.66225；no_geometry 0.65994；no_skip 0.66272；no_replay 0.66131
- 审计：full/simple 权重均为 [1.0, 0.0, 0.0]（仅文字通路）；同人错位 score 0.66371；文字有效槽位 `valid_slots=[0,9,7,0]`，未来私有有效 `valid_private=[16,0,0]`（文字目标稀疏）
- 校准：error / balanced 均 `accepted=False`；residual mean 0.105256 vs original 0.111973（rank 4.53 vs 3.12）
- 连续学习：initial 0.47531 → without_replay 0.35683 → adaptive 0.37378，decision accepted=False（wins 2/2，未满足>2人的多数条件）

### 2.4 CREMA-D 音视频 `speech`（DEVICE=cuda，BATCH=8，`crema` 模式）
- 片段：456 个（fit 168 / search 48 / guard 48 / validation 192）；Qwen 仅用于离线特征/教师；无标签泄漏
- 耗时约 **1 min 46 s**（`full_seconds`=9.80 s，`controller_training_s`=20.90 s）；14 候选搜索/审计/流式/两类校准/repeat、时间检索、blackout 均完成
- 搜索选中：**`no_teacher`**；validation score **0.25966**，audio MSE 0.01775 / video MSE 6.05e-05，teacher_cosine 0.0039，transcript_accuracy 0.1667；**`eligible_for_trial=True`**（candidate score 0.22215 vs simple 0.23409，4/4 人改善，所有 baseline 门控通过）
- `repeat.json`（seed 42/45/46）：simple 0.27185 → no_teacher **0.26494**（约 −2.5%）；full 0.28460；add 0.28358；r8 0.26503；no_liquid 0.26263；no_mask 0.26204；no_geometry 0.26204；no_skip 0.26239；no_replay 0.26664
- 审计：full 权重 [0.0, 0.3226, 0.6774]（audio/video 贡献约 32.4%/67.6%），simple 权重 [0.0, 0.2781, 0.7219]；同人错位 score 0.38073（原始 0.25974 → 0.38073，错位显著变差，支持时序特异预测）；有效槽位 [192,192,192,192]，私有槽位 [0,576,768]
- 校准：error accepted=True（residual mean 0.01139，rank 2.59；original 0.02601/rank 22.50）；balanced accepted=True（residual mean 0.01259，rank 9.09）；train mean 0.013633
- 连续学习：initial 0.29153 → without_replay 0.28437 → adaptive **0.27639**；decision accepted=True（wins 4/4，no_modality_regression=True）→ 仅通过独立流式实验门槛，未替换离线模型
- 时间检索 `temporal/report.json`（seed 42 适配绑定）：time 88/192 (45.83%)、audio 82/192、video 42/192、mean 81/192、reverse_time 42/192、recurrent 32/192；total params 13,854,885，`temporal.pt` 已生成
- 黑场保护 `blackout.json`：normal original/protected score ≈0.259664→0.259664（无差异）；masked original **28.4665** → protected **0.289954**（video MSE 0.2181→8.23e-05）

## 3. GPU、耗时与模态贡献汇总

| 模式 | 设备/批量 | 墙钟耗时 | 搜索/控制耗时 | 关键结论 |
|---|---|---:|---:|---|
| demo | CPU / 2 | <1 min | full 2.10 s | 18 窗口，接口通过，准入失败（符合预期） |
| media | cuda / 2 | 33 min 39 s | full 20.30 s；controller 41.78 s | 选中 r8，validation 0.76943，未准入；主要耗时在 501 窗口音视频编码 |
| text | cpu / 默认 | 1 min 59 s | full 10.28 s；controller 21.67 s | 选中 mask_obs，0.66434，未准入；文字目标稀疏 |
| speech | cuda / 8 | 1 min 46 s | full 9.80 s；controller 20.90 s | 选中 no_teacher，0.25966，准入通过；repeat −2.5%；时间检索 88/192 |

- 参数预算（所有模式一致）：compressed 11,975,516 + reserved 1,770,127 + adapter 80,442 = **13,826,085** / 上限 13,860,828；含 teacher/controller 的训练期参数未计入该单路径预算
- 模态贡献：CREMA 音视频权重接近 32%/68%，同人错位使 score 0.2597→0.3807；EPIC media full 权重约 text 8.2%/audio 46.1%/video 45.7%，但 `eligible=False`，text-only 选择全权重在文字通路；EPIC text 目标有效槽位稀疏（[0,9,7,0]），预测秩低（original 3.12 vs target 3.03）
- 无 OOM、无 NaN、无跳步；所有日志见 `logs/` 与各模式 `log.txt`

## 4. 失败、异常与跳过

- 首次 CREMA-D 训练片段下载脚本遇到 1 个文件 `hash mismatch` 后中止（当时已落盘 207/264 个）；重试下载剩余 58 个文件并逐个核对 SHA-256，最终 264/264 训练片段及 192/192 保留片段全部通过，无损坏文件保留
- GitHub 网络偶发 TLS 握手失败/early EOF；通过重试完成 `git fetch`；不影响最终仓库内容
- 未发现缺失真实媒体、未使用合成数据替代真实 EPIC 数据、未运行 test 集；`demo` 的准入失败是合成数据预期行为
- 没有修改任何旧工作树/旧模型/旧数据；`weights/hades_v12` 默认权重未覆盖

## 5. 交付与上传说明

- 本地完整运行：`runs/v12_20261218_1534/`
- 归档目录：`results/hades_v12_local_2026-12-18/`（报告、SUMMARY、日志、JSON 记录、自进化 race 记录与最佳/候选权重；不含媒体、teacher.pt、cache.gz、Qwen 模型）
- 供 Astra 分析的最佳/必要权重：
  - `best_weights/media_best_r8.pt`、`best_weights/text_best_mask_obs.pt`、`best_weights/speech_best_no_teacher.pt`
  - `self_evolution/{media,text,speech}/race/*`（selection/report/controller 及各候选 `.pt`）
  - 校准/流式/时间头：各模式 `error/calibration.pt`、`balanced/calibration.pt`、`continual/protected.pt`；speech `temporal/temporal.pt`
- 新旧隔离：默认模型仍为分支原有 `weights/hades_v12`，本次选中权重仅作为本地候选归档

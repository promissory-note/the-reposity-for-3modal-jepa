# HADES V9 第一阶段本地实验报告

- 日期：2026-12-17
- 项目：`/home/promissory/Documents/tav-hades-v8`（独立 git worktree，detached HEAD `9c354fa59cf0c5454d58330494922e3613ad407e`，目标分支 `research/hades-v8`）
- 输出目录：`/home/promissory/Documents/tav-hades-v8/runs/hades_v9_pilot`
- 范围：仅完成环境预检、原生模型诊断、真实三模态 20 步 GPU 试跑（A/B 两组）与报告；**未启动长时间训练、未替换旧模型、未删除数据、未上传结果、未合并分支**。

## 1. 环境预检

详见 `ENVIRONMENT.md`。摘要：
- GPU：RTX 5070 Laptop GPU 8 GiB / 8151 MiB，驱动 595.112.07，CUDA 13.2；PyTorch `2.13.0+cu132`，CUDA 可用，bf16 支持 True
- Conda：`tav-jepa-c`（Python 3.11.18）；补齐 `transformers==4.57.6` 与 `safetensors 0.8.0`（未替换 PyTorch）
- 数据：`data/real/stage26_trainval.jsonl`（SHA-256 `b02b4457…8cd1`）计数 train **421** / validation **80**；19/3 participants、27/5 videos；媒体缺失 0；只读 `data/raw` 符号链接指向原 EPIC-KITCHENS 数据；抽检原始视频/音频解码 valid/coverage=1.0
- LFS 主干：`results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt`（176 MiB，SHA-256 `604278a951737edc87a97be99b28f4414ad9ca947f91f67a968503632bf491d8`，`sha256sum -c` 通过）
- 核心测试：`bash scripts/test_core.sh` → **228 passed, 8 skipped**（exit 0）
- 本地 Qwen2.5-0.5B-Instruct：`runs/hades_v9_pilot/qwen_data/qwen`（通过 `scripts/prepare_v7.py --download` 校验下载；`model.safetensors` SHA-256 `fdf756fa…8fb7fe`）；离线加载（`local_files_only=True, trust_remote_code=False`）

## 2. 原生模型诊断（Phase 2）

实现：新增独立脚本 `scripts/diagnose_v9.py`（不改动/不覆盖任何权重）。对比：
- trained：`trial_02_unified_teacher/best.pt`（step 400）
- random_init：同配置 `JepaCore`，`seed_everything(2026)` 随机初始化
- 数据：validation 80 windows，`completed` 策略，未读取 test
- 指标：context 在线编码器 token 级特征统计、shared/private 对比（CKA）、未来 unified target 秩、梯度范数（validation 前 4 个 batch，仅 backward 不更新权重）、移除模态后 unified U 误差、同视频同参与者 ≥5s 时间错位误差

### 2.1 表征统计（validation context，token 级）

| 模型 | 模态 | 表示 | 有效秩 | 特征方差均值 | 平均余弦 | 协方差 top1 | top5 | top10 | n tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| trained | text | shared | 3.66 | 0.9544 | 0.1011 | 0.641 | 0.939 | 0.963 | 524 |
| trained | text | private | 7.23 | 0.5225 | 0.5239 | 0.464 | 0.838 | 0.916 | 524 |
| trained | audio | shared | 7.07 | 1.0968 | 0.0005 | 0.277 | 0.867 | 0.987 | 2000 |
| trained | audio | private | 7.80 | 1.0580 | 0.0425 | 0.232 | 0.854 | 0.976 | 2000 |
| trained | video | shared | 14.27 | 1.0805 | 0.0259 | 0.244 | 0.593 | 0.813 | 1280 |
| trained | video | private | 17.53 | 1.0196 | 0.0971 | 0.141 | 0.530 | 0.791 | 1280 |
| random | text | shared | 20.85 | 0.2640 | 0.7520 | 0.315 | 0.543 | 0.699 | 524 |
| random | text | private | 17.59 | 0.3461 | 0.6603 | 0.305 | 0.582 | 0.749 | 524 |
| random | audio | shared | 16.32 | 0.2793 | 0.7232 | 0.260 | 0.662 | 0.825 | 2000 |
| random | audio | private | 15.91 | 0.2427 | 0.7587 | 0.219 | 0.637 | 0.830 | 2000 |
| random | video | shared | 21.42 | 0.7265 | 0.2751 | 0.108 | 0.440 | 0.711 | 1280 |
| random | video | private | 17.92 | 0.6589 | 0.3415 | 0.152 | 0.524 | 0.780 | 1280 |

- 未来 unified target 有效秩：trained **9.71**，random **11.64**。
- Shared vs private 线性 CKA（trained / random）：text 0.345 / 0.863；audio 0.936 / 0.759；video 0.687 / 0.771。
- 解读：训练模型的共享表征明显更塌缩，尤其 **text shared 仅 3.66 秩、top1 解释 64.1%**，audio shared 7.07；private 保持更高秩（text 7.23、audio 7.80、video 17.53）；video 保留最多共享秩（14.27），仍低于随机初始化（21.42）。随机模型特征方差/秩更高但余弦相似度也较高（初始权重各向异性）。

### 2.2 各模态梯度范数（validation 前 4 个 batch 平均，不更新参数）

| 量 | trained | random_init |
|---|---:|---:|
| text encoder / projection / total | 0.1959 / 0.1689 / 0.2859 | 0.2519 / 0.5652 / 0.6188 |
| audio encoder / projection / total | 0.4148 / 0.2442 / 0.4837 | 2.9283 / 2.2368 / 3.6878 |
| video encoder / projection / total | 0.0732 / 0.1291 / 0.1486 | 1.7460 / 1.0847 / 2.0576 |
| shared_predictor | 0.3702 | 3.8900 |
| observation_heads | 0.3013 | 1.7842 |
| semantic_head | 0.0* | 0.0* |

\* 诊断阶段未挂载 teacher cache，未计算 semantic loss，故 semantic head 梯度为 0；真实教师监督梯度见 Phase 3 试跑日志。text/audio/video 的 private predictor 范数（trained）：0.3009 / 0.2513 / 0.0885（random：0.3561 / 1.5019 / 2.0892）。

### 2.3 移除模态与时间错位（unified U，越低越好）

| 指标 | trained | random_init |
|---|---:|---:|
| full context U（80 windows） | **0.06986** | 1.09527 |
| full U（participants P07/P29/P30） | 0.03275 / 0.12756 / 0.07745 | 1.11085 / 1.07512 / 1.08869 |
| drop text U / Δ（drop−full） | 0.06981 / **−0.00005**（present-only −0.00006，coverage 85%） | 1.07175 / −0.02352 |
| drop audio U / Δ | 0.08124 / **+0.01138** | 1.06218 / −0.03309 |
| drop video U / Δ | 0.24327 / **+0.17341** | 1.07082 / −0.02445 |
| 时间错位 paired windows | 80 | 80 |
| 真配对 vs 错位 U（shifted−real） | **+0.13738**（real 0.06986 / shifted 0.20724） | −0.00045（real 1.09527 / shifted 1.09482） |

时间错位逐参与者（shifted−real，trained）：P07 −0.00075（36 windows）、P29 +0.26809（20）、P30 +0.23565（24）；random 对应约 0。结论：训练权重主要依赖 video（移除后 U 0.070→0.243），audio 有可测贡献（+0.0114），text 几乎无贡献（Δ≈0）；训练模型的时序敏感度主要由 P29/P30 驱动，P07 上时间错位未劣化，说明并非所有参与者都依赖真实时间动态。

诊断显存峰值（CUDA allocator）：trained allocated 486.77 MiB / reserved 672.0 MiB；random 487.21 / 722.0 MiB。完整数据见 `COLLAPSE_REPORT.json`、`MODALITY_ANALYSIS.json`。

## 3. 真实三模态 GPU 试跑（Phase 3）

### 3.1 本地 Qwen 离线教师缓存

命令（详见 `teacher_cache.log`）：
```bash
python -m tav_jepa.training.teacher --manifest data/real/stage26_trainval.jsonl \
  --policy completed --llm runs/hades_v9_pilot/qwen_data/qwen \
  --out runs/hades_v9_pilot/teacher_qwen.pt
```
- 耗时 25.5 s；输出 `teacher_qwen.pt`（8.2 MiB，SHA-256 `cb05fbad3157865fd7c64b2d5c6ce7590f57dfc4a7629169a21b79eee6d5548c`）
- 元数据：manifest `b02b4457…8cd1`、policy `completed`、dim 192、white true、tie false、ridge 0.1、history_events **688**、classes **198**
- 仅使用本地 Qwen2.5-0.5B-Instruct 嵌入，未调用远程推理；教师模型与缓存不进入诊断 zip

### 3.2 配对试跑设置（A/B 串行，单 GPU）

公共设置：`--device cuda --num-workers 0 --max-vram-gib 7.2 --policy completed --memory off --seed 42 --steps 20 --val-every 20`；配置文件叠加 `configs/real_stage26.yaml + configs/low_vram.yaml + configs/v4_content.yaml + configs/v5_cp.yaml`；`low_vram`：micro batch 1、gradient accumulation 16、gradient checkpointing；bf16 AMP（`prefer_bf16=True`）；数据 `data/real/stage26_trainval.jsonl`（421/80），未使用 test。

- **A 基础语义蒸馏**：`runs/hades_v9_pilot/A_cosine_s42`（无 prototype 配置）
- **B 语义蒸馏 + 原型学习**：`runs/hades_v9_pilot/B_prototype_s42`（额外 `--config configs/v7_prototypes.yaml`，hades.prototype_past/future=0.03）

实际命令已记录并封装在 `scripts/run_v9_pilot.sh`。

### 3.3 试跑结果

| 项目 | A_cosine_s42 | B_prototype_s42 |
|---|---:|---:|
| 完成步数 / seed | 20 / 42 | 20 / 42 |
| train_seconds | 103.1 | 104.5 |
| 真实三模态呈现次数 | 65 | 65 |
| loss_nonfinite_micro_batches | 0 | 0 |
| skipped_optimizer_steps | 0 | 0 |
| grad_norm min / median / max | 1.244 / 1.648 / 6.194 | 1.249 / 1.652 / 6.218 |
| early_stopped | False | False |
| 训练 loss total（首 → 末） | 3.261 → 1.864（均值 2.382） | 3.386 → 1.933（均值 2.479） |
| unified loss（首 → 末） | 0.957 → 0.103 | 0.957 → 0.103 |
| semantic_past（首 → 末） | 0.799 → 0.713 | 0.799 → 0.683 |
| semantic_future（首 → 末） | 0.261 → 0.038 | 0.261 → 0.034 |
| prototype_past（首 → 末） | 未启用 | 3.053 → 2.143 |
| prototype_future（首 → 末） | 未启用 | 1.109 → 0.092 |
| 验证 loss_total（step 20） | 1.9736 | 1.9783 |
| 验证 predicted_unified | 0.09793 | 0.09812 |
| 验证 participant macro MSE（stdout） | 0.131348 | 0.131634 |
| GPU allocated 峰值 | 518.5 MiB | 518.5 MiB |
| GPU reserved 峰值 | 744.0 MiB（0.727 GiB） | 744.0 MiB（0.727 GiB） |
| 预算 7.2 GiB | 通过 | 通过 |
| 最优/最新权重 | 177 MiB ×2 + model.pt 71 MiB | 177 MiB ×2 + model.pt 71 MiB |

- 两组日志均出现 `semantic_past` 与 `semantic_future`；B 组额外出现有限的 `prototype_past/prototype_future`，随训练下降。
- 两组均无 OOM、NaN/Inf 损失、优化器跳步或梯度异常；每个 optimizer step 前后梯度范数有限；三模态样本出现 65 次（>0；按 20 步×16 micro-batch=320 次呈现，占约 20%，与 stage26 严格过滤后 future text 稀疏一致）。
- 观测说明：20 步仅为工程/稳定性试跑；A/B 的验证损失差异（1.9736 vs 1.9783）在统计上无意义，**不能据此判断原型学习优劣**。phase 2 中 trained 模型 semantic head 梯度为 0 是因为诊断未挂载 teacher；pilot 中 teacher 已接入并正常产生语义损失。
- 本阶段未出现需要回滚的失败；如需下一步，应在固定新参与者/新数据后按更长预算与 seed 42/43/44 做配对复验，而不是基于这 20 步选型。

## 4. 产物清单

目录：`/home/promissory/Documents/tav-hades-v8/runs/hades_v9_pilot/`
- `ENVIRONMENT.md`、`COLLAPSE_REPORT.json`、`MODALITY_ANALYSIS.json`、`TRAINING_REPORT.md`、`GPU_MEMORY.json`
- `A_cosine_s42/`、`B_prototype_s42/`：`metrics.json`、`validation.jsonl`、`latents.npz`、`diagnostics/{train_metrics.csv,validation_metrics.csv,training_curves.svg}`、`model.pt`、`checkpoints/{best.pt,last.pt}`
- `logs/A_cosine_s42.log`、`logs/B_prototype_s42.log`、`teacher_cache.log`
- `teacher_qwen.pt`（8.2 MiB 离线教师缓存）、`qwen_data/`（本地 Qwen2.5-0.5B-Instruct 与 prepare_v7 校验数据；不放入诊断 zip）
- `hades_v9_code.patch`：本轮新增代码（`scripts/diagnose_v9.py`、`scripts/run_v9_pilot.sh`）的 git 补丁
- `HADES_V9_DIAGNOSTICS.zip`：诊断与报告归档（不含原始音视频、第三方模型、教师缓存、训练权重）

本轮未修改/覆盖既有模型权重与数据；未执行 git commit/push/merge。

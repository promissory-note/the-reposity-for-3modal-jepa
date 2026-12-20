# HADES V16.1 单变量对照实验：统一目标模态融合比例（Target Recovery）

- 日期：2026-12-20
- 代码分支：`research/hades-v16`（基线提交 `4a5c623`；本轮代码新增 `scripts/v16_target_recovery.py`）
- 本轮运行目录：`runs/v16_1_target_20261220_212411/`
- 本地环境：RTX 5070 Laptop 8GB，PyTorch `2.13.0+cu132`，AdamW8bit，bf16，gradient checkpointing
- 本轮只做一次正式训练：`steps=790`、`seed=42`、`lr=8e-5`、`batch=1`、`grad_accum=1`；不运行 HADES 自动搜索、不加载父模型、不改变数据划分、不使用模拟数据。

## 1. 结论摘要

**本轮是一次“局部改善、主指标未同时达标、整体不晋级”的实验。**

单变量改动严格限定为：在 `v16_search.apply(cfg, recipe)` 之后，将 `cfg["model"]["unified_fusion_weights"]` 覆盖为 `{text:0.2, audio:0.2, video:0.6}`；`cfg["loss"]["modality_weights"]` 保持 `{text:1.0, audio:1.0, video:1.0}`，其余结构、配方、数据、种子、步数、优化器全部与上一轮 B（V16 candidate）一致。

### 1.1 固定观测误差（validation）

| 指标 | A：V14 control | B：V16 candidate | C：V16.1 target recovery | C vs B | C vs A |
|---|---:|---:|---:|---|---|
| `loss_obs_audio` | 0.0310158 | 0.0335213 | **0.0311875** | **改善**（−0.0023338，约 −7.0%） | 略差（+0.0001717） |
| `loss_obs_video` | 0.0194080 | 0.0211257 | **0.0211286** | **未改善**（+0.0000029，约 +0.014%） | 更差（+0.0017206） |
| `loss_obs_text` | 0.1719883 | 0.1693661 | 0.1732025 | 变差（+0.0038364） | 变差（+0.0012142） |

**结论：没有同时优于 B 的 audio 和 video；也没有在 audio/video 两项同时超过 A。** 具体来说：

- audio 相对 B 明显改善（约 7.0%），但只追回到接近 A 的水平（仍略差于 A）；
- video 相对 B 基本不变（略差 0.0000029），且仍明显差于 A；
- text 观测误差相对 B/A 均变差。

### 1.2 统一预测与其他核心指标

| 指标 | A | B | C | 解释 |
|---|---:|---:|---:|---|
| `predicted_total` | 0.0163689 | 0.0342438 | **0.0157387** | C 比 B 明显改善（约 −54.0%），并略优于 A（约 −3.9%） |
| `loss_total` | 1.4588850 | 1.2656839 | 1.4259429 | C 高于 B（更差），但低于 A |
| `persistence_unified` | 1.1151963 | 1.2532665 | 1.1252669 | C 高于 A、低于 B |
| `predicted_total / persistence` | 0.01468 | 0.02732 | 0.01399 | C 恢复到 A 的量级 |
| shared 有效秩（整体） | 15.3864 | 15.1655 | 15.2469 | 略高于 B，仍低于 A |
| private 有效秩（整体） | 21.1832 | 21.1928 | **22.0914** | C 最高，但不足以单独作为晋级依据 |

### 1.3 共享表征与各模态谱

通过统一协议 `v16_budget.py --validation` 在相同验证集 media cache 上统计（audio/video n=80，text 可用匹配窗口 n=68）：

| 模态 / 指标 | A | B | C |
|---|---:|---:|---:|
| audio shared 有效秩 | 7.145 | 2.594 | **6.458** |
| audio private 有效秩 | 1.546 | 2.126 | 1.814 |
| audio shared 最大主方向占比 | 0.584 | 0.749 | **0.534** |
| audio private 最大主方向占比 | 0.931 | 0.848 | 0.882 |
| video shared 有效秩 | 6.544 | 5.642 | 5.440 |
| video private 有效秩 | 4.807 | 5.475 | 5.292 |
| video shared 最大主方向占比 | 0.429 | 0.419 | 0.432 |
| video private 最大主方向占比 | 0.505 | 0.425 | 0.401 |
| text shared 有效秩 | 9.285 | 12.605 | 12.977 |
| text private 有效秩 | 13.245 | 17.041 | 16.785 |

- 目标融合比例从 `1/1/1` 改回 `0.2/0.2/0.6` 后，**audio 共享表征的低秩/主方向集中明显缓解**：shared 有效秩 2.59 → 6.46，最大主方向占比 0.749 → 0.534，回到接近 A 的水平。
- 但 **video 的共享谱没有改善**（5.64 → 5.44，主方向占比 0.419 → 0.432）；text 共享秩略升但 private 秩略降。
- 整体 shared rank 仅从 15.17 升到 15.25，尚未解决整体塌缩问题。

### 1.4 梯度范数与检索辅助损失（训练逐步日志）

`grad_shared_{text,audio,video}` 是 `model.projections[m].shared_head` 的梯度范数（训练日志字段）；retrieval 为训练辅助损失：

| 指标 | A | B | C |
|---|---:|---:|---:|
| `grad_shared_text` 最后一步 / 最后50步均值 | 0.1806 / 0.1613 | 0.1420 / 0.1365 | 0.1798 / 0.1248 |
| `grad_shared_audio` 最后一步 / 最后50步均值 | 0.1264 / 0.1369 | **0.6052 / 0.9416** | 0.1631 / 0.1594 |
| `grad_shared_video` 最后一步 / 最后50步均值 | 0.0659 / 0.0714 | 0.0613 / 0.0777 | 0.0671 / 0.0739 |
| `retrieval` 最后一步 / 最后50步均值 | 未测（A 无此辅助损失） | 2.3557 / 4.5671 | 2.6159 / **4.5006** |

- C 将 B 中异常偏高的 audio 共享投影梯度（最后50步 0.942）压回 0.159，接近 A 的量级；text/video 梯度保持相近。
- C 的检索辅助损失最后一步略高、最后50步均值略低；差异很小，不能单独解释主指标变化。

### 1.5 未来预测匹配与真实观测描述误差（相同验证集/校准协议）

下游流程复用 V15/V16 流程：同一 EPIC 验证集，V12 适配器/校准、V13 未来头与 `v13_future` 评价协议；以下为 validation 结果，不使用 1064–1079 参与调参。

| 指标 | A | B | C |
|---|---:|---:|---:|
| media future centered pairwise / Top-1 | 51.50% / 4/80 | **59.16% / 8/80** | 51.06% / 4/80 |
| media future raw pairwise / Top-1 | 50.02% / 7/80 | 55.88% / 9/80 | 50.18% / 5/80 |
| media future latent decision | false | false | false |
| media future audio MSE / copy baseline | 0.019286 / 0.017473 | 0.017495 / 0.017473 | 0.018935 / 0.017473 |
| media future video MSE / copy baseline | 0.009708 / 0.010659 | 0.010691 / 0.010659 | **0.009643** / 0.010659 |
| speech future centered pairwise / Top-1 | 53.65% / 34/192 | **67.08% / 62/192** | 60.73% / 55/192 |
| speech future raw pairwise / Top-1 | 50.00% / 32/192 | 50.31% / 32/192 | 50.10% / 32/192 |
| speech future latent decision | false | false | false |
| speech future audio MSE / copy baseline | 0.023743 / 0.028044 | 0.022470 / 0.028044 | 0.022606 / 0.028044 |
| speech future video MSE / copy baseline | 5.979e-5 / 6.120e-5 | 5.966e-5 / 6.120e-5 | 5.969e-5 / 6.120e-5 |

解读：

- 内部验证的未来匹配：C 的 media/speech 均**低于 B**，高于 A 但未达到 B；media future 基本回到 A 水平；`latent` 决策仍全部为 false。
- 真实观测描述量：C 的 **media video MSE（0.009643）优于 copy baseline（0.010659）且优于 A/B**；media audio MSE 仍略高于 copy（0.018935 vs 0.017473），但比 A/B 更接近 copy。speech audio/video MSE 都低于 copy，且 audio 比 A 改善（0.02374 → 0.02261），与 B 接近。
- 因此 target recovery 对**观测描述误差有局部改善**，但没有转化为内部 future 成对匹配的全面提升。

### 1.6 事件、独立复核与多任务分项

| 检查 | A | B | C |
|---|---|---|---|
| media events semantic | false | **true** | false |
| media events validation selected / completed | 0.5149 / 0.5164 | 0.5177 / 0.5180 | 0.5137 / 0.5155 |
| text events semantic | false | false | **true** |
| text events validation selected / completed | 0.4556 / 0.5142 | 0.4869 / 0.5137 | 0.4880 / 0.5167 |
| holdout future balanced centered Top-1 | 98/192 | 52/192 | **106/192** |
| holdout future V13 centered Top-1 | 33/192 | 41/192 | **53/192** |
| holdout confirm V13 = no_video = no_jepa | 113/192 | 113/192 | 113/192 |
| holdout confirm paired vs V12 | 14/0/2, p=1.2e-4 | 15/0/1, p=6.1e-5 | 15/0/1, p=6.1e-5 |
| speech linear selected raw_jitter | 90/192（accepted=false） | 90/192（accepted=true） | 90/192（accepted=true） |
| phonetic_guard choice / accepted | audio45 / false | audio45 / true | audio45 / true |
| phonetic_guard keep_video | false | false | false |

- **事件：C 使 text events 通过完整语义门（A/B 均失败），但 media events 反而从 B 的通过变为失败**；这是明显的任务分项权衡，不能只取单一事件指标。
- **独立 1064–1079 复核（仅报告，不用于调参）**：三组选中的 `audio45` 都是纯声学头，`V13 = no_video = no_jepa = 113/192`，JEPA/视频没有正贡献；C 的 V12 基线更低（60 vs B 59、A 67），相对 V12 的配对提升为 15 胜 0 负 1 平（+27.6pp，p=6.1e-5）。
- **独立 future 复核**：C 的 balanced centered 106/192、V13 53/192，优于 B（52/41）和 A（98/33）；但 V13 头仍低于同世界 balanced/error 校准基线（106/85）；这提示 target recovery 对跨演员未来特征有正向作用，但仍不足以替代校准基线。
- 语音头仍由 `raw_jitter` / 纯声学 `audio45` 选中，融合头被 `--guard-video` 拒绝；没有发现 JEPA 特征在语音六选一上的正贡献。

### 1.7 峰值显存与训练耗时

| 指标 | A | B | C |
|---|---:|---:|---:|
| steps / replays | 790 / 0 | 790 / 76 | 790 / 76 |
| 耗时 | 378.10 s | 357.44 s | **355.78 s** |
| 峰值 allocated | 5.5713 GiB | 5.5730 GiB | 5.5730 GiB |
| 峰值 reserved | 5.7402 GiB | 5.7422 GiB | 5.7422 GiB |
| 完成后空闲 | 1.0760 GiB | 1.0759 GiB | 0.9523 GiB |
| 最小逐步空闲 | 1066.5 MiB | 1101.8 MiB | 860.8 MiB |
| 非有限 loss / 跳步 | 0 / 0 | 0 / 0 | 0 / 0 |

4 步 probe 通过：online 560,344,252 / target 70,256,928，最小逐步空闲 889.2 MiB（≥512 MiB），无跳步、无非有限。正式训练峰值显存与 B 相同，耗时略短；最小逐步空闲低于 A/B，但无 OOM。

## 2. 目标判断

按用户给定门槛：

> 同时优于上一轮 V16 candidate 的 `audio=0.0335213, video=0.0211257`，并分析是否超过 control。

- audio：`0.0311875 < 0.0335213` → **优于 B**；但 `0.0311875 > 0.0310158` → **未超过 A**。
- video：`0.0211286 > 0.0211257` → **未优于 B**（且 `> 0.0194080`，未超过 A）。
- 因此 **“同时优于 B 的 audio 和 video”不成立，未取得主指标晋级**。
- 不能因为 `predicted_total` 改善、audio 秩恢复、text events 过门或 holdout future 提升而宣布整体智能提高；这些是分项收益，且伴随 media events 退步、内部 future 匹配低于 B、video 观测误差未改善。
- 不替换现有部署模型；本轮仅完成研究对照。

## 3. 修改与可复现性

### 3.1 代码改动

新增独立脚本 `scripts/v16_target_recovery.py`（不修改原 `scripts/v16_world.py`）。相对 `v16_world.py` 的唯一逻辑差异位于 `apply(cfg, recipe)` 之后：

```python
apply(cfg, recipe)
cfg["model"]["unified_fusion_weights"] = {
    "text": 0.2,
    "audio": 0.2,
    "video": 0.6,
}
if cfg["loss"]["modality_weights"] != {
    "text": 1.0,
    "audio": 1.0,
    "video": 1.0,
}:
    raise ValueError("target recovery requires unchanged modality loss weights")
```

实际 config 已核对：`unified_fusion_weights={'text':0.2,'audio':0.2,'video':0.6}`，`loss.modality_weights={'text':1.0,'audio':1.0,'video':1.0}`。搜索/验收/模型结构均未修改。

### 3.2 配方与输入核对

- 复用配方 `runs/v16_20261220_141444/search/recipe.json`，内容与要求一致：
  `memory=0, iterations=0, active_rank=4, skip=1.0, mask=0.6, geometry=0.08, retrieval=0.1, replay=0.12, text/audio/video=1.0, lr=8e-05, cross=0.0`。
- 教师缓存、manifest、tokenizer 哈希与上一轮 B `candidate/metrics.json` 完全一致：
  - teacher（onsets.pt）：`44f691dbc762d1a55899bebf2997e91595af8687afde243e5096c6e872b911f7`
  - manifest：`b02b4457febacc0b2409dec15ac1ea2530088c1945d964bc889c47ee94cf8cd1`
  - tokenizer：`ca55c2bda4c46aca8ccc66474f2a046673376ae8ab2b95edc8dfd8b1306cf41e`
- 原始 teacher 文件 SHA-256：`33a741dde2a18a39b67ae7b5b666fec83960ba69ca7545d7d6ed9ff3fc961d24`
- Qwen2.5-0.5B-Instruct：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
- 数据：`data/real/stage26_trainval.jsonl`（421 train + 80 validation），无模拟数据、无划分修改。

### 3.3 本轮权重与数据哈希

| 文件 | SHA-256 |
|---|---|
| C `candidate/model.pt` | `ac3f4fa59bd7587d45e6239e2349147910dc11170b720c8ead52b59cd6ef3499` |
| B `candidate/model.pt`（上一轮） | `0e39b56691cf67c3513b4ba1f0b0fafa285f90af044b3910ae23b79ea72ca956` |
| A `control/model.pt`（上一轮） | `6fa416e39812e6c6431d363ad3817eaebbddfc6ed7fbdb9d95529fe36602d72c` |

完整哈希清单见本轮目录 `SHA256SUMS.txt`。

### 3.4 训练命令

```bash
export PATH=/home/promissory/miniconda3/envs/tav-jepa-c/bin:$PATH
export PYTHONPATH=src:scripts:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OLD=runs/v16_20261220_141444
OUT=runs/v16_1_target_20261220_212411
VIDEO_CACHE=/home/promissory/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt

python scripts/v16_target_recovery.py --manifest data/real/stage26_trainval.jsonl \
  --teacher-cache "$OLD/onsets.pt" --video-cache "$VIDEO_CACHE" \
  --recipe "$OLD/search/recipe.json" --steps 4 --seed 42 --max-vram-gib 7.2 \
  --no-save --out "$OUT/probe"

python scripts/v16_target_recovery.py --manifest data/real/stage26_trainval.jsonl \
  --teacher-cache "$OLD/onsets.pt" --video-cache "$VIDEO_CACHE" \
  --recipe "$OLD/search/recipe.json" --steps 790 --seed 42 --max-vram-gib 7.2 \
  --validate --out "$OUT/candidate"
```

下游评估命令完整保存在 `downstream/downstream.log`；使用了相同标签文件、相同 V12 校准协议、相同 V13 头流程和相同 `--guard-video` 规则。

## 4. 本轮产物与未测项

本轮目录 `runs/v16_1_target_20261220_212411/` 保留：

- `probe/`（4 步探测 config/metrics/逐步日志）
- `candidate/model.pt`、`metrics.json`、`config.json`、`diagnostics/`、`train_steps.jsonl`
- `train_stdout.log`、`probe_stdout.log`、`recipe.json`
- `downstream/candidate/`（缓存/race/校准/V13/事件/未来/语音/预算验证谱/独立复核）
- `analysis/three_arm_comparison.json`、`three_arm_comparison.csv`、A/B/C 验证谱文件
- `SHA256SUMS.txt`、`reproduce.sh`
- GitHub 上传压缩包：`reports/v16_1/HADES_V16_1_target_recovery_20261220_212411.zip`（仅代码/配置/指标/日志/评估结果/报告/复现命令，不含权重、媒体与缓存）

未测/不适用：

- `A_control` 的检索辅助损失：A 配方无该辅助损失，标为未测/不适用，未用 0 代替。
- 九项 `release_guard` 完整分数卡：未测齐，未伪造、未插值、未用代理分替代；不执行发布替换。
- 未改变/删除任何 V14、V15、V16 或 V16.1 旧权重、媒体、缓存、日志。

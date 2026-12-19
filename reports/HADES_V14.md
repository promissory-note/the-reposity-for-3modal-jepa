# HADES V14（路线 B）560.3M online 主干扩展研究报告

- 日期：2026-12-18
- 基线：`research/hades-v13` @ `1408f98e11a9502c81ba18009197e09e156bb9e3`
- 本次仅上传本研究报告；代码改动、训练目录、缓存、日志与权重均保留在本地，**未上传任何权重**（失败的、未过门槛的和 2.4GB 的 pilot 世界权重均未上传）。

## 1. 目标与实现

目标：沿用 V13“冻结主干 + 紧凑读取头”的思路，走路线 B，把 online 主干从 V9-A 的 13.79M 扩展到此前确定的 560.3M 方案，并验证真实 EPIC 三模态、纯文字、CREMA 语音、未来预测和独立新演员复核能否端到端跑通。

主要改动（本地 V14 工作树）：

1. 新增 `configs/hades_v14_560m.yaml`：`d_model=1024, d_shared=1024, d_private=512, attention_heads=16, dim_feedforward=2128, predictor_layers=9, time_encoding_bands=512`，`AdamW8bit` + bf16 + 梯度检查点 + `hades.teacher_dim=192`；online **560,344,252**，EMA **70,256,928**，总权重 **630,601,180**。
2. 新增 `scripts/v14_train_world.py`：真实 EPIC 数据直接训练 JepaCore；由于磁盘紧张，只保存最终 weights-only `model.pt`，不写多 GB 优化器 checkpoint，但保留逐 step 日志、metrics 和 validation。
3. 把 V12/V13 的固定维度改为动态：
   - `Recovery` 支持 `arch={d_shared,d_private,d_model,hidden,teacher_dim}`，旧 V12 权重默认 192/96/64 兼容；
   - 560M 的九层 predictor 不套用 V9-A 四层私有 exchange 压缩（`compression=none`），缓存记录 `budget_limit=563,344,252`；
   - V13 `EventReader/FutureReader/PrefixHead/design` 支持动态 `d_model/d_shared`；未来头对 1024 维 latent 增加线性投影；语音前缀头按 `d_shared` 动态池化；
   - V12 cache/train/calibrate/transcript 与 V13 events/future/speech/phonetic/confirm/holdout/future_check/predict 均改为读取 `arch`/`budget_limit`；holdout/future_check/predict 增加 GPU 设备选项。
4. 新增 `tests/test_v14.py`；核心测试 285 passed / 8 skipped，V12+V13 回归 31 passed，V14 4 passed。

## 2. 关键显存结论：accum16 不可行，accum1 才跑通

- 之前仅用“每个微批都做一次 optimizer step”的 3 步探测，得到 560.3M + AdamW8bit + `expandable_segments` 峰值 5.75GiB、整卡空闲约 1.06GiB；**该探测低估了真实梯度累积的内存**。
- 真实训练使用 `gradient_accumulation_steps=16` 时：梯度跨 16 个微批常驻，第 2 步峰值 allocated 6.886GiB、reserved 约 6.80GiB，整卡空闲仅 0.02GiB，第 8 步 OOM。
- 改为 `gradient_accumulation_steps=1`（有效 batch 从 16 变 1）后成功：
  - seed 42，640 optimizer steps / 640 个样本（约 1.5 epoch），耗时 272.4s；
  - 峰值 allocated 5.5713GiB，峰值 reserved **5.7168GiB**，完成后整卡空闲 **1.0989GiB**；
  - 无 OOM、无非有限 loss、无跳过步；
  - 复用本地 Qwen2.5-0.5B-Instruct 教师缓存（192 维，`teacher_sha256=33a741dd...`）。
- 世界模型 `model.pt`（2.4GB，SHA-256 `9506bacbb0747e7a6fa7d187c546c3e1363bb06cb36f594b8f5d986992b569b5`）仅保留本地，未上传。

## 3. 缓存、适配器与 V13 头结果

用 V14 560M 世界重建 V12 格式缓存（`arch=1024/512/1024`，预算上限 563,344,252）：

- text cache 23MB（13s）；media cache 78MB（1m24s，启用只读 `stage26_video_windows.pt`，保留真实 EPIC 标注和音频）；speech cache 57MB（40s，456 个 CREMA 片段）。
- V12 Recovery race（8 epochs，meta 2）：media 选 `no_teacher`，text 选 `full`，speech 选 `no_teacher`；三者 `eligible_for_trial=false`。media/text 的 error/balanced 校准 `accepted=false`；speech 的 error/balanced 校准 `accepted=true`，并重建 temporal。

### 3.1 真实 EPIC 事件

| 路径 | 选中/seed | guard 选中 | validation 选中 | validation 视觉 / 声音 | 完整事件基线 | 同人错位 | 语义决策 |
|---|---|---|---:|---:|---:|---:|---:|---|
| media | r8 / 42 | 53.03% | 51.57% | 50.08% / 53.05% | 51.42% | 51.81% | **false**（wins=2，双路/完整事件门槛未过） |
| text | loop / 42 | 50.27% | 46.00% | 47.36% / 44.64% | 52.22% | 44.34% | **false**（wins=0，多数/完整事件/双路门槛未过） |

- media 三 seed validation 均值：r2 52.06%、r8 51.74%、loop 51.73%、no_rank_loss 51.80%、completed 51.52%。
- text 三 seed validation 均值：r2 45.69%、r8 46.04%、loop 45.80%、no_rank_loss 51.25%、completed 51.65%；被选中的 loop 明显低于 no_rank_loss 和完整事件基线（退化）。

### 3.2 四步未来预测

- **media**：`one_step/46`，`decision.latent=false`，`delta.audio=false, delta.video=false`，wins=0；validation 中心化成对胜率 **53.58%**（7/80），原始 49.97%（5/80），余弦误差 0.00566，有效秩 4.54；guard 中心化 41.78% 低于 V12 原始 56.45%；V12 两个校准在 media 均未被接受。
- **speech**：`r8/45`，`decision.latent=true`，`delta={audio:false, video:true}`，wins=3；validation 中心化成对胜率 **62.29%**（48/192），原始 50.00%（32/192），余弦误差 0.00454，有效秩 5.98；guard 中心化 62.08% > V12 原始 50.42%。三 seed validation 中心化均值：r8 62.85%、sum 62.33%、one_step 61.77%、no_rank 52.64%（排序损失仍明显有用）。
- 训练均值误差：media 0.005493，speech 0.004560。

### 3.3 语音

- linear：`raw_jitter`，`accepted=true`，wins=4/4，guard 25/48 vs V12 时间头 18/48；validation 90/192，V12 时间头 77/192；反转 21/192。
- phonetic：`fusion42`，`accepted=true`，wins=4/4，head items 28,454；guard 26/48 vs 18/48；validation fusion42 121/192，fusion46 123/192，V12 77/192；反转 50/192。

### 3.4 独立新演员复核（CREMA-D 1064–1079，192 片段）

- **confirm**：V12 时间头 54/192，linear **90/192**，V13 架构头（V14 世界）**113/192（58.85%）**；去 JEPA 视频 115/192、去 JEPA 音频 115/192、去全部 JEPA 115/192；反转 57/192；相对 V12 时间头 16 胜/0 负/0 平，p=3.05e-5，+30.73pp。
- **future_confirm**：V13 架构头中心化 **51/192（57.29%）**，高于 V12 原始 36/192（47.92%，p=0.00739）；但显著低于 V14 世界重新拟合的 V12 校准基线：balanced **90/192（75.42%）**、error **83/192（72.50%）**（相对 balanced -18.13pp，p=6.10e-5；相对 error -15.21pp，p=0.000977）。
- 单片段示例 `1048_DFA_ANG_XX.flv` 判为 `"Don't forget a jacket"`（DFA）。

## 4. 为什么 V14 效果不好

1. **世界模型严重欠训练**：只跑了 640 个样本（约 1.5 epoch），目标配置为 30 epochs / 7500 步；560M 容量在 421 个训练窗口上远未收敛。磁盘只剩约 9.9GB，无法保存多份 2.4GB 权重+优化器 checkpoint，因此没有中途选型、早停和多种子。
2. **被迫 accum1，优化噪声大**：accum16 因显存 OOM 不可用；改成有效 batch=1 后，在相同样本数下参数更新次数放大 16 倍、梯度噪声大。原 lr/warmup 是按 accum16 设计的，直接套用并不合适。
3. **1024 维表征塌缩**：validation 中 1024 维 shared 有效秩仅 **14.38**（占宽度约 1.4%），512 维 private 有效秩 **20.06**；context shared/private 平均 pair cosine 分别约 +0.018 / -0.012。参数量虽大，但真正被激活的方向很少，事件头只能看到低秩、区分度不足的世界特征。
4. **低秩预测让校准基线显得特别强**：未来预测偏向均值附近，余弦误差很低（media 0.00566、speech 0.00454），但中心化匹配能力有限；V14 新世界的 balanced/error 校准在独立集达到 90/83（192），远高于 V13 架构头的 51。这不是 V13 头单独变差，而是新世界的低秩结构让校准基线更容易利用均值/线性残差。
5. **V13 头容量/超参未按 1024 维重设计**：`EventReader/FutureReader` 的隐藏宽度仍为 64，事件向量仍为 96×2，未来头只是加了一个 64→1024 线性投影；V13 的结构、lr、epochs、正则原本为 V9-A 的 192/96 维冻结世界调好，直接迁移到 1024 维低秩世界并不匹配。
6. **模型/评测口径不同且仍为 pilot**：V13 官方是 13.79M V9-A 固定世界上的结果；V14 是新世界、新 adapter、新校准、新中心统计，且仅 640 步/单种子，不能直接对比。语音独立复核 113/192 接近 V13 官方 115/192，linear 同为 90/192；主要差距集中在 EPIC 事件、未来匹配和相对新世界校准基线的表现。
7. **阶段裁剪**：QA 科学选择题（V11/V8 科学索引/原生 patch 绑定 192 维 V9-A，需重拟合）、V12 stream/repeat/blackout、CSQA 和 560M 多种子/长训均未执行，也放大了与完整 V13 的差距。

## 5. 改进建议（下一步）

- 先解决训练时长与存储：只保留 weights-only 周期快照或降低模型规模，让有效 batch 可以恢复到 accum≥4/16；监控有效秩、塌缩和验证曲线。
- 在更长训练/多随机种子下重新评估 560M 世界；若仍低秩，应调整 lr/warmup、dropout/weight decay、EMA、对比/排序/教师正则或考虑更小宽度。
- 按 1024 维世界重新设计 V13 事件/未来头的隐藏宽度、事件维度与训练轮数；所有选型只用 search/guard，最后一次性审计 validation，新演员复核仅作最终报告。
- QA 科学栈需重新拟合 V11 原生语义 patch/索引后才能接入 V14；在此之前不报告 V14 QA 成绩。
- 磁盘与显存均满足后，再做多种子消融、完整独立验证和正式 weights-only 发布；本次仅完成路线 B 的端到端工程验证和 pilot 结果，不代表成熟模型质量。

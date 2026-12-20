# HADES V15 完整训练与验证总结

- 代码分支/工作树：`research/hades-v15`（从 `research/hades-v14` 分出，代码、配置、测试、报告与指标已提交至 `research/hades-v15`；2.5GB 世界权重、原始媒体、Qwen、缓存、held/labels/new_clips 未上传（仅本地保留））。
- 世界模型目录：`runs/v15_world_20261220_095019/`（仅 weights-only `model.pt`，2.5GB；SHA-256 `0e26d6cbda005d85439a1e72b8333e997cb2e911da53511ae4be7ad4e983b793`）。
- 下游运行目录：`runs/v15_20261220_111359/`（全部缓存、适配器/头、报告、独立验证、日志保留）。
- 关键资源配置：EPIC 原始媒体通过只读软链接挂载；教师缓存复用 V12 备份 `media/teacher.pt`（SHA-256 `33a741dd...`，manifest 匹配）；Qwen2.5-0.5B-Instruct 恢复到仓库外 `JEPA_Assets/V15/qwen2.5-0.5b-instruct`（`model.safetensors` SHA-256 `fdf756fa...` 匹配）；CREMA-D 456 个训练/保留片段重新下载并全部校验通过。

## 1. 模型与配置

- 架构：`d_model=1024, d_shared=1024, d_private=512, attention_heads=16, time_encoding_bands=512`；encoder 4 层 × FF4096；fusion 3 层 × FF2048；predictor 6 层 × FF1408；ResNet 式 `residual_target=true`、`zero_init_predictor_output=true`、predictor 梯度检查点、`gradient_accumulation_steps=16`、`freeze_predictor_steps=160`。
- 参数：**online 483,811,068 + EMA 170,028,864 = 总参数 653,839,932**。
- 参数分布：encoders 161.35M（24.7% 总权重）、fusion 37.82M、shared predictor 68.79M、private predictors 206.37M、target/EMA 170.03M、projections 8.68M、semantic/observations/tensor_reader 约 0.8M。
- 单元/回归测试：核心 `293 passed, 8 skipped`（含 V15 4 项）；V15 检查覆盖参数计数、零初始化/残差、checkpoint 梯度等价、冻结/解冻切换。

## 2. 世界主干训练结果

- 运行：790 optimizer steps（≈30 epochs，790×16=12,640 微批 / 421 训练窗口），seed 42，AdamW8bit，predictor 在第 161 步解冻（前 160 步冻结 predictor）。
- 显存：峰值 allocated **6.083 GiB**，峰值 reserved **6.1426 GiB**，完成后整卡空闲 **0.6517 GiB**；无 OOM、非有限 loss=0、跳过步=0。注意：2 步冒烟空闲 1.1GiB，但长时间训练后 reserved 继续增长到 6.14GiB，实际正式训练余量已低于 1GiB。
- 耗时：训练循环 **4891.24s（81.5 分钟）**；含最终验证/权重保存总耗时约 82 分钟。
- 最终 validation：`loss_total=0.54258`，`predicted_total=0.11535`，`persistence_unified=0.54080`，`random_unified=1.00126`；context shared/private 有效秩 **8.43 / 13.56**（比 V14 的 14.38 / 20.06 更低，1024 维表征仍然严重低秩）；平均 pair cosine 约 +0.0154 / -0.0072。

## 3. 缓存与 V12 Recovery 适配器

- 缓存均以 V15 新世界重建（`arch=1024/512/1024`，`budget_limit=486,811,068`，`compression=none`）：
  - text 23MB（约 13s）；media 79MB（约 1.5min，使用只读视频缓存 + 真实 EPIC 标注/音频）；speech 60MB（约 48s，456 个 CREMA 片段 + 本地 Qwen proto）。
- V12 race（8 epochs，meta 2，seed 42）：media 选 `slow`、text 选 `no_mask`、speech 选 `diag`；三者 `eligible_for_trial=false`（简单/冻结/均值等决策部分通过，未通过完整 gate）。
- 校准：media error/balanced 均 `accepted=true`；text 均 `accepted=false`；speech 均 `accepted=true`。speech temporal validation：mean 31.77%、audio 41.67%、video 20.83%、time 30.73%（反转时间 19.79%），总标量 485,977,477，低于预算上限。

## 4. V13 读取头结果（真实 EPIC / V15 世界）

### 4.1 事件

- **media events（唯一通过全套语义门槛）**：`single/45`，`semantic=true`，`wins=2`；6 项 checks 全部 true（含 `both_sources=true`）。guard：选中 54.23%（视觉 52.32%/声音 56.13%），完整事件 54.08%，错位 52.97%；validation：选中 **53.56%**（视觉 52.89%/声音 54.24%），完整事件 51.64%，错位 49.43%。三 seed validation 均值：single 53.50%、r8 53.34%、loop 53.31%、r2 53.02%、completed 51.82%。**V15 首次让真实 EPIC 三模态事件通过全部门槛。**
- **text events（失败）**：`r8/46`，`semantic=false`，wins=2；validation 49.37%（视觉 46.59%/声音 52.14%），低于完整事件 51.60% 和 onset 均值；checks `beats_completed=false, uses_history=false, both_sources=false`；三 seed 均值 r8 50.69%、no_rank_loss 51.84%、completed 51.69%。

### 4.2 未来预测

- **media future（latent 未通过）**：`no_rank/46`，`decision={latent:false, delta:{audio:false,video:false}}`，wins=1；validation 中心化成对 **64.43%**（Top-1 15/80），原始 61.94%（12/80），误差 0.10363，有效秩仅 **1.43**，训练均值误差 **0.70341**（高，说明退化到接近均值）；guard 中心化 58.48%，baseline guard 57.91%；V12 校准在本世界 accepted=true，validation 中心化 64.83%（15/80）。
- **speech future（部分通过）**：`no_rank/45`，`decision={latent:true, delta:{audio:false,video:true}}`，wins=4；validation 中心化 **65.52%**（64/192），原始 66.04%（63/192），误差 0.02686，有效秩 **1.13**，训练均值误差 **0.40826**（高）；guard 中心化 81.67%（24/48）；V12 校准 accepted=true，validation 中心化 75.10%（80/192），高于 V13 头；V13 baseline validation 中心化 69.90%（66/192）。三 seed 均值 simple 66.28%、no_rank 66.18%、one_step 65.87%、r8 65.69%、r2 64.76%。

### 4.3 语音

- linear：`raw_jitter` accepted=true，wins=4/4，guard 25/48 vs V12 时间头 16/48；validation 选中 90/192，V12 59/192，反转 21/192；总标量 485,849,221。
- phonetic：`fusion42` accepted=true，wins=3/4，guard 27/48 vs 16/48；validation fusion42 **107/192**（V14 为 122/192；V15 世界下 JEPA 融合反而低于 audio-only 123/192），反转 61/192；总标量 485,858,475，头 28,454 标量。

## 5. 独立新演员复核（CREMA-D 1064–1079，192 片段）

- **confirm**：V12 时间头 32/192，linear **90/192**，V13 架构头 **71/192（36.98%）**，no_video **119/192**，no_jepa_audio 74/192，no_jepa **117/192**，reversed 40/192。配对检验相对 V12 时间头 15 胜/0 负/1 平，p=6.10e-5，+20.31pp；但去掉 JEPA 特征（no_video/no_jepa）后大幅提升（119/117），说明 **V15 世界特征在语音头中带来了负迁移**，主要识别信号仍来自原始 800ms 频谱；与 V14（113/192）和 V13 官方（115/192）差距明显。
- **future_confirm**：V13 架构头中心化 **32/192（50.05%）**、原始 32/192、误差 0.07675、有效秩 1.91；V12 原始 35/192（51.56%）；V15 校准 balanced/error 38/192（56.15%）。V13 相对 V12 原始 1 胜/3 负/12 平（p=0.625，差值 -1.51pp），相对 balanced 1 胜/9 负/6 平（p=0.0215，-6.09pp），**不优于基线与校准**。
- 单片段示例 `1048_DFA_ANG_XX.flv` 判为 `"That is exactly what happened"`（TIE logit 2.23）。

## 6. 结论、失败、退化与跳过

- **成功**：
  - V15 653.84M 总参数世界训练完整跑完 30 epochs（790 步），无 OOM/非有限 loss；accum16 + predictor checkpointing + staged unfreeze 工程上可行；
  - 真实 EPIC media events 首次通过全部语义门槛（validation 53.56%，双路/历史/完整事件/错位均通过）；
  - media/speech 校准 accepted=true；speech linear / phonetic 头 gate accepted=true；独立 confirm V13 头相对 V12 时间头显著提升（+20.31pp），linear 保持 90/192。
- **失败/未过门槛**：
  - V15 世界表征仍严重低秩（shared rank 8.43/1024、private 13.56/512），训练到 30 epochs 未解决塌缩，rank 比 V14 pilot 更低；
  - text events `semantic=false`（低于完整事件基线，历史与双路门未过）；
  - media future `latent=false`、delta 全 false，有效秩 1.43；speech future latent/video delta 通过但音频 delta 拒绝，且验证 65.52% 低于 V12 校准 75.10%；
  - 独立 confirm 的 V13 语音头 71/192，远低于 no_video 119 和 no_jepa 117：**JEPA 特征非但未帮忙，反而负迁移**；
  - 独立 future V13 50.05%，低于 V12 原始 51.56% 和 balanced 56.15%，中心化有效秩低（1.13–1.91），预测趋近均值。
- **退化**：
  - 相对 V14，V15 语音独立 confirm 从 113/192 降至 71/192，future_confirm 从 51/192（57.29%）降至 32/192（50.05%）；
  - V15 正式训练峰值显存 6.1426GiB，完成后整卡空闲 0.6517GiB，低于 1GiB 安全目标（虽然冒烟 2 步曾显示 1.1055GiB）；长时间训练/验证实际余量偏紧；
  - V15 参数从 V14 的 predictor 重分布到 encoder 没有解决低秩，反而 media future/speech future 预测有效秩更低。
- **跳过/未完成**：
  - QA/科学选择题（`v13_reason`）：旧 V10 `runs/v8` 语料与 CSQA 文件已被清理，且 V11 原生科学 patch/index 绑定 192 维 V9-A 世界，需重新拟合；本次未执行，无 V15 QA 结果；
  - 未跑 V12 stream/repeat/blackout（本次 V13 头所需 race/calibration/temporal 已完成）；
  - V15 代码、配置、测试、报告与指标已推送至 GitHub `research/hades-v15`；2.5GB 世界权重、原始媒体、Qwen、缓存及下游大产物（held/labels/new_clips）仅本地保留，未上传。
- **复现方向**：V15 证明了 accumulator16+checkpointing 与事件头过门可行，但 653M 世界仍低秩、语音/未来头依赖的 JEPA 特征负迁移；下一步应优先降低模型宽度/改训练目标与正则（而非继续加参数）、在 V15/V14 之外加入小模型对照和多种子，并用独立集审计，避免验证集调参。

## 7. 保留产物

- V15 世界：`runs/v15_world_20261220_095019/`（model.pt、metrics.json、config.json、diagnostics、训练日志）。
- V15 下游：`runs/v15_20261220_111359/`（text/media/speech 的 cache.gz、race、calibration、temporal；`v13/{media,text,speech}` 头；`release/` 小权重；`held.pt`、`centers.json`、`example.json`、`confirm.json`、`future_confirm.json`、`new_clips/`、`labels.pt` 及全部日志）；`model_structure.json/.md`。
- V14、V13、V12（若仍存在）及 V15 冒烟目录均原样保留；原始媒体/教师 Qwen/缓存未删除。

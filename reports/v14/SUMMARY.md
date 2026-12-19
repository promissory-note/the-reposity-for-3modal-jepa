# HADES V14 Route B 总结：560.3M online 主干扩展

- 分支/工作树：`research/hades-v14`（从 `research/hades-v13` @ `1408f98e112a` 分出；工作树独立，未改动 V12/V13）。
- 训练世界目录：`runs/v14_world_20261218_233733/`（仅保存最终 weights-only `model.pt`，2.4GB；日志/metrics/config 全部保留）。
- 下游 V14 运行目录：`runs/v14_20261218_234255/`（全部缓存、校准、V13 头、独立验证、日志保留；约 262MB）。
- 本报告对应代码、配置、测试、报告、指标/日志、模型参数统计与通过验证的小型权重已上传至 `research/hades-v14`；2.4GB 主干权重、原始媒体、Qwen 教师、大型缓存、标签与 held 特征未上传（均保留本地）；未覆盖旧权重；未根据验证集调参。

## 1. 实现内容（路线 B）

1. **新增 560.3M 主干配置与训练入口**
   - `configs/hades_v14_560m.yaml`：`d_model=1024, d_shared=1024, d_private=512, attention_heads=16, dim_feedforward=2128, predictor_layers=9, time_encoding_bands=512`；`AdamW8bit`、bf16、梯度检查点；`hades.teacher_dim=192`。
   - `scripts/v14_train_world.py`：真实 EPIC 数据直接训练 JepaCore；因磁盘仅约 9.9GB，只保存最终 weights-only `model.pt`（不写多 GB optimizer checkpoints），保留每步日志、metrics 和 validation。
   - 参数：**online 560,344,252 + EMA 70,256,928 = 630,601,180**（与既定 online 560.3M 方案一致）。
2. **把 V12/V13 维度硬编码改为动态**
   - `Recovery` 支持 `arch={d_shared,d_private,d_model,hidden,teacher_dim}`，动态 `mu/scale/shared/unique/lift/private/teacher`，恢复旧 V12 权重时默认 192/96/64 不变；
   - `exchange.py` 增加 `can_compress_private/optional_compress_private`：560M 九层主干不套用 V9-A 四层私有压缩（`compression=none`），cache 记录 `arch` 与 `budget_limit=563,344,252`；
   - V13 `EventReader/FutureReader/PrefixHead/design` 支持动态 `d_model`/`d_shared`：未来头增加 1024 维 latent 投影（`latent_head`），语音前缀头按 `d_shared` 动态池化；V13 事件标签仍保持 96 维×2。
   - 更新 `v12_cache/train/calibrate/transcript`、`v13_events/future/speech/phonetic/confirm/future_check/holdout/predict/forecast` 以读取 `arch`/`budget_limit`/动态维度；新增 `--device`（holdout/future_check/predict）和 `--release/--head`（future_check）便于 GPU 独立复核。
   - 新增 `tests/test_v14.py`；原有核心测试 285 passed / 8 skipped，V12+V13 回归测试 31 passed，V14 新测试 4 passed。

## 2. 显存关键修正（重要）

- 此前 3 步探测（每个微批都做一次 optimizer step）预计 560.3M 在 AdamW8bit + `expandable_segments` 下峰值 5.75GiB、空闲 1.06GiB。
- **真实训练使用 `gradient_accumulation_steps=16` 时失败**：梯度需跨 16 个微批常驻，实测第 2 步峰值 allocated **6.886GiB**、reserved **约 6.80GiB**、整卡空闲仅 **0.02GiB**，第 8 步 OOM（`runs/v14_world_20261218_233513` 试跑，失败日志保留）。
- 因此 V14 世界训练改为 **`gradient_accumulation_steps=1`**（每个样本更新一次，total samples 相同于 40×16=640 个窗口；有效 batch=1，需在结论中注明与原 accum16 不同），实测：
  - 640 optimizer steps（640 微批/样本，约 1.5 个 epoch），seed 42，带 V12 本地 Qwen teacher cache；
  - 峰值 reserved **5.7168GiB**，峰值 allocated **5.5713GiB**，完成后整卡空闲 **1.0989GiB**；
  - 训练耗时 **272.4s**，无 OOM、无非有限 loss、无跳过步；
  - final validation：`loss_total=1.01553`，`predicted_total=0.006513`，`persistence_unified=0.80742`，`random_unified=1.00274`；context shared/private effective rank **14.38 / 20.06**（仅 640 个样本的 pilot，未宣称收敛或质量提升）。
  - `model.pt` SHA-256：`9506bacbb0747e7a6fa7d187c546c3e1363bb06cb36f594b8f5d986992b569b5`。
- 这是路线 B 的核心硬件结论：**560.3M + accum16 在 8GB 上不可行；必须 accum1（或减模型/优化器/梯度方案）才能留出约 1GiB 空闲。**

## 3. V14 缓存与 V13 架构读取头（真实 EPIC / CREMA）

以 V14 560M 世界重新构建 V12 格式缓存（`arch` 1024/512/1024，`budget_limit=563,344,252`，teacher 复用本地 Qwen 缓存）：
- text cache `23MB`（13s），media cache `78MB`（1m24s，启用只读 `stage26_video_windows.pt` 并保留真实 EPIC 标注/音频），speech cache `57MB`（40s，456 个 CREMA 片段）。
- V12 Recovery race 8 epochs/meta2：media 最佳 `no_teacher`，text 最佳 `full`，speech 最佳 `no_teacher`；全部 eligible_for_trial=false；adapter 动态 arch 成功恢复并计入预算。
- 校准：media/text error+balanced 均 `accepted=false`；speech error+balanced 均 `accepted=true`；speech temporal 重建成功（adapter_sha 绑定正确）。

### 3.1 真实 EPIC 事件（V13 头）

- **media events**：`r8/42`，`semantic=false`，wins=2；guard 选中 53.03%（视觉 50.42%/声音 55.65%），validation 选中 **51.57%**（视觉 50.08%/声音 53.05%），完整事件 51.42%，错位 51.81%；`beats_completed=false, both_sources=false`。
- **text events**：`loop/42`，`semantic=false`，wins=0；guard 选中 50.27%，validation 选中 **46.00%**（视觉 47.36%/声音 44.64%），完整事件 52.22%，错位 44.34%；`wins_majority=false, beats_completed=false, both_sources=false`。
- 三种子 validation 均值（media/text）：r2 .5206/.4569；r8 .5174/.4604；loop .5173/.4580；no_rank_loss .5180/.5125。V14 560M 短训世界下事件头未过门槛，且 text 有退化。

### 3.2 未来预测（V13 头，四步）

- **media future**：`one_step/46`，`decision={"latent":false,"delta":{"audio":false,"video":false}}`，wins=0；validation 中心化成对胜率 **53.58%**（7/80），原始 49.97%（5/80），余弦误差 0.00566，有效秩 4.54；guard 中心化 41.78%（低于 V12 原始 guard 56.45%）→拒绝；V12 两个校准在 media 均未 accepted。
- **speech future**：`r8/45`，`decision={"latent":true,"delta":{"audio":false,"video":true}}`，wins=3；validation 中心化成对胜率 **62.29%**（48/192），原始 50.00%（32/192），余弦误差 0.00454，有效秩 5.98；guard 中心化 62.08%（13/48）> V12 原始 50.42%（8/48）；音频 delta 未过、视频 delta 通过；三种子中心化均值 r8 .6285、sum .6233、one_step .6177、no_rank .5264。
- 训练均值误差：media 0.005493，speech 0.004560。

### 3.3 语音（V13 头）

- **linear**：`raw_jitter`，accepted=true，wins=4/4，budget 562,382,405；guard 25/48 vs V12 时间头 18/48；validation 选中 raw_jitter **90/192**，V12 时间头 77/192；反转 21/192。
- **phonetic**：`fusion42`，accepted=true，wins=4/4，head items 28,454，total 562,391,659；guard fusion42 26/48 vs V12 18/48；validation fusion42 **121/192**，fusion46 123/192，V12 77/192；反转 **50/192**。

## 4. 独立验证（CREMA-D 新演员 1064–1079，192 片段，GPU 复核）

- `new_clips/` 复用并复制了 V13 已核验的 192 个片段；`held.pt` 用 V14 世界与发布适配器重新提取（192 verified）。
- **confirm.json（V14 发布权重）**：
  - V12 时间读出 **54/192**（新世界/新适配器下旧头）
  - linear **90/192**
  - **V13 架构头（V14 世界）113/192（58.85%）**
  - 去 JEPA 视频特征 115/192；去 JEPA 音频特征 115/192；去两种 JEPA 特征 115/192
  - 反转 57/192（29.69%）
  - 配对检验：相对 V12 时间头 **16 胜 / 0 负 / 0 平**，双侧 p=3.05e-5，差 **+30.73pp**，区间 [22.92, 39.06]pp。注意与 V13 官方 115/192 接近但并非同一主干/权重；去 JEPA 特征仍略高，主要收益仍来自原始语音频谱时序。
- **future_confirm.json（新中心统计）**：
  - V12 原始 36/192（47.92% 中心化成对胜率）；V14 校准 balanced **90/192（75.42%）**、error **83/192（72.50%）**；
  - V13 架构头 **51/192（57.29%）**，原始 Top-1 32/192，误差 0.00302，有效秩 5.11；
  - V13 相对 V12 原始胜率 +9.38pp（p=.00739），但**明显低于 V14 世界重新拟合的 V12 校准基线**（相对 balanced -18.13pp，p=6.10e-5；相对 error -15.21pp，p=.000977）。仅作为新世界下的中心化候选，不能宣称优于校准基线。
- **example.json**：`1048_DFA_ANG_XX.flv` 预测候选 `"Don't forget a jacket"`（DFA logit 2.232）。

## 5. 失败、退化、差异与跳过

- **显存失败**：560.3M + accum16 在 `AdamW8bit + expandable_segments` 下真实训练 OOM（6.80GiB reserved，空闲 0.02GiB）；已保留失败目录/日志，V14 改用 accum1（有效 batch 从 16 变 1，优化动力学改变）。
- **V14 新世界质量问题**：世界仅训练 640 步/约 1.5 epoch，未做多种子、长训或收敛验证；validation predicted_total 低但有效秩仅 14–20，属于 pilot；不能把 V14 结果当作成熟模型成绩。
- **事件/未来门槛**：media/text events 均 `semantic=false`；media future latent/delta 均 false；speech future audio delta false。text events 比 V14 world 下 V12 完整事件基线低约 6pp（退化）；V13 future 在独立新演员上低于 V14 世界校准基线（退化）。
- **与 V13 官方差异**：V13 官方是 13.79M V9-A 冻结世界上的结果；V14 换成 560.3M 新训练世界且仅 pilot，因此 confirm（113 vs 115）、linear（均 90）、reversed（57 vs 58）、future_confirm（51/57.29% vs 54/62.08%）有差异；V14 的 V12 校准基线（90/83）远高于官方（44/35），因为世界/adapter/中心统计完全不同。
- **跳过**：
  1. QA/英文选择题（`v13_reason`）：V11/V8 科学检索/原生语义 patch 绑定 192 维 V9-A 世界摘要，需重新拟合全部科学索引/原生长度，超出本次路线 B pilot；未改绑定、未运行。
  2. V12 stream/repeat/blackout：V13 读取头流程不需要，本次仅跑 race/calibration/temporal；跳过。
  3. CSQA：本地无文件（同 V13），跳过。
  4. 长期/多种子 560M 全量训练：磁盘仅 ~7.3GB 剩余、单份 weights-only 2.4GB 且 optimizer checkpoint 更大；未写多 GB 优化器 checkpoint、未跑多 seed；需更多磁盘/时间再扩展。
  5. 旧 V12/V13 世界权重、缓存、发布头完全未改；V13 发布权重未覆盖。

## 6. 产物与保留

- 世界：`runs/v14_world_20261218_233733/`（model.pt、metrics.json、config.json、diagnostics、训练日志 `runs/v14_world_20261218_233733.train.log`；失败试跑 `v14_world_20261218_233513` 和 probe 日志保留）。
- 下游：`runs/v14_20261218_234255/`（`text`, `media`, `speech` 的 cache.gz/race/calibration/temporal；`v13/{media,text,speech}` 头结果；`release/` 小权重；`held.pt`、`centers.json`、`example.json`、`confirm.json`、`future_confirm.json`、`new_clips/`、`labels.pt`、全部日志/包列表）。
- V12 运行目录与 V13 运行目录均原样保留；V14 代码改动未提交（可用 `git status` 查看 21 个修改文件 + 3 个新文件）；未对外上传。
- 下一步建议：若要正式比较 V14 与 V13，需要先扩容磁盘/降低 checkpoint 存储（如只留最终 weights + 每轮权重-only 临时快照），训练 560M 世界到稳定收敛并多种子；再重跑完整 V13 头、独立验证及 QA 科学栈适配。

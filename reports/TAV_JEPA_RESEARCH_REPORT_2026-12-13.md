# TAV-JEPA C v0.1 研究报告

- 日期：2026-12-13
- 项目：`/home/promissory/Documents/TAV-JEPA-C`
- 当前正式默认：`stage26_jepa26m4_expanded_s42..44`（421 train，3 seeds）
- 当前最佳候选：short-lookback action（`action_short_421_s42..44`）
- 约束：从零训练，无外部预训练权重/LLM；单卡 RTX 5070 Laptop 8GB
- 状态：研究原型，不是 SOTA；未 commit，未 push

## 摘要

本报告总结 TAV-JEPA C v0.1 在当前数据和算力条件下的模型、数据、评测和改进结果。
核心结论：

1. 标准 26M 级三模态 JEPA 在 EPIC 子集上明显优于 mean/random/persistence，
   但只勉强/不完全稳定地超过 temporal-shifted baseline。
2. 数据筛选比架构搜索更重要：annotation density ≠ video informativeness，
   P22/P35/P37 有运动但 target 低秩；同 participant 堆窗口无效。
3. 模型名义上是 tri-modal，功能上主要是 **video-centric + action condition**：
   drop video 大幅崩，drop audio/text 几乎不变。
4. short-lookback action（只使用 context 最后 1.5 秒动作）是当前唯一
   在原 test 和新 participant audit 上同时改善 U/C 3-seed 均值的候选。
5. 但 action 依赖 context action 标签；无标签部署时 fixed 仍是默认。
6. 自进化/EGN/大规模架构搜索在当前数据/评价条件下不具备收益证据，暂停。
7. 当前工作更适合数据/评测/实证研究，不足以支撑 Q1/Q2 架构创新论文。

## 1. 研究目标

构建三模态（Video / Audio / Text）JEPA 世界模型：

- 输入 4 秒 context；
- 预测未来 1 秒、4 个 250ms 的 future latent；
- Online Encoder 处理 context；
- EMA Target Encoder 处理真实未来，stop-gradient；
- Predictor 不得访问未来信息；
- 原生 LM 独立训练，不引入外部 LLM。

三模态必须保留；但实际学习是否使用三个模态，需要独立审计，不能只看架构。

## 2. 数据与评测

### 2.1 主数据

```text
stage26: train 421 / validation 80 / test 372
stage32: train 436 / test 382（含 P16/P17）
source: 52 视频 / 32 participant（历史池）
```

test 主要 source：

```text
P05_03, P24_08, P31_08（informative）
P22_115, P35_109, P37_102（degenerate）
P17_01, P17_03（held-out participant，10 windows）
```

### 2.2 新 participant audit

下载并 md5 校验 P18/P32 视频；构建 held-out audit：

```text
13 videos
118 strict tri-modal windows
P18 9 videos, P32 4 videos
```

P32_08 无 strict window，已删除。

### 2.3 评价指标

- uncentered prediction error（U）：L2 normalize 后 cosine + SmoothL1；
- centered prediction error（C）：减去全局 target mean；
- temporal-shifted baseline：同视频、至少 5 秒错位 target；
- mean / persistence / random / shuffled-target；
- per-source、per-participant；
- cluster bootstrap（video/participant）；
- target effective rank、mean-energy fraction；
- modality ablation、action ablation。

**注意：这些是连续 latent 误差，不是分类正确率。**

## 3. 模型

当前主模型：

```text
JEPA online: 13.64M
EMA target:  4.57M
Native LM:   9.16M
总权重约 27.4M
```

结构：

```text
Video/Audio/Text Encoder
→ shared/private projection
→ SharedFusionTransformer（12 queries）
→ UnifiedPredictor（4 layers, 4 future queries）
→ EMA target future latent
```

关键组件：

- d_model 192 / d_shared 192 / d_private 96；
- predictor 4 层，fusion 2 层，12 fusion queries；
- fixed target fusion：text/audio/video = 0.2/0.2/0.6；
- centered loss 1.0，video loss weight 5.0；
- EMA decay 0.996；
- effective batch 16 = micro 2 × accum 8。

候选变体：

- loop2：shared predictor 2-layer block ×2（12.65M）；
- action short：context 最后 1.5s 的 verb/noun token 注入 fused joint；
- 无外部预训练权重。

## 4. 主要结果

### 4.1 正式默认：fixed 3 seeds

```text
stage26 test 372：
  U 0.036381 ± 0.000422
  C 0.054321 ± 0.003081
  temporal U 0.182740 / C 0.207110
  P05/P24/P31 3/3 通过

stage32 test 382：
  U 0.041820
  C 0.054890
  P17_01/P17_03 通过
```

### 4.2 loop2 参数效率候选

```text
stage26 test 3-seed：
  U 0.035343
  C 0.052604
stage32 test 3-seed：
  U 0.040087
  C 0.056956
online params 12,648,032（-7.3%）
```

结论：参数效率候选，但 stage32 centered 退化。

### 4.3 short-lookback action（当前最佳候选）

只保留 context 最后 1.5 秒内结束的 verb/noun。

```text
原 stage26 test 3-seed：
  U 0.034155
  C 0.049569
原 stage32 test 3-seed：
  U 0.039567
  C 0.054439
```

相对 fixed：

```text
stage26 U -6.1% / C -8.7%
stage32 U -5.4% / C -0.8%
```

新 participant audit（118 windows，3 seeds）：

```text
fixed: U 0.062404 / C 0.072400
short: U 0.058592 / C 0.066316
```

short action 在新 participant 上 U -6.1% / C -8.4%。  
但 P18_05 有回归，P18_02/P18_09 是困难/异常 source。

### 4.4 模态消融

fixed：

```text
full:        U 0.036891 / C 0.050320
drop video:  U 0.150462 / C 0.186992
drop audio:  U 0.036984 / C 0.050742
drop text:   U 0.036996 / C 0.049472
```

action short：

```text
with actions: U 0.032525 / C 0.049644
drop actions: U 0.042683 / C 0.096671
```

结论：

- video 主导；
- audio/text 几乎未使用；
- action 确实被使用。

### 4.5 Audio/Text 审计

```text
audio target rank ≈ 2.11
reversed audio target cosine ≈ 0.989
shuffled context audio delta ≈ 0
text target rank ≈ 3.68
reversed text target cosine ≈ 0.709
shuffled context text delta ≈ 0.000027
```

- audio encoder/target 顺序不敏感；
- text target 有顺序信息，但 context text 未被预测使用；
- audio/text 的问题不是简单 fusion 权重。

### 4.6 失败/负向实验

- target adaptive fusion：负向；
- adaptive + prior：负向；
- residual skip：负向；
- loop4：uncentered 负向；
- action FiLM：U 负向；
- action dropout 0.3/0.1 + short：负向；
- modality dropout 0.5：负向；
- equal target fusion 1/1/1：严重负向；
- modality-balanced loss（video weight 1）：U 不变、C 更差，audio/text 仍未被使用；
- audio mel-diff：audio rank 略升，但预测更差，audio 仍未被使用；
- participant-balanced action sampling：负向；
- P18 作为训练 participant（421+P18=488）：旧 test U 0.040835/C 0.051852，差于 fixed；P32 7 windows U 0.047681/C 0.108877，拒绝；
- self-evolution 2 iterations：两次候选均被 validation 拒绝，current 未变；
- HADES/EGN/MCTS：暂停。

## 5. 关键发现

1. **数据信息量比数据量更重要**
   - P16/P17 新 participant 有用；
   - 同 participant 堆窗口（584/436）更差；
   - P22/P35/P37 有运动但 target 低秩。

2. **模型是功能 video-centric**
   - tri-modal 架构存在，但 audio/text 未被使用；
   - 不是简单的融合权重问题。

3. **action 是当前唯一正向条件**
   - short-lookback action 在原 test 和新 participant 上均有 3-seed 均值改善；
   - 但依赖 context action 标签；
   - 无标签部署时 fixed 更安全。

4. **评测必须严格**
   - 样本级 bootstrap 会过度自信；
   - cluster bootstrap 后 temporal 对比仍不够硬；
   - per-source、centered、modality ablation 必须保留。

5. **架构搜索收益低**
   - 当前模块空间接近平坦；
   - 主要瓶颈是数据、target、条件，而不是 predictor 深度。

## 6. 局限

- 单一 EPIC 子集，无第二数据集；
- 无标准公开 benchmark；
- 无外部预训练 backbone；
- 新 participant audit 只有 118 windows，统计功效有限；
- action 标签在推理时不一定可用；
- audio/text 仍未被真正利用；
- LM retrieval 仍随机；
- AR/4s centered 仍失败；
- 自进化/EGN 未建立可靠代理；
- 当前模型不是 SOTA，不能与公开 JEPA 结果直接比较。

## 7. 发表评估

当前工作最现实的定位：

> 数据筛选 + 严格评测 + 小规模三模态 JEPA 实证研究。

```text
workshop / arXiv / 技术报告：可以尝试
Q4 / 普通 SCI：有机会
Q3：补实验后有机会
Q2：目前不够
Q1 / CCF-A/B：不够
```

二区需要：

1. 第二个数据集或公开 benchmark；
2. 同参数强 baseline；
3. 一个明确架构/目标创新；
4. 更多 participant；
5. 3–5 seeds + 置信区间；
6. 完整消融/失败分析；
7. 可复现代码。

## 8. 下一步

按优先级：

1. 新 training participant 数据（不是只用 held-out audit）；
2. cross-modal auxiliary prediction（video↔audio）；
3. audio encoder/target 重设计；
4. target delta / multi-horizon；
5. LM state-to-text 接口；
6. AR/长时；
7. 持续学习真实数据流；
8. HADES/EGN 仅在代理可靠后恢复。

## 9. 复现与产物

当前保留：

```text
checkpoints/stage26_jepa26m4_expanded_s42..44
checkpoints/art_p1_loop2_421_s42..44
checkpoints/action_short_421_s42..44
checkpoints/stage26_native_lm_9m
```

关键报告：

```text
reports/TAV_JEPA_RESEARCH_REPORT_2026-12-13.md
reports/hades/ACTION_CONDITIONING_REPORT.md
reports/hades/AUDIO_TEXT_TARGET_AUDIT.md
reports/hades/MODALITY_ABLATION_REPORT.md
reports/hades/NEW_PARTICIPANT_AUDIT.md
reports/hades/HADES_EVOLUTION_2ITER.md
reports/hades/P0_P1_STATUS.md
SESSION_HANDOFF_ART.md
```

环境/状态：

```text
conda env: /home/promissory/miniconda3/envs/tav-jepa-c
GPU: RTX 5070 Laptop 8GB
tests: 224 passed, 20 skipped（删除可选测试媒体）
disk: ~18GB free
no training running
no commit/push
```

## 10. 结论

当前模型不是“没学到东西”：

- 明显好于 mean/random/persistence；
- 在 informative sources 和新 participant 上有效；
- short-lookback action 是第一个同时改善原 test 与新 participant 3-seed
  U/C 均值的候选。

但当前也不是“成功 SOTA 模型”：

- 单一小数据；
- audio/text 未真正使用；
- action 依赖标签；
- 统计功效不足；
- 无标准 benchmark；
- 架构创新不足。

**一句话：这是一个有明确数据/评测发现的小规模三模态 JEPA 研究原型；
当前最值得写的是“数据筛选、严格评测、action 条件”的实证报告，而不是
SOTA 架构论文。**

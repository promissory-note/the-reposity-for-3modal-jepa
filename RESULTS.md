# 真实实验结果 (RESULTS)

最近更新：2026-12-16 08:50 CST

> 严格区分：合成数据结果来自 `--demo`（AVI/WAV 玩具数据，`synthetic=true`）；真实数据结果来自 EPIC-KITCHENS-100 stage26，`synthetic=false`。test 集仅用于最终锁定评测，不参与本轮选型。

## 1. 合成数据 CUDA 连通性（仅工程验证，不用于科研结论）

`runs/gpu_smoke_002`（12 steps, small, liquid, cross 0.1, shadow, bf16）：

- train_seconds 2.68s（12 micro-batches, 24 次呈现, 24 个三模态观测）
- online params 278,588; target params 199,696
- CUDA peak allocated 277,320,192 bytes (264.5 MiB); reserved 450,887,680 bytes (430 MiB)
- 无 NaN；gain_abs_mean 0.001358；shadow 4 次更新 macro shadow-minus-frozen −0.001934（合成小样本仅连通性）
- validation participant macro MSE 0.7444，配对 U/C_train/shift 均正常输出

`runs/gpu_smoke_003`（新 loop）：12 steps, val every 4；checkpoints best/last、validation_metrics.csv、training_curves.svg 全部生成；best_val loss 3.9397。

## 2. 真实数据审计（EPIC-KITCHENS-100 stage26）

来源：`reports/REAL_DATA_AUDIT.json`, `reports/REAL_DATA_DECODE_AUDIT.json`

| split | windows | participants | videos | video/audio decode valid | context text (completed) | future text (completed) | tri-modal observed |
|---|---:|---:|---:|---|---:|---:|---:|
| train | 421 | 19 | 27 | 421/421, 421/421 (coverage 1.0) | 353 (83.8%) | 90 (21.4%) | 79 (18.8%) |
| validation | 80 | 3 | 5 | 80/80, 80/80 (1.0) | 68 (85.0%) | 17 (21.3%) | 15 (18.8%) |
| test | 372 | 6 | 6 | 372/372, 372/372 (1.0) | 319 (85.8%) | 123 (33.1%) | 111 (29.8%) |

- split 隔离：participants/videos/media 均无交集（isolation_ok=true）
- 视频缓存：stage26 全部 1746 个 window 条目 100% 命中且 valid、coverage_min=1.0
- 直接原始视频解码抽检：24/24 有效（覆盖每个抽中视频的 context+future）
- 全量音频解码：873 窗口 × context/future 全部 valid，coverage_min=1.0；耗时 train 25.9s / val 3.4s / test 18.4s
- 文本边界：原始清单无 `available_at`；completed 策略下丢弃被截断/跨预测边界的文本（train context 332 段越过边界、future 791 段）；verified 策略下历史文本/动作可用窗口为 0
- 结论：真实数据视频/音频对齐与 mask 链路可用；文本监督在严格时间边界下稀疏（仅约 1/5 窗口有未来文本），属于数据局限，不伪造标签/时间戳

## 3. 真实数据训练 smoke

### 2-step baseline (`runs/real_smoke_001`)
- config: full-width stage26_jepa_26m (online 13,646,556; target 4,570,752), memory off, cross 0
- auto-batch: 2×8=16 → 2×8=16, probe peak 464.8 MiB；bf16 AMP
- train time 5.36s（含最终 validation 计算）；peak allocated 651.6 MiB, reserved 722.0 MiB
- train presentations 32, triple presentations 9；无 NaN / 无 skipped step
- validation: participant macro MSE 0.2431, U 0.7620, C_train 0.9882

### 30-step liquid+cross0.1 (`runs/real_smoke_002`)
- train_seconds 44.0s（3 次 validation + 最终 paired eval）；median optimizer step 1064.9 ms；peak 656.6 MiB
- validation 曲线（step → loss_total / predicted_unified）: 10 → 2.147 / 0.376；20 → 1.695 / 0.293；30 → 1.650 / 0.298
- 最终 validation: U macro 0.3054, C_train 0.6510, cosine 0.6962, centered_cosine 0.3524, MSE 0.1708
- rich report (`runs/eval_smoke_test/report.json`): target rank 13.48 / std 0.0406；prediction rank 3.11 / std 0.6078（短训后预测表征低秩，后续关注塌缩）；drop 均值：audio 0.0614, text −0.0001, video −0.0027
- horizon U：h0 0.368, h1 0.244, h2 0.279, h3 0.301

## 4. 真实数据消融 A–E（seed 42 短程筛选，400 steps，equal split/budget）

公共设置：stage26 train 421 / validation 80，policy completed，effective batch 16（auto-batch 2×8），bf16 AMP，val every 50，early stop patience 8，max 400 steps。以下为 validation 指标（**不使用 test 选型**）；rich eval 取各自 `best.pt`（按 validation loss 选）。

| ID | run | memory | cross | train sec | best val loss | val U ↓ | val C_train ↓ | cos ↑ | centered cos ↑ | obs MSE ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | `A_off_cross0_s42` | off | 0.0 | 301.4 | **0.4307** | 0.07944 | 0.10115 | 0.9210 | 0.8994 | 0.09564 |
| B | `B_gate_cross0_s42` | gate | 0.0 | 316.8 | 0.4311 | 0.07915 | **0.10077** | **0.9213** | **0.8997** | 0.09580 |
| C | `C_liquid_cross0_s42` | liquid | 0.0 | 316.1 | 0.4322 | **0.07915** | 0.10086 | **0.9213** | **0.8997** | 0.09582 |
| D | `D_off_cross01_s42` | off | 0.1 | 355.9 | 0.4401 | 0.08462 | 0.10747 | 0.9158 | 0.8931 | 0.09495 |
| E | `E_liquid_cross01_s42` | liquid | 0.1 | 487.3* | 0.4384 | 0.08374 | 0.10655 | 0.9167 | 0.8940 | **0.09487** |

\* E 墙钟时间受后台/系统负载波动影响，非纯模型耗时（step\_time\_ms 见 diagnostics CSV）。

补充指标：

| ID | target rank | pred rank | target std | pred std | drop audio | drop video | drop text |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 10.46 | 7.63 | 0.0470 | 0.9084 | 0.0053 | −0.0018 | −0.0000 |
| B | 10.49 | 7.66 | 0.0470 | 0.9090 | 0.0054 | −0.0018 | −0.0000 |
| C | 10.46 | 7.64 | 0.0470 | 0.9084 | 0.0055 | −0.0024 | −0.0000 |
| D | 10.72 | 7.72 | 0.0471 | 0.9072 | 0.0025 | −0.0059 | 0.0001 |
| E | 10.69 | 7.71 | 0.0472 | 0.9071 | 0.0024 | −0.0059 | 0.0000 |

各 horizon U（h0..h3，250ms 格）：

- A [0.0709, 0.0731, 0.0715, 0.0648]；B [0.0705, 0.0730, 0.0710, 0.0647]；C [0.0704, 0.0729, 0.0714, 0.0645]
- D [0.0793, 0.0734, 0.0797, 0.0671]；E [0.0778, 0.0726, 0.0783, 0.0672]

筛查结论（seed 42）：
- B/C 相比 A 在 latent U/C/cos 上仅约 0.2% 相对改善，几乎可忽略；Liquid 与普通 gate 几乎完全一致（U 0.0791505 vs 0.0791506），尚不能证明液态记忆优于 gate/off。
- cross 0.1（D/E）使 latent U/C 变差约 5–7%，但固定观测空间 MSE 略低（0.09495/0.09487 vs 0.09564），即目标空间 trade-off；需更长训练/多种子确认，不建议直接采用。
- 预测表征有效秩 7.6 vs target 10.5（400 步未严重塌缩，但存在秩收缩）；预测 std 0.908 vs target 0.047（范数尺度不同，供塌缩诊断参考）。
- 模态贡献：drop audio 为正（约 0.0053，去掉过去 audio 使误差上升），drop text≈0、drop video 略负，提示当前主要依赖 video+audio，text 条件贡献弱（与数据中未来文本仅 ~21% 窗口一致）。
- 400 步训练稳定：无 NaN、无 skipped optimizer step；显存峰值约 652–657 MiB；median step ~0.65–0.77 s（非 cross 约 0.65–0.68 s）。

产物：`reports/real_ablation_summary.json`, `reports/real_ablation_summary.md`, 每次运行 `runs/real_ablation/<name>/{metrics.json, diagnostics/, checkpoints/best.pt, rich_eval_validation/report.json}`。

### 4.1 A/B/C 三种子重复（seed 42/43/44，400 steps，validation）

所有数值为各自 `best.pt`（按 validation loss 选择）在 validation 80 窗口上的 rich eval。

| condition | seeds | val U mean ± sd | val C_train mean ± sd | cosine mean ± sd | obs MSE mean ± sd |
|---|---|---:|---:|---:|---:|
| A off, cross 0 | 42/43/44 | 0.07432 ± 0.00444 | 0.09713 ± 0.00419 | 0.92606 ± 0.00442 | 0.09833 ± 0.00435 |
| B gate, cross 0 | 42/43/44 | 0.07426 ± 0.00424 | 0.09702 ± 0.00392 | 0.92612 ± 0.00422 | 0.09843 ± 0.00444 |
| C liquid, cross 0 | 42/43/44 | **0.07411 ± 0.00441** | **0.09695 ± 0.00388** | **0.92627 ± 0.00438** | 0.09838 ± 0.00437 |

逐 seed 明细：

| condition | seed 42 U / C | seed 43 U / C | seed 44 U / C |
|---|---|---|---|
| A off | 0.07944 / 0.10115 | 0.07211 / 0.09278 | 0.07142 / 0.09745 |
| B gate | 0.07915 / 0.10077 | 0.07213 / 0.09295 | 0.07151 / 0.09732 |
| C liquid | 0.07915 / 0.10086 | 0.07221 / 0.09311 | 0.07097 / 0.09687 |

逐参与者三 seed 平均 U（除 test 外的 validation 3 人）：
P07: off 0.03140 / gate 0.03130 / liquid 0.03128；P29: 0.11869 / 0.11863 / 0.11833；P30: 0.07288 / 0.07287 / 0.07273。

结论：
- seed 方差（U sd≈0.0044）约为条件间差异（liquid vs gate 0.00015 ≈ 0.2%）的 30 倍；**无证据表明液态记忆显著优于普通门控或无记忆模型**，三者表现几乎等价。
- 液态相对 off 的均值 U 仅改善约 0.3%，且三者 seed 排序完全一致（42 最难、44/43 较易），说明差异主要来自 seed 而非 memory 模块。
- 结构上 gate/liquid 仅比 off 多约 7,520 online 参数（278,588 vs 271,068），训练显存一致（~657 MiB）；对验证损失/U 无可证实收益。
- D/E（cross 0.1）在 seed42 上 U/C 明显更差（约 +5–7%），仅固定观测空间 MSE 略低；由于主指标退化，未追加 seeds。
- horizon U 三 seed 均值：A [0.0643,0.0705,0.0681,0.0598]；B [0.0640,0.0707,0.0680,0.0597]；C [0.0640,0.0706,0.0678,0.0595]，各 horizon 同序，无短/长期差异。
- shift_minus_U ≈ 0.182–0.187（正值表示真配对优于同视频 ≥5s 错位对照），三者相近。
- 预测有效秩 7.6–8.2 vs target 10.1–10.8，400 步未严重塌缩；text 模态 drop≈0，audio drop≈+0.007，video drop≈+0.001（三 seed 平均），文本贡献仍弱。

### 4.2 扩大训练规模（1000 steps，seed 42）

`runs/real_scale/{A_off_cross0_1000_s42, C_liquid_cross0_1000_s42}`（相同设置，双 lane 并发；steps=1000，val every 50）。best.pt 在 step 950 保存（validation loss 最优）。

| run | memory | steps | train sec | best val loss | val U ↓ | val C_train ↓ | cosine ↑ | centered cos ↑ | obs MSE ↓ | target rank | pred rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_off_cross0_1000_s42` | off | 1000 | 1104.6 | 0.2999 | 0.03455 | 0.04480 | 0.9656 | 0.9554 | 0.09094 | 9.07 | 8.23 |
| `C_liquid_cross0_1000_s42` | liquid | 1000 | 1158.6 | **0.2967** | **0.03342** | **0.04267** | **0.9668** | **0.9576** | **0.09039** | 9.06 | 8.26 |

- seed42 单次结果中，liquid 相对 off 改善 U −3.3% / C −4.7% / cosine +0.0011 / MSE −0.6%；三个 validation participant 全部同向（P07 0.0220 vs 0.0223；P29 0.0453 vs 0.0466；P30 0.0330 vs 0.0347），四个 horizon 也全部同向（liquid [0.0262,0.0315,0.0378,0.0290] vs off [0.0276,0.0324,0.0393,0.0292]）。
- 但这是 **单 seed** 结果；400-step 的 seed 方差（U sd≈0.0044）远大于此处差值 0.0011，需 seed 43/44 重复验证，尚不能下结论。
- 训练稳定：无 NaN / 无 skipped；validation loss 曲线平滑下降（off：1.20→0.30；liquid 类似），step 950 最优。peak 显存 652–657 MiB；双 lane 并发 median step ~0.99–1.06 s。
- drop 均值（seed42）：liquid audio 0.0024 / video −0.0009 / text ≈0；off audio 0.0013 / video +0.0007 / text ≈0；shift_minus_U liquid 0.2275 vs off 0.2242。
- 1000-step 训练后预测秩接近 target 秩（8.2 vs 9.1），较 400 步的 7.6/10.5 秩收缩减轻。

### 4.3 规模验证的多种子重复（1000 steps，seed 42/43/44，validation）

A（off, cross 0）与 C（liquid, cross 0）各 3 seeds；均为 validation 80 窗口，rich eval 取 best.pt（按 validation loss）：

| condition | seeds | val U mean ± sd | val C_train mean ± sd | cosine mean ± sd | centered cos mean ± sd | obs MSE mean ± sd |
|---|---|---:|---:|---:|---:|---:|
| A off | 42/43/44 | 0.03065 ± 0.00355 | 0.04024 ± 0.00416 | 0.96951 ± 0.00353 | 0.95997 ± 0.00414 | 0.09297 ± 0.00304 |
| C liquid | 42/43/44 | **0.03021 ± 0.00298** | **0.03944 ± 0.00306** | **0.96995 ± 0.00296** | **0.96076 ± 0.00304** | **0.09248 ± 0.00276** |

逐 seed（U / C_train）：

| seed | A off | C liquid | ΔU (liquid−off) |
|---|---|---|---|
| 42 | 0.03455 / 0.04480 | 0.03342 / 0.04267 | −0.00113 |
| 43 | 0.02980 / 0.03927 | 0.02966 / 0.03907 | −0.00013 |
| 44 | 0.02761 / 0.03665 | 0.02754 / 0.03659 | −0.00007 |

- Liquid 在 3/3 seeds 上 U/C/cosine/MSE 方向一致地略优于 off，但平均效应仅约 1–2%，远小于 seed sd（U sd≈0.003）；paired seed 平均改善 ΔU −0.00044 ± 0.00059。属于“弱正向信号”，**仍不足以声称液态记忆有显著独立优势**；需要更多 seeds/参与者或更大数据才能定论。
- best validation loss（diagnostics）：off 0.2999/0.2748/0.2860；liquid 0.2967/0.2799/0.2825（互有胜负）。
- 1000 步下两者均稳定收敛（validation loss ~0.27–0.30；测试 U≈0.03 级别），无 NaN / 无 skipped；peak 显存 652–657 MiB。
- 训练耗时（并发 lane 影响）：单次 1000 步约 1105–1305 s；400 步单次 301–548 s（并发 2 lane 时变慢）。step\_time\_ms 见各 run diagnostics。

### 4.4 锁定 test 集最终评测（372 windows / 6 participants，仅验证选型后执行一次）

选型完全基于 validation（A/B/C 在 400 步无差异；1000 步 liquid 有弱一致正向）。锁定后对 A/C 各自的 3 个 best.pt 运行一次 rich eval test：

| condition | test U mean ± sd | test C_train mean ± sd | cosine mean ± sd | centered cos mean ± sd | obs MSE mean ± sd |
|---|---:|---:|---:|---:|---:|
| A off 1000 | 0.03032 ± 0.00376 | 0.04005 ± 0.00308 | 0.96983 ± 0.00374 | 0.96016 ± 0.00306 | 0.10528 ± 0.00127 |
| C liquid 1000 | **0.02991 ± 0.00305** | **0.03945 ± 0.00207** | **0.97024 ± 0.00304** | **0.96075 ± 0.00206** | 0.10551 ± 0.00161 |

逐 seed test U / C_train：

| seed | A off | C liquid |
|---|---|---|
| 42 | 0.03439 / 0.04282 | 0.03318 / 0.04090 |
| 43 | 0.02960 / 0.04060 | 0.02941 / 0.04037 |
| 44 | 0.02698 / 0.03673 | 0.02714 / 0.03708 |

- test 上 liquid 同样均值略好（U −1.4% / C −1.5%），但 s44 方向反转（off 略好），seed 间方差仍主导；结论与 validation 一致：弱正向但不显著。
- test U≈0.030（1000 步 V2 真实数据从零训练）已接近旧版 12k 步 stage26 报告值（0.036，口径/代码版本不同，仅参考，不可直接对比）。
- 产物：`runs/real_scale/*/rich_eval_validation/report.json` 与 `rich_eval_test/report.json`；`reports/real_scale_summary.json/.md`。

### 4.5 综合结论

1. 真实数据链路（EPIC stage26 train/val/test，严格时间边界 completed 策略）已跑通；从零训练 1000 步（effective batch 16）在 validation/test 上达到 U≈0.030，cosine≈0.97。
2. 液态记忆 vs 普通门控在 400 步几乎完全一致；在 1000 步上相对无记忆有小而一致的均值改善（约 1–2%），但远低于 seed 方差和参与者间差异，不能作为已证实的优越性。
3. cross 0.1 在 400 步对 latent U/C 负面、对固定观测 MSE 弱正；未进入 1000 步重复。
4. 文本信号稀疏且提示贡献弱（drop text≈0）；audio 有可测贡献（drop≈0.002–0.007），video 是主干。
5. 预测/目标秩：1000 步后 pred rank 8.1–9.4 vs target 8.9–10.4，未见严重塌缩；400 步时秩收缩更明显。
6. 所有指标均基于 validation 选择；test 仅做锁定后的最终报告；原始旧 best.pt 不兼容未加载，全部模型从零训练。


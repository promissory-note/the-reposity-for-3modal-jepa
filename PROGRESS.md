# TAV-JEPA-C V2 研究进度 (PROGRESS)

最近更新：2026-12-16 08:50 CST

## 环境探测（实际检测）

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB 显存（启动空闲 682 MiB）；Driver 595.112.07 / CUDA 13.2
- PyTorch `2.13.0+cu132`，CUDA 可用；Conda env `tav-jepa-c`（Python 3.11.18, 32 cores, RAM 14 GiB）
- 磁盘：启动时剩约 18 GiB，实验后约 14 GiB
- 新项目：`/home/promissory/Documents/TAV-JEPA-V2`（GitHub `research/causal-liquid-v2`，commit `976806b` + 本地未提交改动；未 push）
- 原始项目：`/home/promissory/Documents/TAV-JEPA-C`（只读；`data/raw` 通过符号链接接入 V2）

## 阶段进展

- [x] 第一阶段：文档阅读（README, CAUSAL_LIQUID_V2, ASTRA_AUDIT, collapse, reports/v2, configs, src/scripts）、环境/GPU/磁盘检查、V1/V2 对比、数据/权重盘点
  - 旧 best.pt 与 V2 架构不兼容（shape mismatch）；原始 stage26 真实数据 78GB 与 6 份清单定位成功
- [x] 第二阶段：scipy 安装；核心测试 162 passed, 8 skipped；修复 CUDA bf16 AMP dtype bug；CUDA smoke 成功（`runs/gpu_smoke_002/003`）
- [x] 第三阶段：真实数据接入：`data/real/stage26_{train,validation,trainval,test}.jsonl`（421/80/372）；隔离/时间边界/解码/mask 审计；视频缓存适配（100% 命中）；真实数据从零训练链路验证
- [x] 第四阶段：真实数据消融 A–E（400 steps seed42 筛选）；A/B/C 三种子（400 steps）；1000 steps 规模验证 A/C 三种子；基础设施补齐（best/last、resume、early stop、梯度裁剪、非有限值恢复、GPU 峰值记录、auto-batch 显存探测、训练日志）
- [x] 第五阶段：rich 评测（U/C、cosine、centered cosine、std、effective rank、collapse、per-modality MSE、cross-modal drop、horizon 分格、temporal shift、训练速度/显存）；validation 选型 + 锁定 test 最终评测
- [x] 第六阶段：PROGRESS/EXPERIMENTS/RESULTS/TODO/ISSUES 均已更新

## 关键真实数据结果（validation，best.pt）

| 设置 | steps | seeds | U ↓ | C_train ↓ | cosine ↑ |
|---|---|---:|---:|---:|---:|
| A off, cross 0 | 400 | 3 | 0.07432 ± 0.00444 | 0.09713 ± 0.00419 | 0.92606 |
| B gate, cross 0 | 400 | 3 | 0.07426 ± 0.00424 | 0.09702 ± 0.00392 | 0.92612 |
| C liquid, cross 0 | 400 | 3 | 0.07411 ± 0.00441 | 0.09695 ± 0.00388 | 0.92627 |
| D off, cross 0.1 | 400 | 1 (s42) | 0.08462 | 0.10747 | 0.9158 |
| E liquid, cross 0.1 | 400 | 1 (s42) | 0.08374 | 0.10655 | 0.9167 |
| A off, cross 0 | 1000 | 3 | 0.03065 ± 0.00355 | 0.04024 ± 0.00416 | 0.96951 |
| C liquid, cross 0 | 1000 | 3 | **0.03021 ± 0.00298** | **0.03944 ± 0.00306** | **0.96995** |

锁定 test（372 windows）最终评测：off U 0.03032±0.00376 / C 0.04005±0.00308；liquid U **0.02991±0.00305** / C **0.03945±0.00207**。

结论：液态记忆相对 off 在 3/3 seeds 上方向一致但幅度仅约 1–2%，远小于 seed 方差，不能断言显著优越；gate 与 liquid 在 400 步完全等价；cross 0.1 在短训下对 latent 指标负面；真实数据文本监督稀疏（future text 约 21% 窗口），text 条件贡献弱；audio 有贡献，video 主导；1000 步后预测有效秩接近 target（8–9 vs 9–10），无严重塌缩；显存峰值约 657 MiB；当前无训练在运行。

## 当前状态

- 无训练/评测进程在运行（`ps` 检查）
- 模型权重：`runs/real_scale/*/checkpoints/best.pt`（最终候选）、`runs/real_ablation/*/checkpoints/best.pt`（消融）
- 推荐查看：
  - `RESULTS.md`（全部表格与结论）
  - `EXPERIMENTS.md`（命令/参数/环境）
  - `reports/real_ablation_summary.{json,md}`, `reports/real_scale_summary.{json,md}`
  - `reports/REAL_DATA_AUDIT.json`, `reports/REAL_DATA_DECODE_AUDIT.json`
  - `ISSUES.md`（bug 与数据局限）, `TODO.md`（下一步）

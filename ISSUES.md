# 问题与解决方案 (ISSUES)

更新时间：2026-12-15 23:22 CST

## 已解决

### ISSUE-001 缺少 scipy 依赖
- 现象：`scripts/test_core.sh` 7 个测试模块导入失败，`ModuleNotFoundError: No module named 'scipy'`（`audio_processor.py` 需要 `scipy.signal.resample_poly`）
- 处理：在 `tav-jepa-c` 环境 `pip install 'scipy>=1.11'`（安装 scipy 1.17.1），未替换 CUDA 版 torch
- 验证：核心测试 161 passed, 8 skipped

### ISSUE-002 CUDA bf16 AMP 下 TimeMemory dtype 崩溃（真实训练阻断）
- 现象：`--device cuda --memory liquid` smoke 在 `models/dynamics.py:25 torch.lerp` 报错 `expected dtype float for end but got dtype c10::BFloat16`
- 根因：AMP 下 `self.input` 内 LayerNorm 输出 float32（x/h 为 float32），而 `fields` Linear 输出 bf16；旧代码 `torch.lerp(initial(fp32), drive.tanh()(bf16), weight(fp32))` 混合 dtype 不被 PyTorch 2.13 接受（gate 分支同理有隐患）
- 处理：`TimeMemory.mapping` 与 `update` 把 drive/weight 对齐到 `initial`/`h` 的 dtype；新增回归测试 `test_time_memory_supports_bf16_autocast`（CPU autocast 也能复现旧 bug）
- 验证：`runs/gpu_smoke_002` 12 steps CUDA 通过；测试通过

### ISSUE-003 旧 best.pt 与 V2 架构不兼容
- 现象：使用 V2 `JepaCore(old_config)` 加载 `TAV-JEPA-C/checkpoints/stage26_jepa26m4_expanded_s42`、`art_p1_loop2_421_s42`、`action_short_421_s44` 均在 `private_predictors.*.output_norm.{weight,bias}` 报 shape mismatch（旧 192 vs V2 96）
- 结论：不能直接复用旧权重；V2 从零训练，旧权重保持只读未改动；文档/报告中不声称兼容

### ISSUE-004 `evaluate_real.py` horizon collapse 形状错误
- 现象：`_collapse(yk[ok_k])` 传入 [Nk,1,D] 3D 张量
- 处理：改为 `yk[:, 0][ok_k]`
- 验证：`runs/eval_smoke_test/report.json` 正常生成

### ISSUE-005 resume 到已有输出目录失败
- 现象 1：`args.out.mkdir(exist_ok=False)` 在 `--resume auto` 复用目录时报 FileExistsError
- 现象 2：`demo_files(args.out/"generated")` 在 resume 时重复创建报错
- 处理：resume 时 `mkdir(parents=True, exist_ok=True)`；demo 模式 resume 复用已有 `generated/demo.jsonl`
- 验证：`runs/resume_test` 6 steps → resume 到 12 steps 成功，checkpoints/last.pt global_step=12

### ISSUE-006 原实验入口缺少训练管理功能
- 现象：V2 原始 `experiment.py` 自定义循环不支持 resume、best/last、周期 validation、早停、非有限值保护、显存自动适配、输出目录防覆盖
- 处理：新增 `Trainer.fit_steps`（validation_every / early_stop_patience / best+last / interrupt）、非有限 loss 跳过与 grad norm 非有限跳过、`experiment.py` 的 `--resume`、`--config`、自动目录、`--auto-batch`、`--val-every`、`--early-stop-patience`、`--num-workers`
- 验证：新增 4 个测试 + CUDA smoke/真实 smoke/resume 均通过

## 开放/数据局限

### ISSUE-101 原始清单无文本交付时间 `available_at`
- 影响：V2 `verified` 策略要求 `available_at`（历史文本/动作），原 stage26 manifest 全无该字段 → verified 策略下历史文本/动作窗口为 0；当前真实训练只能使用 `--policy completed`（按原始事件结束时间 ≤ 窗口cutoff 的离线近似上界）
- 现状：已明确在报告/日志标注，不伪造时间戳；如需真实在线结论需提供真实交付时间日志

### ISSUE-102 未来文本监督稀疏
- 现象：严格过滤后 train future text 仅 90/421 窗口（21.4%），validation 17/80（21.3%）；triple-modal observed 79/421（18.8%）/ 15/80（18.8%）
- 影响：整体训练以 video+audio 为主；text/cross 相关结论需谨慎
- 后续：复查原始 EPIC 标注构建更完整未来事件标签；继续保留缺失模态 mask，不填零伪造

### ISSUE-103 GPU/CPU/内存资源约束
- 环境：RTX 5070 Laptop 8GB（启动时已有 682MiB 占用）；系统 RAM 14GiB；磁盘启动时剩 ~18GiB（运行后约 14GiB）
- 注意：Ollama 等显存占用进程运行前需卸载（仓库报告记录约 6.6GiB 曾致 OOM）；当前 stage26 视频缓存 1.8GiB **每个进程** 常驻内存（不是跨进程共享）
- 事故记录：2026-12-16 07:52 尝试 4 个 1000-step 训练并发（4×1.8GiB cache + 进程内存），系统内存耗尽，2 个进程被 OOM killer 终止（exit 137）；其余 2 个继续完成。后续恢复为 **最多 2 个训练进程并发**（2×~4GB RSS 可行，available ~1.2–3.8GiB）。4-lane 被杀的 `A_off_cross0_1000_s43` / `C_liquid_cross0_1000_s44` 空目录/半成品将重跑。
- 自动 batch：当前实测 micro-batch 2 峰值 ~465MiB（探测）/656MiB（训练），显存不是瓶颈；瓶颈是系统 RAM 和每进程视频缓存

### ISSUE-104 真实训练速度
- 实测约 0.65–1.07 s/optimizer step（batch 2×accum 8，num_workers=2，bf16，视频缓存命中）；400 steps 约 5–7 分钟/实验（不含最终 paired eval）
- 后续若进行超长训练，可考虑音频 mel 缓存（目前音频解码约 0.06s/窗口）

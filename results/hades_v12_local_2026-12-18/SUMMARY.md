# HADES V12 本地执行摘要（2026-12-18）

- 环境：独立 worktree `/home/promissory/Documents/tav-hades-v12`，`research/hades-v12` @ `e2c104fbf8e6e88d032986dc7f131e294260b123`；RTX 5070 Laptop 8GB，CUDA 13.2，PyTorch 2.13.0+cu132，conda `tav-jepa-c`；初始 GPU 空闲约 539 MiB，磁盘约 11 GiB 可用
- 数据：EPIC stage26 `stage26_trainval.jsonl` 501 窗口 / 32 媒体 / 0 缺失；CREMA-D 264 训练片段 + 192 保留片段全部通过 SHA-256 校验；本地 Qwen2.5-0.5B-Instruct（`model.safetensors` SHA-256 `fdf756fa…`）
- 校验：`sha256sum -c reports/v12/SHA256SUMS` 通过；V9 A 主干 LFS 校验 `f624f186…` 通过；`bash scripts/test_core.sh` **268 passed, 8 skipped**（18.9 s）
- 运行：`demo` 通过（18 窗口、三路均有观测、race/report 与 audit 生成，准入失败符合预期）；真实 EPIC `media`（DEVICE=cuda, BATCH=2）完成，耗时约 **33 min 39 s**；`text` 完成约 **1 min 59 s**；`crema` 完成约 **1 min 46 s**；均未 OOM/NaN，均生成 selection/report/audit/continual/calibration/repeat（CREMA 另含 temporal/blackout）
- EPIC `media`：选中 `r8`，验证 score 0.76943，`eligible_for_trial=False`（未通过全部 baseline 门控）；text：选中 `mask_obs`，验证 score 0.66434，`eligible_for_trial=False`；CREMA `speech`：选中 `no_teacher`，验证 score 0.25966，**`eligible_for_trial=True`**
- 复测（repeat，3-seed 固定配方）：speech simple 0.27185 → no_teacher **0.26494**（提升约 2.5%）；text simple 0.66225 → no_teacher **0.66149**；media simple 0.78265 → no_teacher **0.77650**
- 连续学习：speech 通过（initial 0.29153 → without_replay 0.28437 → adaptive **0.27639**）；media/text 未通过
- 校准：media 与 speech 的 error/balanced 均通过；text 均未通过；CREMA 六选一 time 88/192（audio 82/video 42/mean 81/reverse 42/recurrent 32）；blackout protected 28.47→0.28995
- 失败/异常：CREMA 首次下载出现 1 个文件 hash mismatch，重试缺失 58 个文件后全部 456 个片段 SHA-256 通过；首次网络 TLS 失败已重试；核心测试曾因外部 Ollama 显存占用失败，但本次 V12 运行前已释放，无其他阻塞或缺失数据
- 现有 V9/V11/V12 默认权重与旧工作树未改动；所有结果在本地 `runs/v12_20261218_1534/` 与归档 `results/hades_v12_local_2026-12-18/`

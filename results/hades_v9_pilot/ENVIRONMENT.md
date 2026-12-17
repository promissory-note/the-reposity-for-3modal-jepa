# HADES V9 第一阶段 · 环境预检记录

- 日期：2026-12-17
- 独立 worktree：`/home/promissory/Documents/tav-hades-v8`
- 目标分支：`research/hades-v8`
- HEAD 提交：`9c354fa59cf0c5454d58330494922e3613ad407e`（`git rev-parse HEAD` 核对通过）
- 旧项目/旧 worktree 保留：`TAV-JEPA-C`、`TAV-JEPA-V2`、`TAV-JEPA-HADES-V3`、`tav-hades-v4` 均未改动；旧权重、数据集、缓存和既有 runs 保留
- 数据目录：`data/raw -> /home/promissory/Documents/TAV-JEPA-C/data/raw`（只读符号链接；未复制、未修改原始 EPIC 媒体）
- 复用 Conda 环境：`/home/promissory/miniconda3/envs/tav-jepa-c`；未重装/替换 CUDA PyTorch

## 硬件 / 运行时

| 项目 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU，8151 MiB（8 GiB），空闲约 389–474 MiB |
| Driver / CUDA | 595.112.07 / CUDA 13.2 |
| PyTorch | `2.13.0+cu132`，`torch.cuda.is_available()=True`，`is_bf16_supported()=True` |
| Python | 3.11.18（conda `tav-jepa-c`） |
| 其他 | numpy 2.4.6、scipy 1.17.1、av 18.1.1、cv2 5.1.0、sentencepiece 0.2.3、transformers 4.57.6、safetensors 0.8.0、pytest 9.2.0 |
| 磁盘 | 工作区根分区：196 GiB 总量，开始时约 15 GiB 可用；Qwen 下载 + 两组试跑后约 13 GiB 可用 |
| 线程设置 | `OMP_NUM_THREADS=1/2`、`MKL_NUM_THREADS=1/2`、`OPENBLAS_NUM_THREADS=1`（按阶段设置） |

## 权重 / LFS 校验

- 已执行 `git lfs install --local` 与 `git lfs pull --include="results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"`
- 现有主干权重（V7/V8 `V8_WORLD`）：`results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt`
  - 大小 176 MiB（非 134 字节 LFS pointer）
  - SHA-256：`604278a951737edc87a97be99b28f4414ad9ca947f91f67a968503632bf491d8`（`sha256sum -c` 通过）
- 未修改/覆盖任何已有模型权重

## 测试

- 命令：`bash scripts/test_core.sh`（工作目录 `tav-hades-v8`，PATH 使用 `tav-jepa-c/bin`）
- 结果：**228 passed, 8 skipped, 1 warning in 12.78s**，退出码 0；skip 为可选旧合成/真实媒体测试素材缺失

## 数据完整性（stage26_trainval.jsonl）

- 清单：`data/real/stage26_trainval.jsonl`
- SHA-256：`b02b4457febacc0b2409dec15ac1ea2530088c1945d964bc889c47ee94cf8cd1`
- 计数：train **421** 条、validation **80** 条（断言通过）
- 划分：train 19 participants / 27 videos；validation 3 participants / 5 videos；participant/video 无重叠
- 政策：`completed`（离线事件结束时间上界；原始清单无 `available_at`）；未读取/使用 test 集
- 媒体缺失：`video_path` / `original_audio_path` 缺失 0；`resolve_path` 全部为真实文件
- 只读视频缓存：`/home/promissory/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt`（1,829,965,249 bytes）存在并被配置引用
- 原始音视频抽检（validation 样本 `epic_P07_107_000008.000`）：视频 `valid=True, coverage=1.0`（decode 2.57s）；音频 `valid=True, coverage=1.0`（decode 0.009s）
- Tokenizer：`data/processed/stage17_epic_tokenizer.model`（与训练配置一致）

## 本地 Qwen2.5-0.5B-Instruct（离线教师）

- 下载/校验命令：`python scripts/prepare_v7.py --root runs/hades_v9_pilot/qwen_data --download`
- 本地目录：`runs/hades_v9_pilot/qwen_data/qwen`
- 校验：`model.safetensors` SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`（与 `reports/HADES_V7.json` 的 Qwen 固定版本一致）；config/tokenizer 等 5 个文件均通过 prepare_v7 校验
- 用途：仅本地 `AutoModel.from_pretrained(..., local_files_only=True, trust_remote_code=False)` 生成离线语义教师嵌入，无远程推理/API
- 第三方模型目录与教师缓存不计入诊断 zip

## 环境预检结论

- 环境、CUDA、PyTorch、显卡、磁盘、数据、LFS 权重与核心测试均通过；可以进入原生模型诊断与 GPU 试跑。
- 保留的旧未提交修改（其它 worktree/主仓库）未被本 worktree 操作覆盖；本 worktree 仅新增 `scripts/diagnose_v9.py`、`scripts/run_v9_pilot.sh` 与 `runs/hades_v9_pilot/` 产物。

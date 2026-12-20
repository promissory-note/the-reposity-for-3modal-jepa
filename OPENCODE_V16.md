# 给 OpenCode 的 HADES V16 训练任务

请在原电脑上使用 Bash 或 WSL 和已有 PyTorch CUDA 环境。保留旧分支、权重、缓存和所有 runs。只在新目录操作，禁止覆盖旧实验。目标是测量同等参数、同等步数下是否更好。不能从合成测试宣称智能提高。

## 一、准备

从原仓库根目录运行。先记录原根目录，在本机定位原 V14、V15 运行产物与原始数据路径，所有输入使用绝对路径。若使用离线补丁，在 b10ff33dfa9faab802f185e0a83db33763b06f15 的新工作树中执行 git apply --check 和 git apply，跳过下面的分支切换。

```bash
set -euo pipefail
ROOT="$PWD"
git fetch origin research/hades-v16
NEW="../tav-v16-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$NEW" FETCH_HEAD
cd "$NEW"
export PYTHONPATH=src:scripts:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git rev-parse HEAD
nvidia-smi
df -h .
```

找到以下输入，导出同名环境变量，禁止将占位符作为实际文件。只有 TEACHER 和 QWEN 是脚本必需的环境变量。

|变量|实际输入|
|---|---|
|TEACHER|V15 世界训练使用的原版 completed、white、untied 的 192 维 teacher.pt。优先找 SHA-256 为 33a741dde2a18a39b67ae7b5b666fec83960ba69ca7545d7d6ed9ff3fc961d24 的文件。脚本还会检查 manifest、策略和教师空间。|
|QWEN|本地 Qwen2.5-0.5B-Instruct 目录，model.safetensors SHA-256 为 fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe。只在离线生成标签时加载。|
|VIDEO_CACHE|可选，stage26 的视频缓存文件。仍需原始音轨。|
|PARENT|可选，原 V14 的 560344252 参数 weights-only model.pt。建议先不设，完成同种子从头对照。第二轮可用它检验继承。不能用 V15 权重直接迁移。|
|CLIPS|可选，包含原始 .flv 的 CREMA-D 目录。设置后额外运行 CPU 记忆检查。|
|OUT|可选，全新运行目录，缺省在当前工作树的 runs 下。|

检查新工作树中 data/real/stage26_trainval.jsonl（SHA-256 为 b02b4457febacc0b2409dec15ac1ea2530088c1945d964bc889c47ee94cf8cd1）、data/processed/stage17_epic_tokenizer.model 和 EPIC 路径。若原数据仅在旧工作树的 data/raw，且新工作树中该路径不存在，可运行以下命令。若原目录位于别处，按清单实际路径链接。不要替换已有用户文件。

```bash
if [[ -d "$ROOT/data/raw" && ! -e data/raw ]]; then ln -s "$ROOT/data/raw" data/raw; fi
sha256sum data/real/stage26_trainval.jsonl "$TEACHER" "$QWEN/model.safetensors"
python -c 'import torch,bitsandbytes; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python scripts/v16_check.py
```

## 二、运行

空间需容纳两份世界权重，每份约 2.52 GB，建议空闲至少 8 GiB，另计原媒体、缓存和环境。全宽反向的 CPU 自测是可选项，需要较多主存。没有额外 GPU 时，可先运行 python scripts/v16_demo.py 验证小模型搜索、验收和拒绝逻辑。它只使用生成的媒体和人工教师向量。

```bash
bash scripts/v16_local.sh
```

脚本采用微批量 1、累积 1、AdamW8bit、激活检查点，默认显存进程上限 7.2 GiB。先验证 4 步，再进行 7 次候选搜索，含基线及一次双臂复核共 10 个 40 步短跑。最后各训练 790 步对照和候选，共约 1984 个优化步骤。默认每个正式实验约 1.88 遍窗口呈现，部分是回放。不能按旧版累积 16 称为 30 轮。第一次跑主要验证稳定性与趋势。ROUNDS、TRIAL_STEPS、STEPS 和 VRAM_GIB 可作为环境变量覆盖。若需匹配旧 12640 次呈现，在新实验中明确记录不同的优化步数与调度。不要擅自缩小主干。可用 v16_world.py 的 --grad-accum 4 --cpu-accum 单独做两组等量对照，约需额外 2.1 GiB 主存，会增加传输开销。

若 OOM、非有限损失、跳步或资产不匹配，保留现场并记录出错阶段。优先排查并行占用和输入文件。主机累积不会消除一个微批量的峰值。训练仅存末态权重，无法精确恢复优化器。每次重试使用新目录。

## 三、验收及交付

1. 比较 control 与 candidate 的 metrics.json、train_steps.jsonl，检查参数量、显存、实际步数、梯度、各模态目标覆盖和独立验证。search/guard.json 中拒绝表示沿用 V16 初始配方，尚未证明 V16 胜过 V14。不要把最终 validation 反馈给搜索器。
2. 在新路径复用原 V15 下游流程，分别把 --world 指向两份 model.pt。用修复后的 scripts/v12_cache.py 重建 text、media、crema 缓存及所有相依的适配器、中心和校准头。同一世界内部比较纯声学、融合、同头无视频、完全移除 JEPA，scripts/v13_phonetic.py 增加 --guard-video。复核预测必须同时报告六选一 Top-1、成对胜率、原始和中心化结果、按演员差异，不能把二者混用。
3. 运行 scripts/v16_budget.py --cache 新缓存 --out 新报告.json 统计按窗口分模态的谱。需要 CREMA 原片的记忆检查也可单独运行 python scripts/v16_episode_check.py --world 新模型路径 --clips "$CLIPS" --out 新目录。该项按紧凑实验预处理到 32×32，CPU 运行。报告中 chosen 是检索混合，with_copy_fallback 加入最近观测。历史演员多次用于研发，另留从未调参的新演员才能作为最终盲测。
4. 发布候选前，按 reports/HADES_V16.md 中的完整评分协议，在单独的 release_guard 上测齐全部九项。保存评测程序版本、切分、指标定义、基线和归一化常数为同一个协议文件。缺项标记待测，不得填零、插值、套用代理分。scripts/v16_release.py 只校验和比较已测量的分数卡，不会自行执行全部能力测试。
5. 保留整个 OUT，附上命令、环境、revision、随机种子、数据哈希、模型 SHA、拒绝原因和失败日志。报告可交付，权重、原始媒体、Qwen 和缓存留在本机。未经实际验证不替换当前部署。

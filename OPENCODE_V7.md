# OpenCode 任务 · HADES V7

目标是验证文字蒸馏是否有助于未来事件预测，检查持续学习是否依赖反馈时点，再用真实三模态数据复核。通用能力按独立任务评估。先阅读 [实验记录](reports/HADES_V7.md)。保留旧实验、权重和主干默认配置，不使用 EPIC 测试集，不上传数据、缓存或模型下载目录。

## 1. 在原仓库创建独立目录

在 Linux 或 WSL 的原项目中运行。若已经处于 V7 的独立目录，跳过创建步骤。Git LFS 只需取回一份旧主干。

```bash
set -euo pipefail
git fetch origin research/hades-v7
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-v7 FETCH_HEAD
cd ../tav-v7
git lfs pull --include="results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export V7_WORLD=results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt
echo "604278a951737edc87a97be99b28f4414ad9ca947f91f67a968503632bf491d8  $V7_WORLD" | sha256sum -c -
git rev-parse HEAD
```

复用已有 PyTorch 环境，CPU 依赖列于 `requirements-cpu.txt`。本次用 Python 3.12、PyTorch 2.8.0 CPU。先测试随分支发布的三头推理，无须下载 Qwen 或 EPIC 原媒体。

```bash
bash scripts/train_v7.sh check
bash scripts/train_v7.sh predict --event 1 "open fridge" --event 2.7 "take milk"
```

输入同一视频中按结束时间排序的英文动作描述，最多读取最后六条，输出 13 类概率。示例的第一名为 close，云端概率约 0.3965。可直接使用 `tav_jepa.event_forecast.event_probabilities` 接收编码后的特征。线上使用 `AdaptivePrior` 时，每段视频新建一份状态，传入冻结概率的对数，只有在收到获准使用的真实标签后才调用 feedback。无标签时可以 expire 丢弃过期票据，不要用模型预测充当标签。

## 2. 复现实验

确认有权使用 EPIC、AI2 ARC 和 Qwen 的公开材料。默认校验本地文件，加 `--download` 才下载缺失项。下载时留出至少 3 GiB 可用空间。准备脚本临时读取 ARC 官方压缩包，只提取 Challenge 的 Train 与 Dev。已存在但校验失败的文件不会被覆盖。EPIC 标注如有版本变化，按记录匹配旧版本。其余命令均使用本地权重，无需执行模型仓库的远程代码。

```bash
python -m pip install "transformers==4.57.6" safetensors
export V7_OUT="runs/v7_$(date +%Y%m%d_%H%M%S)"
python scripts/prepare_v7.py --root "$V7_OUT" --download
bash scripts/train_v7.sh cache
bash scripts/train_v7.sh replay
bash scripts/train_v7.sh events
bash scripts/train_v7.sh arc
bash scripts/train_v7.sh demo
bash scripts/train_v7.sh summary
```

- `cache` 单独编码每条描述。可选 `V7_DEVICE=cuda` 仅改变小型 Qwen 设备。原云端缓存使用 CPU BF16。只复核现有部署权重时，准备好官方 train.csv 和主干，运行下面两行即可，无需完整下载。
- `events` 每种子拟合 14 个方案。输出 `reader.pt` 为训练人员选中的方案，可能依赖 Qwen。`mean_d.pt` 是蒸馏均值头，部署不需 Qwen。只读验证结果评估，勿据此调整选择门槛。
- `arc` 跑两个精度的同题对照。若中断，保留原评分 JSON 并重跑本步骤，会从完整批次续跑。不要拼接精度、模型或批量不同的结果。INT8 需要支持 oneDNN 的 PyTorch CPU。
- `summary.json` 汇总离线结果，`replay.json` 使用新训练的头，`packaged_replay.json` 使用随仓库发布的头。保留各次运行日志。新目录或不同软件版本的文件哈希可能变化。

```bash
python scripts/encode_events.py --csv "$V7_OUT/train.csv" --world "$V7_WORLD" --out "$V7_OUT/native.pt"
bash scripts/train_v7.sh replay
```

上面两行是单独复核路径，完成 cache 后无需重复编码。

## 3. 真实音视频复核

使用有权访问的 EPIC 原始媒体，按原目录结构只读挂载到 `data/raw`。检查 GPU 与解码器，用独立目录进行三种子、两组各 400 步配对训练。screen 需要 CUDA，目标显存上限为 7.2 GiB。原型库从训练历史建立，按 completed 离线时间假设运行。两个配置都接入 V6 搜索，权重预算为 3。无媒体、无 CUDA 或显存不足时记录缺失项，不得用合成媒体替代实测。

```bash
export V7_QWEN="$V7_OUT/qwen"
export V7_OUT="runs/v7_real_$(date +%Y%m%d_%H%M%S)"
python -c 'import torch; print(torch.cuda.get_device_name(0))'
bash scripts/train_v7.sh screen
PYTHONPATH=src:scripts python -c 'import json,os; from pathlib import Path; from summary_v7 import tri; p=Path(os.environ["V7_OUT"]); (p/"tri.json").write_text(json.dumps(tri(p/"tri"),indent=2))'
```

报告逐模态消融、错位预测减正常预测的误差、旧方法对比、参与者差异、显存峰值与训练时间。若打乱预测时刻没有恶化、其他模态退化或信号难以复现，保留旧模型。不要自动合并到主分支。

## 4. 单独评测同代 9B 参照

尚未核实名为 Qwen3.5-8B 的官方版本。若实机已有 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 权重、支持该模型的独立新版 Transformers 环境和足够显存，设置 `QWEN35_DIR` 指向本地目录，`ARC_ROOT` 指向包含 Train.jsonl 与 Dev.jsonl 的缓存目录。此分支在云端未能实测。9B 的 BF16 权重本身就超过 7.2 GiB，避免在低显存设备上强行运行。

```bash
python scripts/score_arc.py --model "$QWEN35_DIR" --dev "$ARC_ROOT/Dev.jsonl" \
  --device cuda --batch 1 --out "$ARC_ROOT/q35_9b.json"
python scripts/arc_reader.py --world "$V7_WORLD" --train "$ARC_ROOT/Train.jsonl" \
  --dev "$ARC_ROOT/Dev.jsonl" --scores "$ARC_ROOT/q35_9b.json" --out "$ARC_ROOT/compare_9b"
```

输出的 lm 和 jepa 分别是参照与原生读出，combined 依赖参照模型，不可用于主张 JEPA 达标。ARC 开发集仅用于诊断。完整验收还需要新的独立语言理解、推理、视觉题集，在同题同预算下比较两者，并单独检查音视频预测与长期遗忘。

## 5. 真实音视频的六句台词匹配

复用第 1 节的主干，读取 [研究说明、候选集与数据许可](reports/CREMA_V7.md)。无需 Qwen 或 EPIC 视频。先确认可按数据许可使用素材。若只测试自己的本地文件，指定至少 1.28 秒、包含候选台词的文件即可。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/crema_predict.py --clip "$LOCAL_CLIP"
```

`--route audio` 只读取音轨，`--route video` 只读取画面，`--blend` 在两种输入齐全时使用探索性加权方案。无相应媒体流时用默认 auto 路由。分数只用于排序。它会从六个句子中选一个，即使内容不属于其中任何一个。

按以下命令复核完整实验。下载约 170 MiB，文件逐一校验 SHA-256。已具备对应 FLV 文件时只需指定 CREMA_DIR，跳过 download。脚本拒绝在旧训练目录上重跑。

```bash
export CREMA_DIR=runs/crema_raw
export CREMA_OUT="runs/crema_$(date +%Y%m%d_%H%M%S)"
bash scripts/train_v7_match.sh download
bash scripts/train_v7_match.sh verify
bash scripts/train_v7_match.sh run
python scripts/crema_predict.py --head "$CREMA_OUT/matcher.pt" --clip "$CREMA_DIR/1048_DFA_ANG_XX.flv"
```

阅读 development.json、report.json 与逐人结果。已有验证使用过这两组演员，继续迭代需另留演员以及新台词，单独比较是否能泛化到训练时没见过的文本。不要把六选一结果直接与 Qwen 的开放式评测分数比较。

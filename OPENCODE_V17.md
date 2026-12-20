# OpenCode 任务书 · HADES V17

请执行第一阶段 CPU 复核，生成报告和压缩包后停止。当前研究结论见 [V17 报告](reports/HADES_V17.md)。不要修改旧工作区、已有运行目录、模型权重和部署，不自动开始 GPU 训练，不上传媒体或缓存。

## 1. 独立工作区与环境

在之前的仓库根目录激活上次成功的 Python 环境。先记下该仓库的绝对路径。如果已有 V17 工作树，直接使用它并核对提交。否则按以下步骤建立新工作树。保留未提交的工作。

```bash
OLD_REPO="$PWD"
git fetch origin research/hades-v17
git worktree add --detach ../tav-hades-v17 FETCH_HEAD
cd ../tav-hades-v17
export PYTHONPATH=src:scripts:tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
python -m pytest -q tests/test_v1[2-7]*.py
```

使用本机实际路径，确认运行目录含 downstream/control 和 downstream/candidate。上次使用的目录如下。

```bash
OLD="$OLD_REPO/runs/v16_20261220_141444"
CLIPS="$HOME/JEPA_Assets/V15/crema_clips"
QWEN="$HOME/JEPA_Assets/V15/qwen2.5-0.5b-instruct"
OUT="$PWD/runs/v17_cpu_$(date +%Y%m%d_%H%M%S)"
```

若旧目录已迁移，从原项目或备份中找到完整目录。优先复用 V13 的 targets 文件，须含 manifest、table 及对应 96 维 Qwen 嵌入。可用 `--labels /绝对路径/targets.pt` 替代下面的 `--qwen "$QWEN"`。缺少 Qwen 和标签时可去掉该参数，仅完成 CREMA。缺少特定缓存就记录缺项，不使用模拟结果填补。

## 2. 默认 CPU 实验

```bash
python scripts/v17_local.py --previous "$OLD" --clips "$CLIPS" --qwen "$QWEN" --out "$OUT"
```

只读取可信的原运行目录。脚本在每套世界的 downstream 目录中按来源摘要和模式发现 gzip 缓存。CREMA 双方的观测目标、历史复制值必须逐元素一致。每套世界训练 10 组轻量读出、每组 3 个种子。EPIC 分别比较文字、JEPA、组合、液态记忆和可用的三模态张量特征。脚本不会加载 560M 的 model.pt。若只有一个世界的缓存，可单独用 `scripts/v17_reader.py --cache ... --clips ... --out 新目录`，禁止伪造来源哈希。

可选的单片段推理如下。只读取前 800 毫秒。它是封闭六选一模型。

```bash
python scripts/v17_predict.py --clip "$CLIPS/1048_DFA_ANG_XX.flv"
```

## 3. 输出和停止

保留整个 OUT。将代码提交号、命令、实际输入哈希和环境版本写入 OUT。生成中文 REPORT.md，按每套世界列出 copy、frozen、raw、challenger 以及选中的路线，分别报告短句命中、音视频未来成对胜率、MSE、各演员结果、任务间的取舍。列出 EPIC 的 held_all_three、held_present、removed、shift 和 passes_guard。明确区分验证数据、复核数据和模拟数据。不要根据验证结果重新挑选种子。只把 JSON、日志和报告打成单独的分享包，模型、媒体和原始缓存留在本机。

```bash
git rev-parse HEAD > "$OUT/revision.txt"
python - "$OUT" <<'PY'
import sys,zipfile
from pathlib import Path
p=Path(sys.argv[1])
with zipfile.ZipFile(str(p)+'-summary.zip','x',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(p.rglob('*')):
        if f.is_file() and f.suffix in {'.json','.md','.txt','.log'}:
            z.write(f,f.relative_to(p))
PY
```

在此停止。下面的显卡实验仅用于后续单独研究。

## 4. 可选 GPU 对照，默认不执行

当前小模型的排序项没有过关。若以后要验证它能否迁移到大模型，先恢复 CUDA 可见性，确认原视频缓存、分词器、真实媒体路径和工作树内的 data 路径可用。训练依赖原运行目录的 onsets.pt 和 control/model.pt，各自有摘要校验。至少留出 6 GiB 磁盘。

```bash
unset CUDA_VISIBLE_DEVICES
python scripts/v17_pair.py --previous "$OLD" \
  --video-cache "$HOME/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt" \
  --out "runs/v17_pair_$(date +%Y%m%d_%H%M%S)" --steps 160
```

先做 4 步显存探测，随后同一初始权重、相同学习率和窗口顺序分别跑 160 步。两组均有残差控制、记忆、两步纠错、张量项、Qwen 监督、遮蔽、按真实运动强度回放和几何正则。仅 rank 组给匹配排序损失非零权重。输出 comparison.json，检查与初始模型、另一组和复制基线的差异。即使 worth_replication 为真，也只说明值得重复，不得自动替换部署。


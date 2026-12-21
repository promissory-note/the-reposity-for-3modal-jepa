# OpenCode 任务单 · HADES V18 三模态 JEPA GPU 续训

在原训练电脑上直接执行下方 Bash。先读取 [实验依据和验收标准](reports/HADES_V18.md)。本轮使用 CUDA，保留原有部署、所有分支及历史运行目录。独立工作树内执行常规回归、完整模型初始化检查、三模态 GPU 预检、基线测量、训练、锁定后验证、归档。默认运行一组候选。可在开始前导出 `MATCHED=1` 追加同起点、同上限的固定方案对照，会多跑一轮训练。若有两轮预算，推荐追加对照。

## 一次性执行

在已安装 PyTorch、bitsandbytes、Git LFS、FFmpeg 与项目依赖的 Linux 原训练机执行。若路径移动，只调整绝对路径。优先使用原项目的虚拟环境。保持已分配的 GPU 设置，若继承上轮空的 CUDA_VISIBLE_DEVICES 则清除。不要在正在训练的旧工作树中切分支。

```bash
set -euo pipefail
export PATH="$HOME/miniconda3/envs/tav-jepa-c/bin:$PATH"
if [[ "${CUDA_VISIBLE_DEVICES-unset}" == "" ]]; then unset CUDA_VISIBLE_DEVICES; fi
export OLD="${OLD:-$HOME/Documents/tav-hades-v16}"
cd "$OLD"
export OLD="$PWD"
export PREVIOUS="${PREVIOUS:-$OLD/runs/v16_20261220_141444}"
export RECOVERY="${RECOVERY:-$OLD/runs/v16_1_target_20261220_212411}"
export VIDEO_CACHE="${VIDEO_CACHE:-$HOME/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt}"
export CLIPS="${CLIPS:-$HOME/JEPA_Assets/V15/crema_clips}"
export QWEN="${QWEN:-$HOME/JEPA_Assets/V15/qwen2.5-0.5b-instruct}"
for p in "$PREVIOUS/onsets.pt" "$PREVIOUS/downstream/control" "$PREVIOUS/downstream/candidate" \
  "$RECOVERY/candidate/model.pt" "$RECOVERY/downstream/candidate" "$VIDEO_CACHE" "$CLIPS" "$QWEN/model.safetensors"; do
  [[ -e "$p" ]] || { echo "缺少 $p" >&2; exit 1; }
done
nvidia-smi
git fetch origin research/hades-v18
TREE="$(dirname "$OLD")/tav-hades-v18-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$TREE" FETCH_HEAD
cd "$TREE"
git rev-parse HEAD
git lfs pull --include="results/hades_v9_pilot/A_cosine_s42/model.pt"
python - <<'PY'
from pathlib import Path
import os, json
old = Path(os.environ["OLD"])
roots = [old, Path.home() / "Documents/TAV-JEPA-C"]
paths = {Path("data/processed/stage17_epic_tokenizer.model")}
for line in Path("data/real/stage26_trainval.jsonl").read_text().splitlines():
    row = json.loads(line)
    for k in ("video_path", "original_audio_path", "narration_audio_path"):
        if row.get(k):
            paths.add(Path(row[k]))
for p in sorted(paths):
    if p.is_absolute() or ".." in p.parts or p.parts[0] != "data":
        raise ValueError(p)
    if p.is_file():
        continue
    src = next((root/p for root in roots if (root/p).is_file()), None)
    if src is None:
        raise FileNotFoundError(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.symlink_to(src.resolve(strict=True))
print("本地素材和分词器检查通过", len(paths))
PY
export OUT="$TREE/runs/v18_$(date +%Y%m%d_%H%M%S)"
bash scripts/v18_local.sh
cat "$OUT/REPORT.md"
python -m zipfile -t "$OUT-metrics.zip"
printf '完整目录 %s\n结果压缩包 %s\n' "$OUT" "$OUT-metrics.zip"
```

## 运行与交付

- 完整流程默认最多 7200 个优化步，每 200 步搜索一次。先做独立的 18 步 CUDA 预检，不继承预检权重。连续 6 次未改进会提前停止。只为排错可在执行前设 `export STEPS=160 EVERY=40`，这会按比例缩短所有阶段，不能当成完整实验。
- 8 GB 显存按单样本、BF16、AdamW8bit、激活检查点配置。训练进程对 PyTorch 分配器设置 7.2 GiB 上限，训练步后空闲低于 512 MiB 就停。缓存生成和其他进程的显存开销另计。先留至少 10 GiB 磁盘空间，运行对照建议额外留 6 GiB。预检不能保证后续所有批次都能容纳。
- 开跑后检查 `probe/run.json` 和 `train/steps.jsonl`。若出现 OOM、非有限梯度、哈希不匹配或缺失原始缓存，停止并保留已生成内容，记录确切报错和最后成功的步骤。只调整数据实际位置或释放显存后用新目录重试。不要删除已有结果、绕过校验、降低模型参数量或用演示数据替代正式训练。
- 返回提交号、运行路径、峰值显存、停止步数、最佳步数、三模态齐全的样本数、三路有效秩与移除各模态后的误差变化、音视频配对与 MSE、语义分、守门和验证拒绝原因。若有固定续训对照，检查样本流摘要和步数是否相同。不同步只能描述，不能归因。
- 保留整个 `$OUT`，包括 `train/candidate.pt`、`train/locked.json`、`train/guard.json`、`train/validation.json`、`before`、`after` 和 `REPORT.md`。候选是权重导出，未包含中断时的优化器和队列状态。只交付校验过的 `$OUT-metrics.zip` 及报告路径。包内只含 JSON、JSONL、Markdown 和 TXT，不含权重、原始媒体或二进制缓存。保留原部署，勿自动提交大文件或素材。

## 独立复验

在新工作树根目录先设 `export PYTHONPATH=src:scripts:tests`。CPU 可以单独执行 `python scripts/v18_train.py --demo --out runs/v18_demo_新编号` 联调。真实小模型试验可用下面的命令复核。确认实验需要另外三批 CREMA-D 演员，若已有素材可移除下载选项。校验文件绑定原始缓存的哈希，重建缓存后使用同一轮新生成的锁定文件。

```bash
python scripts/v18_pilot.py --clips "$CLIPS" --cache "$OUT/small/crema.gz" \
  --slow --out "$OUT/pilot-recheck.jsonl"
python scripts/v18_confirm.py --world results/hades_v9_pilot/A_cosine_s42/model.pt \
  --cache "$OUT/small/crema.gz" --lock "$OUT/before/V13-backbone/crema/locked.json" \
  --clips "$OUT/public_clips" --download --device cuda --out "$OUT/recheck"
```

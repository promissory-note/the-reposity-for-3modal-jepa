# 交给 OpenCode 的 HADES V12 任务书

请在原仓库的可用 Python 环境执行本文件，先阅读[实验报告](reports/HADES_V12.md)。首要任务是用已有授权的 EPIC-KITCHENS 媒体跑真实同步三路。缺一项就记录对应任务受阻的原因，继续其他可执行的部分。不要修改旧工作树或自动替换模型，保留失败和跳过记录。无需 C++ 或在线 API。

## 1. 独立工作树与校验

以下使用同一 Bash 会话。若已经在干净的 V12 工作树，跳过创建工作树步骤。工作树名重复时换新名。先定位旧目录中的 Qwen、视频和音视频样本。可用 Python 3.12，PyTorch 2.8.0、Transformers 4.57.6，CPU 或兼容本机 CUDA 的 PyTorch。缺少依赖时用独立虚拟环境补齐 `requirements-cpu.txt`、`transformers==4.57.6`、`safetensors`，保留适配本机的 PyTorch。

```bash
set -euo pipefail
OLD=$(pwd -P)
git fetch origin research/hades-v12
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-v12 origin/research/hades-v12
cd ../tav-v12
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WORLD=results/hades_v9_pilot/A_cosine_s42/model.pt
git lfs pull --include="$WORLD"
echo "f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89  $WORLD" | sha256sum -c -
sha256sum -c reports/v12/SHA256SUMS
OUT="runs/v12_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
git rev-parse HEAD >"$OUT/revision.txt"
python -m pip freeze >"$OUT/packages.txt"
bash scripts/test_core.sh 2>&1 | tee "$OUT/core.log"
bash scripts/run_v12.sh demo "$OUT/demo"
```

合成数据应出现 18 个窗口，三路均有观测，`race/report.json` 和 `audit.json` 都应生成。云端核心测试 265 通过，11 跳过。合成数据的准入失败符合预期。Git LFS 若只拉到指针，不要跳过摘要校验。

## 2. 真实 EPIC 三路

只需 V9 A 和本地 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 的 tokenizer、配置与 safetensors 文件。优先找到之前的 V7 教师目录，核对 `model.safetensors` 的 SHA-256。下面按原工作树常用目录举例，实际位置不同时先改路径。仅在新工作树里补一个缺失的媒体链接。原始清单使用相对于仓库根目录的路径。

```bash
export QWEN="$OLD/runs/v7/qwen"
echo "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  $QWEN/model.safetensors" | sha256sum -c -
export MANIFEST=data/real/stage26_trainval.jsonl
mkdir -p data/raw
if [[ ! -e data/raw/EPIC-KITCHENS-100 && -d "$OLD/data/raw/EPIC-KITCHENS-100" ]]; then
  ln -s "$OLD/data/raw/EPIC-KITCHENS-100" data/raw/EPIC-KITCHENS-100
fi
python - <<'PY'
import json,os,pathlib,torch
rows=[json.loads(s) for s in open(os.environ["MANIFEST"])]
files={r[k] for r in rows for k in ("video_path","original_audio_path") if r.get(k)}
missing=[x for x in sorted(files) if not pathlib.Path(x).is_file()]
print(len(rows),"windows",len(files),"media",len(missing),"missing",missing[:3])
print(torch.__version__,torch.cuda.is_available())
assert len(rows)==501 and files and not missing
PY
DEVICE=$(python -c 'import torch;print("cuda" if torch.cuda.is_available() else "cpu")')
DEVICE="$DEVICE" BATCH=2 bash scripts/run_v12.sh media "$OUT/media"
```

显存不足时保留日志，在新输出目录使用 `BATCH=1`，仍失败则使用 CPU。设备开关只影响特征编码，选型与拟合在 CPU 进行。批量变化会改变遮蔽位置，需要记录。不要用合成数据填补缺失的真实媒体。没有授权媒体时仍可跑文字任务。

```bash
bash scripts/run_v12.sh text "$OUT/text"
```

## 3. CREMA-D 独立复验

优先查找已校验的片段。参考[子集和许可](reports/CREMA_V7.md)。有权使用且缺少文件时，在下面两个校验命令后附加 `--download` 才会下载缺失样本。若原目录不存在，在新工作树指定空目录。仅调用已发布的预测器不需要 Qwen。

```bash
export CLIPS="$OLD/runs/av"
python scripts/crema_subset.py --dir "$CLIPS" --checksums reports/CREMA_SHA256.json
python scripts/crema_subset.py --dir "$CLIPS" --checksums reports/CREMA_HELD_SHA256.json --confirm
python scripts/v12_predict.py --clip "$CLIPS/1048_DFA_ANG_XX.flv" --calibration balanced \
  --out "$OUT/example.json" >"$OUT/example.log"
bash scripts/run_v12.sh crema "$OUT/speech"
```

示例仅使用前 800 毫秒。可去掉 `--calibration balanced` 保留原输出，也可改用 `--calibration error`。`--protect-history` 仅供全零视频帧表示丢帧的设备使用。新训练产生的时间头和校准文件均绑定同次适配器，不能与随仓库发布的文件混配。

## 4. 交付与判定

每个真实模式自动生成教师或句子原型、缓存、14 候选竞赛、同人错配、流式回放、两种校准和三种子复测。CREMA 还会执行时间检索和相同遮蔽回放。训练耗时包含完整复核，不能用控制器的速度比估算整个任务。若已生成 `cache.gz`，可从 [run_v12.sh](scripts/run_v12.sh) 对应后续行恢复，输出必须使用新目录。不要调低准入标准。

- 核对 `race/selection.json` 中的源权重、人员隔离、预算、准入决策和控制器遗憾值。`race/report.json`、`audit.json`、`repeat.json` 只用于评估。核对各路 MSE、逐格有效样本数、统一与私有秩、同人错配和三种子配对结果。`repeat.json` 是固定配方对照，不会再次选择本地赢家。
- 比较 `error/report.json` 和 `balanced/report.json` 的训练均值与错配误差。检查 `continual/stream.json` 中有无回放的差异。若目标本身有效秩低、错配后没有退化或任一重要模态恶化，单列风险。台词任务另报 `temporal/report.json` 和 `blackout.json`。
- 写出简短中文 `SUMMARY.md`，列出环境、耗时、失败原因、遗漏数据和每项结论。报告和候选保留在本地。可以先打包下列不含媒体、教师缓存或权重的复核材料，在发给仓库前检查路径隐私。不得自动覆盖 V9、V11 或已有结果。

```bash
find "$OUT" -type f \( -name '*.json' -o -name '*.txt' -o -name '*.log' -o -name 'SUMMARY.md' \) \
  -print0 | tar --null -T - -czf "$OUT.review.tgz"
```

# 给 OpenCode 的 HADES V13 任务书

请执行本文件，先跑真实 EPIC 三模态，再跑纯文字和语音。复用本机 V12 整个运行目录，禁止覆盖它。不要读 test 答案、调整门槛、挑选验证集种子或替换默认权重。下面的路径来自 [V12 本机交付记录](https://github.com/promissory-note/the-reposity-for-3modal-jepa/commit/874158fe9570704c9f59e95ab63b24533b765625)。有路径变化就先在本机定位相同资源，缺失的任务单独记录原因，继续其余可执行的任务。

## 1. 从仓库根目录启动

使用同一个 Bash 会话。若已在 V13 版本则略过新工作树步骤。保留现有 PyTorch 和显卡驱动。已有缓存时训练小网络只用 CPU，无须下载主干或重新解码 EPIC。

```bash
set -euo pipefail
git fetch origin refs/heads/research/hades-v13:refs/remotes/origin/research/hades-v13
NEW="../tav-v13-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$NEW" origin/research/hades-v13
cd "$NEW"
export PATH="/home/promissory/miniconda3/envs/tav-jepa-c/bin:$PATH"
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export V12=/home/promissory/Documents/tav-hades-v12/runs/v12_20261218_1534
export CLIPS=/home/promissory/Documents/tav-hades-v12/runs/v12_crema_clips
export QWEN=/home/promissory/Documents/tav-hades-v8/runs/hades_v9_pilot/qwen_data/qwen
export MANIFEST=data/real/stage26_trainval.jsonl
export OUT="$PWD/runs/v13_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
git rev-parse HEAD | tee "$OUT/revision.txt"
python -c 'import sys,torch,transformers;print(sys.executable,torch.__version__,transformers.__version__)'
sha256sum -c reports/v13/SHA256SUMS | tee "$OUT/checks.log"
bash scripts/test_core.sh 2>&1 | tee "$OUT/core.log"
python scripts/v13_smoke.py 2>&1 | tee "$OUT/synthetic.log"
```

合成检查只验证完整流程。机器环境不同可出现不同跳过数。云端 CPU 核心测试 282 通过、11 跳过。若要另建环境，可用 Python 3.12、requirements-cpu.txt、transformers==4.57.6 和 safetensors。检查日志里的错误，切勿把合成成绩计入真实数据结果。

## 2. 训练与对照

检查 `$V12/{media,text,speech}/cache.gz`、各自的 `race/selection.json` 和对应的适配器。media 与 speech 用本次选中的 best，text 固定用 full，另外 speech 需要 `temporal/temporal.pt`。脚本会校验配对关系。GitHub 上的交付摘要不能当缓存。下面的任务分段执行，每次重试换新输出名，失败时保留日志。

```bash
echo "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  $QWEN/model.safetensors" | sha256sum -c -
python scripts/v13_targets.py --qwen "$QWEN" --manifest "$MANIFEST" --out "$OUT/labels.pt" 2>&1 | tee "$OUT/labels.log"
export LABELS="$OUT/labels.pt"
bash scripts/run_v13.sh "$V12" "$OUT/media" media
bash scripts/run_v13.sh "$V12" "$OUT/text" text
bash scripts/run_v13.sh "$V12" "$OUT/speech" speech
```

若某个旧缓存或对应权重丢失，按 [V12 任务书](OPENCODE_V12.md) 的第 1 至 3 节准备 LFS 主干及只读媒体链接，单独重建缺失那一路。以 media 为例，在新目录执行 `DEVICE=cuda BATCH=2 bash scripts/run_v12.sh media "$OUT/rebuilt/media"`，然后执行 `bash scripts/run_v13.sh "$OUT/rebuilt" "$OUT/media_retry" media`。纯文字用 `bash scripts/run_v12.sh text "$OUT/rebuilt/text"`，语音用 `bash scripts/run_v12.sh crema "$OUT/rebuilt/speech"`。记录重建原因和实际 batch。缓存生成后不要混用其他目录的权重。若 Qwen 缺失，语音已有缓存时仍可单独训练语音。

## 3. 可选的独立复验

以下使用随仓库发布的固定权重。本机有权限使用 [CREMA-D](reports/CREMA_V7.md) 时，可复核演员 1064 至 1079 的 192 个片段。片段已经齐全时把 `--dir` 指向已有目录并省去 `--download`。新演员只作复验。不要用这些成绩选择训练参数。

```bash
export WORLD=results/hades_v9_pilot/A_cosine_s42/model.pt
git lfs pull --include="$WORLD"
echo "f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89  $WORLD" | sha256sum -c -
python scripts/v13_predict.py --clip "$CLIPS/1048_DFA_ANG_XX.flv" --out "$OUT/example.json"
python scripts/v13_holdout.py --dir "$OUT/new_clips" --download --out "$OUT/held.pt"
python scripts/v13_confirm.py --cache "$OUT/held.pt" --out "$OUT/confirm.json"
python scripts/v13_future_check.py --dir "$OUT/new_clips" --out "$OUT/future_confirm.json"
```

有旧版 V8 语料时，可按 [V11 任务书](OPENCODE_V11.md) 找到包含 Train.jsonl、Dev.jsonl、Blind.jsonl、sci.zip 和 book.zip 的 ROOT 目录与 CommonsenseQA 开发文件 CSQA。运行 `python scripts/v13_reason.py --root "$ROOT" --csqa "$CSQA" --out "$OUT/reason"`。缺少 CSQA 时省略对应参数。无须新下载教师来运行问答。

## 4. 汇报与保留

1. 将真实媒体和文字的事件覆盖率、每路胜率、仅完整事件、同人错位、三种子均值和 decision 写入 SUMMARY.md。对比真实三路与纯文字时报告各自窗口数，窗口不同不可直接归因于某个模态。
2. 报告 future 的原始与中心化胜率、Top-1 分子分母、预测有效秩、训练均值误差、每路 MSE 和 guard。若检测到 V12 已准入的校准文件，另列 calibrated 的对照。语音报告反转和去掉特征的结果。对照 [云端报告](reports/HADES_V13.md) 列出差异、失败和跳过原因。
3. 在电脑上完整保留 V12、V13 的所有目录。将 SUMMARY.md 放在 `$OUT` 下。下列命令另外生成可供审阅的小包，不含原媒体、标签、Qwen、特征缓存、环境包列表和下载内容。先检查日志里有无私人路径与密钥。未经用户确认不要对外发布。

```bash
(
  cd "$OUT"
  find . -type f \( -name '*.json' -o -name '*.log' -o -name 'revision.txt' -o -name 'SUMMARY.md' -o -name 'inputs.sha256' -o -name 'events.pt' -o -name 'future.pt' -o -name 'choice.pt' -o -name 'speech.pt' -o -name 'phonetic.pt' \) ! -path './rebuilt/*' ! -path './new_clips/*' -print0 | sort -z | tar --null -T - -czf "$OUT.review.tar.gz"
)
tar -tzf "$OUT.review.tar.gz"
sha256sum "$OUT.review.tar.gz"
```

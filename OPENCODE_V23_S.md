# 给 OpenCode 的本机任务

只执行这里的固定流程。使用原 V23-T 两份末步 model.pt 和原 H4 缓存，先核对 V23-R，再做 V23-S 的双向配对。禁止修改原模型、重训主干、启用持续学习、动用 guard 或 validation、下载模型、写 REMOTE_RUN.json 或自动推送 Git。出现异常、文件不完整、来源不符、GPU 忙或显存不足就停下并给出脱敏错误，不杀进程，不替换权重。既有工作树和原输出全部保留。

## 1. 找到旧文件

在原 Git 仓库使用 Bash。按 [V23-R 第 1 节](OPENCODE_V23_R.md) 找到本机原始 JOB 目录并设为绝对路径。自行核对两份模型、缓存、audit10、V23 审计和原任务的路径变量。若已成功跑完 R，将 RDIR 设为其输出根目录，里面应保留 fixed、adapt 和两个 zip，以及 adapt 中的两个 gate.pt。如从未跑过 R，先 unset RDIR。若 R 只完成了一部分，先查错误并停止。若已有 symmetric-metrics.zip，核对完整性后直接交付，禁止覆盖。不要将 GitHub 的报告目录当作 JOB。

```bash
set -euo pipefail
umask 077
: "${JOB:?absolute original V23-T JOB}"
export JOB
# 仅在核验过 paths.sh 全为自己保存的路径变量后使用。否则依照原任务导出同名变量。
if test -f "$JOB/paths.sh"; then source "$JOB/paths.sh"; fi
unset ARM STEPS SEED EPOCHS PAUSE_AT OUT
export AUDITT="${AUDITT:-$JOB/audit10}"
export V21_PYTHON AUDIT23 OLD ANCHOR CACHE21
test -s "$JOB/t0-s43-n800/model.pt"
test -s "$JOB/t3_only-s43-n800/model.pt"
test -s "$AUDIT23/audit.json"
test -s "$AUDITT/segments.json"
test -x "$V21_PYTHON"
nvidia-smi
git fetch --no-tags origin refs/heads/research/hades-v23-s-av
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor 4075b3ff2f55e9093f4d61a256e0cc25a5f8f880 "$REV"
SDIR=$(mktemp -d "$HOME/jepa-v23s-XXXXXXXX")
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$SDIR/src" "$REV"
cd "$SDIR/src"
test ! -e REMOTE_RUN.json
printf '%s\n' "$REV" > "$SDIR/revision-s.txt"
df -h "$SDIR"
bash scripts/v23s_local.sh test 2>&1 | tee "$SDIR/tests-s.log"
```

## 2. 串行复核

同一 Bash 会话中执行。已有 RDIR 时不重复运行 R。首次运行时 fixed 只做推理，adapt 仅拟合小读出头，两个阶段都不更新原模型。确认 GPU 空闲之后再执行。

```bash
if test -z "${RDIR:-}"; then
    export RDIR="$SDIR"
    printf '%s\n' "$REV" > "$RDIR/revision.txt"
    bash scripts/v23r_local.sh test 2>&1 | tee "$RDIR/tests-r.log"
    OUT="$RDIR/fixed" bash scripts/v23r_local.sh fixed 2>&1 | tee "$RDIR/fixed.log"
    OUT="$RDIR/adapt" bash scripts/v23r_local.sh adapt 2>&1 | tee "$RDIR/adapt.log"
else
    export RDIR
fi
for stage in fixed adapt; do
    test -s "$RDIR/$stage/result.json"
    "$V21_PYTHON" -m zipfile -t "$RDIR/$stage-metrics.zip"
done
test -s "$RDIR/adapt/t0-gate.pt"
test -s "$RDIR/adapt/t3_only-gate.pt"
bash scripts/v23s_local.sh frozen 2>&1 | tee "$SDIR/symmetric.log"
"$V21_PYTHON" -m zipfile -t "$RDIR/symmetric-metrics.zip"
cat "$RDIR/symmetric/REPORT.md"
```

## 3. 交付后停止

返回 SDIR、RDIR 的本地位置和中文结论。仅把 revision-s.txt、fixed-metrics.zip、adapt-metrics.zip、symmetric-metrics.zip 交给用户。权重、路径文件、视频、标注和原始日志仅在本机保留。在用户另行授权之前不要上传。

按 [判读规则](docs/V23_S.md) 分开汇报视频、音频、文字。主看第 4 秒，附第 1 秒和可用的第 10 秒。先核对 R 的 MSE 与辨别率，再看 S 中同题配对变化，尤其是 adaptive 对 adaptive_no_delta，original 对 copy、mean、without_text。列出有效题数、人数、逐人方向、翻对及翻错数量。没有合格题目就说明覆盖不足，禁止降低间隔或把空值当作零。分清冻结编码器、简单平滑与 JEPA 贡献。不要启动下一轮。

## 4. 变化量核对

若已执行原版 V23-S，不要重复执行，先交付已有结果，标明是否含变化量。本分支把新指标并入原来的 frozen 步骤，共用同一次前向。按 [说明](docs/V23_S_AV.md) 单独报告第 1、4 秒 video_change 和 audio_change 的配对率、pair_skill、pair_skill_macro 及每人方向。copy 应为 50% 和零增益，若真实差分无能量，增益为空。只在有实际配对时核验。第 10 秒只有单个汇总，不做这项检查。本机无需运行云端 CREMA-D 对照。

# V23-R 本机任务

目标是用已训练好的 T0 和 T3_only 各 800 步的末步权重，分清历史平滑和 JEPA 修正量各有多大贡献。先看 [设计与现有证据](docs/V23_R.md)。本轮只有两个小实验，按 fixed、adapt 顺序串行执行。不要做 4000 步训练，不要改 H4 缓存、启动持续学习、访问 guard 或 validation、下载外部权重、推送 Git 或写 REMOTE_RUN.json。

## 1. 定位旧任务

在原 Git 仓库用 Bash，查找包含以下文件的上轮 JOB。请自行从已有任务日志和本机目录核对，并将这个目录的绝对路径赋给 JOB。不要使用仅从 GitHub 下载的报告目录。

- `t0-s43-n800/model.pt` 和 `t0-s43-n800/result.json`
- `t3_only-s43-n800/model.pt` 和 `t3_only-s43-n800/result.json`
- `audit10/segments.json` 和 `audit10/coverage.json`
- 自己生成的 `paths.sh`，或等效的 V21_PYTHON、AUDIT23、OLD、ANCHOR、CACHE21、AUDITT 环境变量

优先执行 `find "$HOME" -type f -path '*/t3_only-s43-n800/model.pt' -print`。若在其他数据盘，查上一轮日志。缺失原文件先报告，不能用 best.pt、其他轮次或随机初始化替代。确认 GPU 空闲，不要杀进程。

## 2. 取得新代码并复测

只使用自己核验过的上一轮本机 paths.sh，里面只能有本机生成的路径变量。找不到该文件时根据任务日志导出同名环境变量，跳过 source 那一行。须保留原工作树。

```bash
set -euo pipefail
umask 077
: "${JOB:?V23-T 原始 JOB 绝对路径}"
source "$JOB/paths.sh"
unset ARM STEPS SEED EPOCHS PAUSE_AT OUT
test -f "$JOB/t0-s43-n800/model.pt"
test -f "$JOB/t3_only-s43-n800/model.pt"
test -s "$AUDIT23/audit.json"
test -s "$AUDITT/segments.json"
test -x "$V21_PYTHON"
git fetch --no-tags origin refs/heads/research/hades-v23-r
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor 9df56d6f4d4f12e81efcf5054f64c72d692590b4 "$REV"
export RDIR=$(mktemp -d "$HOME/jepa-v23r-XXXXXXXX")
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$RDIR/src" "$REV"
cd "$RDIR/src"
test ! -e REMOTE_RUN.json
printf '%s\n' "$REV" > "$RDIR/revision.txt"
echo "$RDIR"
df -h "$RDIR"
nvidia-smi
bash scripts/v23r_local.sh test 2>&1 | tee "$RDIR/tests.log"
OUT="$RDIR/fixed" bash scripts/v23r_local.sh fixed 2>&1 | tee "$RDIR/fixed.log"
```

fixed 只读模型，按 SHA 核验，7 组读出共用每批的一次前向。对照原先 341 个窗口、205 对问题、5 位参与者。原模型逐秒视听误差及辨别率须与旧报告一致，否则程序报错。原 458 窗口综合分没有重算。出现错误、OOM、锁忙、校验失败、GPU 资源冲突时停止并返回脱敏错误，不降低阈值或覆盖原目录。

## 3. 只拟合小读出头

仅在上节成功后运行。保留固定模型，两个对照头分别做 CPU 拟合，主干仅做推理。该任务不更新原 JEPA、Qwen 或持续学习状态。

```bash
OUT="$RDIR/adapt" bash scripts/v23r_local.sh adapt 2>&1 | tee "$RDIR/adapt.log"
for stage in fixed adapt; do
    "$V21_PYTHON" -m zipfile -t "$RDIR/$stage-metrics.zip"
done
cat "$RDIR/adapt/REPORT.md"
```

## 4. 停止与交付

在 RDIR 保留所有结果，交给用户 `revision.txt`、`fixed-metrics.zip`、`adapt-metrics.zip` 及中文结论。zip 只含 REPORT.md 和 result.json，权重仅保留本地。不要自动开始下一阶段。

第 4 秒是主分析点，同时列第 1 秒和可用的第 10 秒。分别比较 adaptive 与 history_gate、adaptive_no_delta、original、mean、copy 的误差与辨别率。报告视频、音频各自结果、五位参与者方向、等权均值与窗口均值、同一批辨别题上的误差。只降 MSE 或只在一个人身上改善，先判作证据不足。不能用本轮说明已达到通用智能目标。

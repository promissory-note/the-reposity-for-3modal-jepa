# 给 DeepSeek / OpenCode 的 V23-S 冻结补测

只补测这一次。原 R 和 S 已完成。保留原目录和权重。不要运行原版 S、重做 fixed/adapt、训练模型、打开持续学习、使用 guard 或 validation、创建 REMOTE_RUN.json 或推送 Git。[判读说明](docs/V23_RS_REVIEW.md)。

## 定位文件

使用原电脑和 Bash。在原仓库根据上轮任务日志自行定位以下两个本地绝对路径。不要猜测。若已有成功的 motion-metrics.zip，先按末节复核，避免重复。若上次失败，保留现场，报告错误。

- JOB 是原 V23-T 实验根目录，含 t0-s43-n800、t3_only-s43-n800 的 model.pt 和 result.json 以及 audit10。可用 `find "$HOME" -type f -path '*/t3_only-s43-n800/model.pt' -print` 辅助定位。
- RDIR 是完成 R、S 的本机目录，含 fixed-metrics.zip、adapt-metrics.zip、symmetric-metrics.zip 和 adapt 下的 result.json、t0-gate.pt、t3_only-gate.pt。可查找 `find "$HOME" -type f -name symmetric-metrics.zip -print`。仅有 GitHub 的三个包无法运行本项。
- 从核验过的原任务路径记录导出 V21_PYTHON、AUDIT23 和原有 OLD、CACHE21、ANCHOR、AUDITT。自行检查并仅使用路径变量，禁止执行来历不明的文件。用上一轮环境。确认 GPU 空闲，不杀进程。缺文件、资源冲突、校验失败、OOM 等均停止并报告脱敏错误，不能降低标准。

## 复核与补测

在同一个 Bash 会话中执行。优先用用户给定的提交 SHA 校验 REV。先确认此分支来源和脚本。输出进入新目录。保留 CHECK 位置，仅在本机保存完整日志。

```bash
set -euo pipefail
umask 077
: "${JOB:?original JOB}" "${RDIR:?original R and S}" "${AUDIT23:?V23 audit}" "${V21_PYTHON:?original python}"
export JOB RDIR V21_PYTHON AUDIT23 OLD CACHE21 ANCHOR
export AUDITT="${AUDITT:-$JOB/audit10}"
test -x "$V21_PYTHON"
test -s "$AUDITT/segments.json"
test -s "$AUDIT23/audit.json"
nvidia-smi
git fetch --no-tags origin refs/heads/research/hades-v23-s-check
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor 6061b4e3828072416217d852d344a38a527864cd "$REV"
if test -n "${EXPECTED_REV:-}"; then test "$REV" = "$EXPECTED_REV"; fi
CHECK=$(mktemp -d "$HOME/jepa-v23s-check-XXXXXXXX")
export CHECK
printf '%s\n' "$CHECK"
printf '%s\n' "$REV" > "$CHECK/revision-check.txt"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$CHECK/src" "$REV"
cd "$CHECK/src"
test ! -e REMOTE_RUN.json
df -h "$CHECK"
"$V21_PYTHON" -m pytest -q -p no:cacheprovider tests/test_v23s.py tests/test_v23rs_review.py tests/test_v23av.py 2>&1 | tee "$CHECK/tests.log"
bash scripts/v23s_check.sh 2>&1 | tee "$CHECK/check.log"
```

## 验收与停止

在同一工作树内可以只读复核，复核不会加载模型。

```bash
"$V21_PYTHON" -m scripts.v23rs_review "$RDIR" --supplement "$CHECK/motion-metrics.zip"
```

须见 same_pilot_checks_passed 为 true。脚本检查旧包内容、模型与门控、配对布局、旧方法逐人分组正确率和翻转计数、复制对照和变化统计恒等式。旧报告不含每题预测，无法核对每一道题的输出。发生差异时原样保留并报告。

中文汇报第 4 秒为主、第 1 秒为辅。对 T0、T3_only 分列 shared_change、shared_av_control_change、private_video_change、private_audio_change、video_change、audio_change。比较 original、replay、reverse、without_text 的 micro、pair_skill、pair_skill_macro、pair_cos、pair_rms_ratio 和逐人方向。在固定视听输出上再看 adaptive 与 adaptive_no_delta。无能量报缺失。第 10 秒仅核对原有整段指标。

最后交给用户 revision-check.txt 和 motion-metrics.zip。不要上传权重、日志、原始数据或路径文件。不要自动开始后续训练。

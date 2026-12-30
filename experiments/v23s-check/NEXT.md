# 可交给 DeepSeek / OpenCode 的下一轮指令

以下是候选方案。只有在用户明确要求启动实验之后才执行。原仓库、原目录和缓存保留。只跑一个 T0，不动架构、参数量、损失和评分。禁用持续学习和 HADES，不动 guard 或 validation，不提交 REMOTE_RUN.json，不推送 Git。缺文件、GPU 占用、内存或磁盘不足、校验异常时停止并给出脱敏错误。不要删除数据。

## 1. 准备

从上一轮任务记录找出 H4 的 V21_PYTHON、AUDIT23、AUDITT、CACHE21、ANCHOR 等本机绝对路径，核实后导出。KIT 设为这份压缩包解压后的绝对路径，含 budget_probe.py。新工作目录所在盘至少有 18 GiB 可用，建议留 25 GiB。若存在已完成或中断的同项任务先报告，不重复启动。使用 Linux / WSL Bash 和原 CUDA 环境。

```bash
set -euo pipefail
umask 077
: "${V21_PYTHON:?original python}" "${AUDIT23:?V23 audit}" "${AUDITT:?H10 audit}" "${CACHE21:?H4 cache}" "${ANCHOR:?original H4 model}" "${KIT:?unpacked kit}"
export V21_PYTHON AUDIT23 AUDITT CACHE21 ANCHOR KIT
test -x "$V21_PYTHON"
test -f "$KIT/budget_probe.py"
test -s "$AUDIT23/audit.json"
test -s "$AUDITT/segments.json"
test -s "$ANCHOR"
test -s "$CACHE21/index.json"
df -h "$HOME"
nvidia-smi
git fetch --no-tags origin refs/heads/research/hades-v23-s-check
REV=6f5d9e061b3ecb132fa0e45084a5ca40287561ce
git merge-base --is-ancestor "$REV" FETCH_HEAD
WORK=$(mktemp -d "$HOME/jepa-budget-t0-XXXXXXXX")
printf '%s\n' "$WORK"
printf '%s\n' "$REV" > "$WORK/revision.txt"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$WORK/src" "$REV"
cd "$WORK/src"
test ! -e REMOTE_RUN.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONPATH=.:tests:"$KIT" "$V21_PYTHON" -m pytest -q -p no:cacheprovider "$KIT/test_budget_probe.py" tests/test_v23s.py tests/test_v23rs_review.py tests/test_v23t.py::test_resume_and_metrics
```

## 2. 一次新训练，两次冻结测量

确认 GPU 空闲、路径与版本正确。沿用上一步的 Bash 会话。不要直接续训上轮已完成的 800 步任务。新任务设定 2,000 步总预算，第 800 步先暂停测量，这时 best.pt 是唯一观察点，之后恢复同一次训练。新脚本会比对检查点摘要和采样计划。不要在恢复后再补做第 800 步测量。

```bash
set -euo pipefail
unset ARM STEPS SEED EPOCHS PAUSE_AT
export OUT="$WORK/t0-s43-n2000"
ARM=t0 SEED=43 STEPS=2000 PAUSE_AT=800 bash scripts/v23t_local.sh study 2>&1 | tee "$WORK/first.log"
flock -n "$HOME/.jepa-v228m.lock" "$V21_PYTHON" - 800 < "$KIT/budget_probe.py"
test -s "$WORK/t0-motion-800.json"
bash scripts/v23t_local.sh resume 2>&1 | tee "$WORK/second.log"
flock -n "$HOME/.jepa-v228m.lock" "$V21_PYTHON" - 2000 < "$KIT/budget_probe.py"
test -s "$WORK/t0-motion-2000.json"
bash scripts/v23t_local.sh verify "$OUT"
"$V21_PYTHON" -m zipfile -t "$OUT-metrics.zip"
```

这是预定预算对照，不以一次开发集波动决定是否提前停止。若在暂停测量时失败，先保留原始现场。不要绕过哈希检查。脚本只读可信的本机检查点，不要用网上来源不明的权重替换。

## 3. 交付

保留完整工作目录。交付 revision.txt、t0-s43-n2000-metrics.zip、t0-motion-800.json、t0-motion-2000.json。只将这些文件交给用户。不要上传日志、路径、权重或训练数据。到 2,000 步即停。

比较两个 JSON 的 config_digest 和 design，必须相同。以第 4 秒 video_change、audio_change 各自的 original 对 copy、replay、reverse 为主，分别给出 pair_skill、pair_skill_macro、逐人方向、pair_cos、pair_rms_ratio、micro。附第 1 秒与内部各层的结果，及原曲线和损失。比较旧包中相同样本的 adaptive_no_delta 作为纯历史输出参考，不复用旧权重绑定的门控。不同训练进度的 EMA 目标会变化，不能仅凭内部相对分数确定哪个模型更好。

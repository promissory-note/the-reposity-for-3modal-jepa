# 给 DeepSeek / OpenCode 的 V23-D 单轮任务

只在用户交付此任务时执行。D0 已由上传的 T0 结果锁定。只从原锚点新训一次 D1，种子 43，2000 步，第 800 和 2000 步自动评估。不要重跑 T0，不使用 guard、validation、HADES、持续学习或下一阶段。不要修改训练代码、提交 Git、发起远程任务或删除文件。[研究说明](docs/V23_D.md)

## 定位原环境

在原仓库的 Linux 或 WSL Bash 中工作。先检查是否已有 `$HOME/jepa-v23d-*/d1-s43-n2000`，已有完整结果就直接复核，已中断就按末节处理，不重复启动。检查 origin 是 promissory-note/the-reposity-for-3modal-jepa。用上轮 T0 任务记录和本机 V23-T 路径记录查找并导出以下绝对路径。只读路径，不执行未知脚本。

- V21_PYTHON 为原训练用 Python，PyTorch 2.11.0+cu128。CACHE21 为 H4 缓存。ANCHOR 为 V21.2-H4 原始 runs/s42/race/anchor/model.pt，旁边有 result.json。不要用上次 T0 的 model.pt 初始化。
- AUDIT23 含 audit.json、fit_plan.json。AUDITT 为上一轮 V23-T 的 audit10，含 coverage.json、segments.json。
- 若能找到含 V20_DATA_INVENTORY.json 和 windows.jsonl 的原始深度审计目录且原片可用，导出 V20_AUDIT 为其绝对路径。确实没有则保持未设置，交付时写明只做了缓存审计。已指定的原片抽查若报错，必须停止，不得关闭检查再跑。
- 如果用户给出提交号，先导出 EXPECTED_REV 为该提交号，可用至少 7 位的前缀。确认 GPU 空闲、无其他训练，输出盘至少空余 18 GiB，建议 25 GiB，保留原实验和缓存。缺必需文件、资源占用或任何一步异常都停止，交付脱敏错误和发生阶段。不自动升级依赖、缩小模型、跳过检查或从头重试。

## 在同一 Bash 会话顺序执行

```bash
set -euo pipefail
umask 077
: "${V21_PYTHON:?}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
export V21_PYTHON CACHE21 ANCHOR AUDIT23 AUDITT
if [[ -n ${V20_AUDIT:-} ]]; then export V20_AUDIT; fi
test -x "$V21_PYTHON"
for item in "$CACHE21/index.json" "$ANCHOR" "$(dirname "$ANCHOR")/result.json" \
    "$AUDIT23/audit.json" "$AUDIT23/fit_plan.json" "$AUDITT/coverage.json" "$AUDITT/segments.json"; do
    test -s "$item"
done
df -h "$HOME"
nvidia-smi
"$V21_PYTHON" - <<'PY'
import torch
assert str(torch.__version__) == "2.11.0+cu128"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.__version__, torch.cuda.get_device_name(0))
PY
git fetch --no-tags origin refs/heads/research/hades-v23-d
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor fead49d950ef88e22b4d20c40c6dd7472a91481b "$REV"
if [[ -n ${EXPECTED_REV:-} ]]; then
    [[ $EXPECTED_REV =~ ^[a-f0-9]{7,40}$ && $REV == "$EXPECTED_REV"* ]]
fi
DDIR=$(mktemp -d "$HOME/jepa-v23d-XXXXXXXX")
printf '%s\n' "$DDIR"
printf '%s\n' "$REV" > "$DDIR/revision-d.txt"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$DDIR/src" "$REV"
cd "$DDIR/src"
test ! -e REMOTE_RUN.json
export OUT="$DDIR/d1-s43-n2000"
bash scripts/v23d_local.sh test 2>&1 | tee "$DDIR/tests.log"
bash scripts/v23d_local.sh audit 2>&1 | tee "$DDIR/audit.log"
bash scripts/v23d_local.sh study 2>&1 | tee "$DDIR/study.log"
bash scripts/v23d_local.sh verify 2>&1 | tee "$DDIR/verify.log"
cat "$OUT/REPORT.md"
printf '%s\n' "$DDIR/revision-d.txt" "$OUT-metrics.zip"
```

## 中断与交付

只对确认是断电或进程中断、已有 recover.pt、尚无指标 zip 的同一任务续跑。重新导出同样的路径和 V20_AUDIT 状态，DDIR 指向原任务目录，进入其 src，检查 git rev-parse HEAD 与 revision-d.txt 相同、工作树干净。保持原 OUT 为该 DDIR 下的 d1-s43-n2000。执行 `bash scripts/v23d_local.sh resume`，完成后再 `bash scripts/v23d_local.sh verify`。遇到数据、数值、显存、版本或完整性错误直接停下。已有 zip 只运行 verify。

复核成功后保留整个目录和本机权重。只向用户交付 **revision-d.txt** 及 **d1-s43-n2000-metrics.zip** 的位置，zip 内已有 REPORT.md、config.json、curve.json、result.json 和 steps.jsonl。附上 raw_pts_status、原评分、未来有效秩、第 4 秒两模态的配对 skill 与误差、未通过的 screen 项。不要上传原片、日志、私有路径、密钥或权重。verify 通过表示产物一致，screen 为研究判据。即使全部通过也到此结束。

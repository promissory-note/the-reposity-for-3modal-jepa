# DS / OpenCode 本机任务 · V27

收到本批指令后执行一次。只使用原 TAV-JEPA 本机 Linux / WSL、已有 H4 缓存和 PyTorch 2.11.0+cu128 环境。禁止切换主工作树、改旧结果、提交推送、创建 REMOTE_RUN.json、读 guard/validation 样本、安装依赖、下载新权重或自动上传。遇到路径不确定、版本不符、测试失败、非有限值、显存不足或运行错误立即停，保留现场并简报。HOLD 是有效结论。原理见 [docs/V27.md](docs/V27.md)。

**V27 一次运行已含 V26 的全部预测方法。请勿另跑 V26。** 若 V26 已经完成，在本批优先用 cpu 测新增声画方案以避免额外 GPU 前向。若 V26 仍在执行，先等待。V27 不能续用 V26 的结果目录。

## 1. 定位与优先级

原仓库应为 github.com/promissory-note/the-reposity-for-3modal-jepa。在原仓库根目录开始。将用户消息中的完整提交号设为 EXPECTED_REV。读取指令可先 git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe，再用 git show "$EXPECTED_REV:OPENCODE_V27.md"。禁止直接执行浮动分支最新代码。

- 从 V24 的记录定位并导出 V21_PYTHON、CACHE21、ANCHOR、AUDIT23、AUDITT，含义及校验要求见 OPENCODE_V25.md 第 1 节。可选 V20_AUDIT 必须真实存在并通过抽查，否则未指定时保持 unset。日志不要打印凭据。
- 无既有 V26 时优先 jepa。需要空闲 GPU、原 D0 目录并导出 D0，内含 model.pt 与 result.json。没有可用 GPU 或缺 D0 时，可预先选择 cpu，仅跑缓存特征对照，无需 D0。cpu 仍要求相同原始软件、数据和 ANCHOR。二选一，不重跑。若有本项目任务占用锁，等其结束，不绕开锁。保留至少 4 GiB 磁盘和充足系统内存。
- 本批不依赖 V25 结论。若用户同时交代了 V25，先查 $HOME/jepa-v25-batch1 并按其单独锁定提交 beae316bf32a3f2eed74b0b00faca7e45c7e04a1 的 OPENCODE_V25.md 办理。已完成则跳过，不用 V27 路径覆盖旧工作树。仅交代 V27 时直接运行下列步骤。

## 2. 执行

同一 Bash 会话，先设置 EXPECTED_REV 和 TRACK（jepa 或 cpu）。第一次使用固定独立目录。再次运行前先核查现有目录与进程。不得同时启动两份。

```bash
set -euo pipefail
umask 077
: "${EXPECTED_REV:?完整提交号}" "${TRACK:?jepa 或 cpu}"
: "${V21_PYTHON:?}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
export V21_PYTHON CACHE21 ANCHOR AUDIT23 AUDITT
case "$TRACK" in
  jepa) : "${D0:?}"; export D0; nvidia-smi ;;
  cpu) export CUDA_VISIBLE_DEVICES="" ;;
  *) exit 2 ;;
esac
export RUN27="$HOME/jepa-v27-events"
git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe
git merge-base --is-ancestor "$EXPECTED_REV" FETCH_HEAD
if [[ ! -e "$RUN27" ]]; then
    mkdir "$RUN27"
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$RUN27/src" "$EXPECTED_REV"
fi
cd "$RUN27/src"
test "$(git rev-parse HEAD)" = "$EXPECTED_REV"
test -z "$(git status --porcelain)"
test ! -e REMOTE_RUN.json
if [[ "$TRACK" == cpu ]]; then test ! -e "$RUN27/jepa"; else test ! -e "$RUN27/cpu"; fi
df -h "$RUN27"
bash scripts/v27_local.sh test 2>&1 | tee -a "$RUN27/test.log"
bash scripts/v27_local.sh "$TRACK" 2>&1 | tee -a "$RUN27/run.log"
ZIP="$RUN27/$TRACK/v27-$TRACK-metrics.zip"
"$V21_PYTHON" -m zipfile -t "$ZIP"
"$V21_PYTHON" -c 'import sys,zipfile; print(zipfile.ZipFile(sys.argv[1]).read("REPORT.md").decode())' "$ZIP"
sha256sum "$ZIP"
```

## 3. 中断和回传

若进程仍在运行则等待。有完整 zip 时只校验并报告。确定意外中断、提交号及配置完全相同时复用原目录和 TRACK，重跑第 2 节。已封存的 s43、s42、s44 会校验后跳过，未完成的种子从头计算。不要删除、覆盖或篡改配置。非中断错误先报告。

只向用户说明本机路径和 SHA-256，等用户自行回传 v27-*-metrics.zip。包内应只有 REPORT.md 和 result.json。不要上传权重、原片、缓存、日志。用中文简报 TRACK、版本、时间、显存、抽查状态、各次主候选 aligned 对 silent、misaligned、event_reverse、event_shuffle、guarded、mean、flat 的视觉第 4 秒 MSE 和变化 skill，最差逐人剔除均值、三个方向的组合权重、未通过项。jepa 另列 auto 与 tri。不推断音频、其他时距、独立留出效果。结束后停止。

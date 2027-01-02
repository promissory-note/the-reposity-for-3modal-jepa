# DS / OpenCode · V29 单次任务

只在用户原 TAV-JEPA 训练机执行，不联系外部服务或回传文件。允许从用户指定的 GitHub 仓库读取代码。不要切换主工作树、改写历史、推送 Git、安装依赖、下载模型、读取 guard 或 validation 样本、创建 REMOTE_RUN.json，或自动选最佳权重。保留旧结果。测试或数据校验失败、非有限值、内存不足、版本不符、路径不明时立即保留现场并报告；不要自行改参数绕过。HOLD 是正常的研究结论。

## 路线

1. 先查上次任务日志、已运行进程和 $HOME/jepa-v29-budget。已完成就校验和汇报，不重复执行。已有明确中断的 V29 时只恢复同一 TRACK。若原机还有实验，等它结束，严禁并行。若用户还指定了 V25，使用其固定版 beae316bf32a3f2eed74b0b00faca7e45c7e04a1 的 OPENCODE_V25.md 办理，已完成跳过。
2. 同一台机器这批只跑一条路线。若 V28 已完成或用户要求短测，选 quick。它只用 CPU，每次抽 64 对做本轮实验，不重跑 V26–V28。否则优先 jepa，含 V26、V27、V28 的全部对照与 V29 学习曲线，不再单跑这三版。若无可用 GPU 或没有 D0，改选 cpu，含完整 V29 曲线及无需 D0 的旧对照。开始运行后不自动切路线。研究设计和局限见 [docs/V29.md](docs/V29.md)。
3. 在原仓库核对 origin 是 github.com/promissory-note/the-reposity-for-3modal-jepa，依据 V24 任务记录找原环境绝对路径并导出。V21_PYTHON 是 PyTorch 2.11.0+cu128 的 Python，CACHE21 是 H4 缓存，ANCHOR 为 V21.2-H4 的 runs/s42/race/anchor/model.pt，AUDIT23 含 audit.json 和 fit_plan.json，AUDITT 为含 coverage.json 和 segments.json 的 V23-T audit10。原片与深度审计均在时可另导出 V20_AUDIT，否则不设。已指定的校验失败就停。
4. jepa 还需要空闲 GPU 和 D0 原 T0 种子 43 第 2000 步目录，含 result.json 和 model.pt，后者 SHA-256 为 8764a5ed804d4aea27ce5a3652487cc3b7efcbe51f6cc8b12f61bdfdf39dac84。禁用 best.pt 或 D1 替代。全部路线均需原 H4 环境，确保至少 4 GiB 磁盘余量和足够内存。

## 执行

用户消息中的完整 SHA 设为 EXPECTED_REV，选定路线设为 TRACK。从原仓库根目录在同一 Bash 会话操作。可先 git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe，再用 git show "$EXPECTED_REV:OPENCODE_V29.md" 查看此文。后续分支可能前移，始终用固定 SHA。

```bash
set -euo pipefail
umask 077
: "${EXPECTED_REV:?完整提交号}" "${TRACK:?quick 或 cpu 或 jepa}"
: "${V21_PYTHON:?}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
export V21_PYTHON CACHE21 ANCHOR AUDIT23 AUDITT
case "$TRACK" in
    jepa) : "${D0:?}"; export D0; nvidia-smi; PACK=v29-jepa ;;
    cpu) export CUDA_VISIBLE_DEVICES=""; PACK=v29-cpu ;;
    quick) export CUDA_VISIBLE_DEVICES=""; PACK=v29quick-cpu ;;
    *) exit 2 ;;
esac
export RUN29="$HOME/jepa-v29-budget"
git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe
git merge-base --is-ancestor "$EXPECTED_REV" FETCH_HEAD
if [[ ! -e "$RUN29" ]]; then
    mkdir "$RUN29"
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$RUN29/src" "$EXPECTED_REV"
fi
cd "$RUN29/src"
test "$(git rev-parse HEAD)" = "$EXPECTED_REV"
test -z "$(git status --porcelain)"
test ! -e REMOTE_RUN.json
df -h "$RUN29"
bash scripts/v29_local.sh test 2>&1 | tee -a "$RUN29/test.log"
bash scripts/v29_local.sh "$TRACK" 2>&1 | tee -a "$RUN29/run.log"
ZIP="$RUN29/$TRACK/$PACK-metrics.zip"
"$V21_PYTHON" -m zipfile -t "$ZIP"
"$V21_PYTHON" -c 'import sys,zipfile; print(zipfile.ZipFile(sys.argv[1]).read("REPORT.md").decode())' "$ZIP"
sha256sum "$ZIP"
```

## 续接和交付

若上轮意外断电或进程中断，核实代码、输入和路线一致后可重跑上述命令。每个已完成种子会校验后跳过，未完成种子重算。不要删除已有目录。完整 zip 只应含 result.json 和 REPORT.md。给用户文件路径、SHA-256 与简短中文汇报，不自动上传或提交任何文件。

汇报实际路线、版本、耗时、峰值显存、是否复核原片。重点看 balanced_64_residual 对同预算 ridge、shared、flat、prior_rotate、prior_shift、prior_visual、mean 的第 4 秒视觉变化 skill 与 MSE。完整路线另看 32、64、128、256 对变化、与 history_mix 的差别以及 V26–V28 各自的检查。逐个种子列失败原因。quick 不做全量比较。只说明开发筛查，不声称独立泛化或其它模态提升。

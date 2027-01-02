# DS / OpenCode · TAV-JEPA V30 单次任务

仅在用户原训练机本地操作。只从指定 GitHub 仓库读取代码，不推送、不自动回传、不访问 guard 或 validation 样本，不创建 REMOTE_RUN.json。保留原工作树、旧结果和日志，不下载权重，不安装依赖。任何校验失败、路径不明、缺少所选路线输入、非有限值或资源不足均保留现场并向用户报告。HOLD 是有效研究结论。不要自行放宽校验、续训、切换路线或选择最佳权重。

## 先查任务

查原机进程、旧日志和 $HOME/jepa-v29-budget、$HOME/jepa-v30-axis，确认运行情况。如果仍在跑，等现有任务结束再查一次。只处理一次，禁止并行。

- 已有完整 V30 或 V29 结果包时，设置 ZIP 为对应的绝对路径，本次只复核。两者都有则复核 V30。无需缓存、GPU 或 D0。
- 上次 V29 被打断且已确认可以续跑时，按固定提交 c670cedced47c826e77b5af9d4e1111476582e3f 中的 OPENCODE_V29.md 原路线恢复完成，将 ZIP 指向该包。V30 中断则在同一版本、同一路线恢复。旧目录不明或上一次因校验失败停止时，保留现场并汇报。
- 从未启动 V29 和 V30 才发起全新任务。V28 已完成或用户要求短测时选 quick，仅 CPU，每个种子 64 对 fit，包含 V29quick。否则 GPU 和 D0 均可用时选 jepa，缺任一项时选 cpu。后两者含 V26 至 V29 对应路线和 V30，全程共用每个种子的 256 对 fit。只跑一条，勿再逐版排队。
- 旧 V25 拟合诊断独立保留，只有用户明确另行指定才按其固定版本执行。

## 环境和版本

在原仓库根目录确认 origin 为 github.com/promissory-note/the-reposity-for-3modal-jepa。用 git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe 读取分支，git show "$REV:OPENCODE_V30.md" 查看本文。REV 是用户消息里的 40 位固定提交号。所有变量在同一 Bash 会话设置，路径一律绝对。V21_PYTHON 是 V24 的原 Python，PyTorch 2.11.0+cu128。已有包设置 ZIP，需运行则不设 ZIP 并设置 TRACK。

运行还需要原 H4 的 CACHE21、V21.2-H4 的 ANCHOR 文件 runs/s42/race/anchor/model.pt、包含 audit.json 和 fit_plan.json 的 AUDIT23、包含 coverage.json 和 segments.json 的 V23-T audit10 目录 AUDITT。原片和深度审计均可用才额外导出 V20_AUDIT。jepa 需空闲 GPU 与 D0 目录，含原 T0 种子 43 第 2000 步 result.json 和 model.pt。后者的 SHA-256 为 8764a5ed804d4aea27ce5a3652487cc3b7efcbe51f6cc8b12f61bdfdf39dac84，不能换成 D1 或 best.pt。运行前确认内存充足，至少 4 GiB 可用磁盘空间。

```bash
set -euo pipefail
umask 077
: "${REV:?40位固定提交号}" "${V21_PYTHON:?原Python}"
[[ "$REV" =~ ^[0-9a-f]{40}$ ]]
export V21_PYTHON
export RUN30="$HOME/jepa-v30-axis"
git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe
git merge-base --is-ancestor "$REV" FETCH_HEAD
if [[ ! -e "$RUN30" ]]; then
    mkdir "$RUN30"
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$RUN30/src" "$REV"
fi
cd "$RUN30/src"
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
test ! -e REMOTE_RUN.json
if [[ -z ${ZIP:-} ]]; then
    : "${TRACK:?quick 或 cpu 或 jepa}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
    export CACHE21 ANCHOR AUDIT23 AUDITT
    case "$TRACK" in
        jepa) : "${D0:?}"; export D0; nvidia-smi; PACK=v30-jepa ;;
        cpu) PACK=v30-cpu ;;
        quick) PACK=v30quick-cpu ;;
        *) exit 2 ;;
    esac
    df -h "$RUN30"
    test "$(df -Pk "$RUN30" | awk 'END {print $4}')" -ge 4194304
    bash scripts/v30_local.sh test 2>&1 | tee -a "$RUN30/test.log"
    bash scripts/v30_local.sh "$TRACK" 2>&1 | tee -a "$RUN30/run.log"
    ZIP="$RUN30/$TRACK/$PACK-metrics.zip"
fi
test -f "$ZIP"
bash scripts/v30_local.sh audit "$ZIP"
"$V21_PYTHON" -c 'import sys,zipfile; print(zipfile.ZipFile(sys.argv[1]).read("REPORT.md").decode())' "$ZIP"
sha256sum "$ZIP"
```

## 给用户

返回固定版本、路线、结果包路径、SHA-256、运行时间、峰值显存、原片核验情况和每个种子未通过的检查。V29 包只报告其既有指标与反转推算边界，未实测 V30。V30 重点比较 axis_macro、axis_pooled、axis_stable、balanced_64_residual、balanced_64_ridge、axis_rotate、axis_shift、axis_visual 与 mean 的第 4 秒视觉变化 skill、MSE 和 choice。附 axis_odd、axis_even 的实测值。REPORT.md 中 skill 已转 ppm，复核 JSON 为原始比例。完整路线另报 V26 至 V29 各自检查。只讨论开发筛查，勿宣称已通过独立验证或提升了其他模态。详见 [docs/V30.md](docs/V30.md)。

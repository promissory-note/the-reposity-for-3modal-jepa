# DS / OpenCode 本机任务 · V25 第一批

收到用户指令后执行本批一次。只在原 TAV-JEPA Linux / WSL 机器运行。用户消息中的固定提交号优先。目标是交付一次完整的对照实验，即使结果为 HOLD 也算完成。不要改主仓工作区、切主仓分支、提交或推送 Git、创建 REMOTE_RUN.json、启动外部服务、上传任何文件、改环境或触碰 guard 和 validation 样本。不要重复 V24、不要运行 R43、长训或另跑单独的拟合脚本。方法及判据见 [docs/V25.md](docs/V25.md)。

## 1. 定位

- 在已有仓库核对 origin 指向 github.com/promissory-note/the-reposity-for-3modal-jepa。定位 H43 当时的任务记录或本机已有变量，只核查项目相关路径，不输出凭据。按下方所列名称导出绝对路径。原始路径约定见 OPENCODE_V24.md 第 1 节。
- V21_PYTHON 为原 PyTorch 2.11.0+cu128 解释器。CACHE21 为 H4 缓存，ANCHOR 为 V21.2-H4 的 runs/s42/race/anchor/model.pt，AUDIT23 含 audit.json 和 fit_plan.json，AUDITT 是 V23-T 的 audit10，含 coverage.json 和 segments.json。
- D0 为 T0 种子 43 第 2000 步完整目录，含原 result.json 与 model.pt。权重 SHA-256 必须是 8764a5ed804d4aea27ce5a3652487cc3b7efcbe51f6cc8b12f61bdfdf39dac84。不要代用 best.pt、D1 或下载别的模型。无需 D1。若原片和深度审计均可用，可导出 V20_AUDIT，否则 unset V20_AUDIT。已指定的校验失败就停。
- 若已经在独立工作树读取本文，复用它，确认 HEAD 和用户指令一致。若尚未创建，以用户消息中的完整 SHA 设置 EXPECTED_REV 后，在原仓库根目录运行下段。全部使用同一 Bash 会话。首次使用固定目录，已有目录不要覆盖。若已执行过，先看第 3 节。

```bash
set -euo pipefail
umask 077
: "${EXPECTED_REV:?完整提交号}"
export RUN25="$HOME/jepa-v25-batch1"
git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe
git merge-base --is-ancestor "$EXPECTED_REV" FETCH_HEAD
if [[ ! -e "$RUN25" ]]; then
    mkdir "$RUN25"
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$RUN25/src" "$EXPECTED_REV"
fi
cd "$RUN25/src"
test "$(git rev-parse HEAD)" = "$EXPECTED_REV"
test -z "$(git status --porcelain)"
test ! -e REMOTE_RUN.json
```

## 2. 只跑统一入口

检查 GPU 空闲、磁盘空余至少 4 GiB、内存足够加载 D0。已有其他任务时停止，不杀其他进程。不要升级或重装。用以下命令在上述独立工作树执行。脚本自动复核源代码、D0、原数据划分、H43 采样和配对。先云端同款测试，再串行 B43、head、decoder、B42、B44。不手动并发。默认 CUDA 显存分配上限约 7.2 GiB，实际峰值以报告为准。

```bash
set -euo pipefail
umask 077
export RUN25="$HOME/jepa-v25-batch1"
cd "$RUN25/src"
test "$(git rev-parse HEAD)" = "${EXPECTED_REV:?}"
test -z "$(git status --porcelain)"
: "${V21_PYTHON:?}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}" "${D0:?}"
export V21_PYTHON CACHE21 ANCHOR AUDIT23 AUDITT D0
export OUT="$RUN25/results"
nvidia-smi
df -h "$RUN25"
"$V21_PYTHON" -c 'import torch; assert str(torch.__version__)=="2.11.0+cu128" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
bash scripts/v25_local.sh test 2>&1 | tee -a "$RUN25/test.log"
bash scripts/v25_local.sh run 2>&1 | tee -a "$RUN25/run.log"
"$V21_PYTHON" -m zipfile -t "$OUT/v25-metrics.zip"
"$V21_PYTHON" -c 'import sys,zipfile; print(zipfile.ZipFile(sys.argv[1]).read("REPORT.md").decode())' "$OUT/v25-metrics.zip"
sha256sum "$OUT/v25-metrics.zip"
```

## 3. 中断、停止和交付

先检查已存在的目录、日志和进程。任务还在跑就等待。已有完整 zip 且无报错时只校验和报告，不重复训练。确认为意外中断、环境和提交完全相同且无其他任务时，按第 2 节恢复。程序校验并跳过已写完的阶段，未完成的单个阶段从头跑。断点粒度为阶段。研发结论 HOLD 不算异常。测试、路径、校验、显存、非有限值或运行错误时立即停，保留现场，给出失败阶段与脱敏错误；不删除文件或自动更改参数重试。

用中文汇报版本、实际执行的阶段、原片抽查状态、峰值显存与耗时。列出 head 与 decoder 拟合前后的第 4 秒视觉 MSE 和变化 skill，B43/42/44 各自的 all 对 mean、auto、level_only、reverse 的按人平均结果和失败项，区别误差校准与动态增益。把唯一需回传的文件 **$HOME/jepa-v25-batch1/results/v25-metrics.zip** 的路径和 SHA-256 告诉用户。包内只应有 REPORT.md 和 result.json。不得自行发送，权重、数据、日志全部留在本机。

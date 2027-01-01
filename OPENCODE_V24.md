# OpenCode / DeepSeek 本机任务 · TAV-JEPA V24

用户发来启动指令后执行一次。只在用户原 Linux / WSL 训练机上操作 JEPA 项目。完整实验和停止判据见 [docs/V24.md](docs/V24.md)。全程串行。禁止提交或推送 Git、创建 REMOTE_RUN.json、读取 guard/validation 样本、删除旧文件、升级环境、改模型或评分、上传原片/权重/密钥。缺条件、校验失败、非有限值、显存或其他运行错误都保留现场，报告阶段和脱敏错误后停止。HOLD 是正常研究结论。

## 1　定位并准备

在原仓库核对 origin 是 `promissory-note/the-reposity-for-3modal-jepa`。从原任务记录和 JEPA 项目目录定位并导出绝对路径，不运行未知脚本。

- `V21_PYTHON` 是原 PyTorch 2.11.0+cu128 的 Python，`CACHE21` 是 H4 缓存，`ANCHOR` 是 V21.2-H4 的 `runs/s42/race/anchor/model.pt`，同级有 result.json。
- `AUDIT23` 含 audit.json、fit_plan.json，`AUDITT` 是 V23-T 的 audit10，含 coverage.json、segments.json。深度审计和原片可用则导出 `V20_AUDIT`，缺失则记录未抽查并保持未设置。已指定但抽查报错必须停。
- `D0` 是原 T0 种子 43 的 2000 步完整目录，含 result.json 和 model.pt，权重 SHA-256 为 `8764a5ed804d4aea27ce5a3652487cc3b7efcbe51f6cc8b12f61bdfdf39dac84`。D1 未通过研究筛查时必须用它，禁止用 best.pt 代替或重跑 D0。只有 D1 全过才允许缺 D0。
- 先查看 `$HOME/jepa-v23d-*/d1-s43-n2000`、`$HOME/jepa-v24-*` 和之前用户指定的实验目录。已有完整 D1 就将 `D1` 导出为其目录。中断或失败先查报告和日志，见末节。确认从未运行才走第 2 节的新建 D1 分支。
- 确认 GPU 无其他任务且输出盘空余至少 25 GiB。若发现已有本次 V24 目录，先核对版本和进度，按末节续接，禁止重复跑。
- 仅当本机已经有来源可信、许可可用的 A-JEPA 时序封装和独立核对过的 SHA-256，且原片可审计，才导出 `AJEPA_TS` 和 `AJEPA_SHA256`。否则都不设，记录原因，继续主实验。禁止下载未知权重、猜测校验值或把其他模型冒充 A-JEPA。

新任务在同一 Bash 会话执行下列命令。若用户给了提交号，先导出 EXPECTED_REV 为该前缀。

```bash
set -euo pipefail
umask 077
: "${V21_PYTHON:?}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
export V21_PYTHON CACHE21 ANCHOR AUDIT23 AUDITT
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi
df -h "$HOME"
"$V21_PYTHON" - <<'PY'
import torch
assert str(torch.__version__) == "2.11.0+cu128"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(0))
PY
git fetch --no-tags origin refs/heads/research/hades-v24
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor 8eb6bb4f3077929de8e220e055a0663959103b21 "$REV"
if [[ -n ${EXPECTED_REV:-} ]]; then
    [[ $EXPECTED_REV =~ ^[a-f0-9]{7,40}$ && $REV == "$EXPECTED_REV"* ]]
fi
RUN24=$(mktemp -d "$HOME/jepa-v24-XXXXXXXX")
export RUN24
printf '%s\n' "$RUN24"
printf '%s\n' "$REV" > "$RUN24/revision-v24.txt"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$RUN24/src" "$REV"
cd "$RUN24/src"
test ! -e REMOTE_RUN.json
bash scripts/v24_local.sh test 2>&1 | tee "$RUN24/tests.log"
```

## 2　处理 D1，随后衔接 V24

已有 D1 时跳过下面的训练块，保留其原路径。仅在已查证本机无旧 D1、无失败或中断记录时执行此块。它从 H4 原锚点按旧任务单独跑种子 43 的 2000 步，原判据与日程不变。

```bash
export D1="$RUN24/d1-s43-n2000"
export OUT="$D1"
bash scripts/v23d_local.sh test 2>&1 | tee "$RUN24/d1-tests.log"
bash scripts/v23d_local.sh audit 2>&1 | tee "$RUN24/d1-audit.log"
bash scripts/v23d_local.sh study 2>&1 | tee "$RUN24/d1-study.log"
```

以下所有情况都执行。D1 产物校验失败立即停。研究筛查不通过时，程序自动核对并使用 D0。

```bash
: "${D1:?}"
export D1
OUT="$D1" bash scripts/v23d_local.sh verify
cat "$D1/REPORT.md"
bash scripts/v24_plan.sh 2>&1 | tee -a "$RUN24/plan.log"
```

脚本自动按次序运行，每阶段有独立 OUT，zip 在同级。无需手工逐个发任务。

1. P43 在 64 对 fit 上检查信号。原调度的文字覆盖另做离线重配估计。无信号即停。
2. 满足音频条件才跑 E10，每臂 64 步。封装必须是可信的本地 TorchScript，CPU 接收单个已完成整秒的单声道 16 kHz 浮点波形 `[1,16000]`，输出与四个连续 250 ms 分组对应的 `[1,4,D]`，D ≤ 4096。不接受整段向量复制、未来上下文或未经验证的代码。普通 checkpoint 不能直接当封装。
3. H43 用 256 对 fit 训练三个小读取器各 2000 次更新。主干冻结。未过筛立即停止。通过才在 43、42、44 三个种子下各从头复核 8000 次更新，三个种子都报告。
4. 仅复核全部过筛才运行 G，按无私有、音文私有、三路私有顺序各 256 步，比较门控与一次重读。到此为止，不启动长训和独立留出测试。

## 3　续接与交付

- 已有 V24 目录时恢复同一 RUN24 和全部原环境变量，进入其 src，核对 revision-v24.txt、工作树和原始路径。已完成的 V24 阶段只校验。确认上次停在阶段间时可再执行第 2 节最后一块。遇到已有 HOLD 直接交付。V24 单阶段没有中途断点，存在不完整目录时停止报告，不能自动重跑或覆盖。D1 只有确认意外中断、无 zip、有 recover.pt 且原版本和配置一致时才按 [旧任务](OPENCODE_V23_D.md) 的续跑段处理。
- 各阶段保留整个目录及权重。交付 revision-v24.txt、D1 及 V24 的各份 `*-metrics.zip` 在本机的位置。公开指标包仅含结果、配置和报告，原始日志和特征留在本机。不得擅自发给第三方。
- 用中文简报实际执行的阶段、D0/D1 选择、原片抽查状态、可换读数、上限、音频是否跳过、视频第 4 秒逐人 skill 与宏平均、最强规则、错目标与错时距、第 1 和第 4 秒视听误差、文字覆盖、显存峰值和实测耗时。列出未通过项目与停止原因。区分 fit 事后上限、search 成绩和未测项目。

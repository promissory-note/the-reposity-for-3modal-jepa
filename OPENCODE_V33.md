# DS / OpenCode · TAV-JEPA V33 单次任务

本机只跑一个任务。保留旧结果、日志和工作树，只从指定 GitHub 仓库读取代码，不提交、不自动回传、不下载模型、不安装依赖、不创建 REMOTE_RUN.json。不读 guard 或 validation 样本。任何测试、版本、路径、校验、数值、内存或磁盘异常都保留现场并汇报，禁止改参数绕过。HOLD 是正常结论。

## 路线

1. 查看原机进程、任务记录和 $HOME/jepa-v33-cues。已有实验运行时等它结束再查，不并行。V33 已完成则脚本自动只读复核。V33 因进程中断未完成时，只允许核对原版本和输入后恢复同一 TRACK。V29 至 V32 若有中断的在途任务，先按它自己的固定提交与任务书恢复，勿重复排队。此前因校验失败或状态不明则保留现场并报告。
2. 已完成 V28 至 V32 中任一版，或用户要求短测，选 quick。只用 CPU，每个种子做 64 对的 V33，并计算同样本的 V29 至 V32 短测对照。若旧版只有汇总包，无法从中还原逐窗运动向量，所以仍需读取这批缓存。
3. 从未跑过上述任务时，有空闲 GPU 和原 D0 选 jepa，否则选 cpu。两者均为单次完整流程，共用 V26 至 V33 的输入和基线。不要再按版本单独补跑。V25 的拟合诊断保持独立，仅在用户明确指定时另行执行。
4. 已有 V29 至 V32 压缩包可用下方脚本的 OLD_ZIP 先只读复核。使用已完成的最近一份绝对路径，没有则不设。旧版固定提交依次为 c670cedced47c826e77b5af9d4e1111476582e3f、909de0403551a3f6fb57bfae5c9061f3bccddcaf、793a0fddf07e47e9b5d03143fde1b6c466318c6e、94fbb6b1cf2599a29e10be145815351799617aaa。

## 操作

在原仓库确认 origin 为 github.com/promissory-note/the-reposity-for-3modal-jepa。用 git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe 读取分支，再用 git show "$REV:OPENCODE_V33.md" 查看本文。REV 取用户消息的完整 40 位提交号，后续分支前移仍按此版。使用同一 Bash 会话，根据原机记录设定变量，所有路径用绝对路径。

导出 V21_PYTHON，指向原 PyTorch 2.11.0+cu128 环境。若需运行，另导出 TRACK、CACHE21（H4 缓存）、ANCHOR（V21.2-H4 的 runs/s42/race/anchor/model.pt）、AUDIT23（含 audit.json、fit_plan.json）、AUDITT（V23-T audit10，含 coverage.json、segments.json）。原片和深度审计都可用时另导出 V20_AUDIT。jepa 还须导出 D0，指向原 T0 种子 43 第 2000 步目录，含 result.json 和 model.pt，后者 SHA-256 为 8764a5ed804d4aea27ce5a3652487cc3b7efcbe51f6cc8b12f61bdfdf39dac84。不要换成 best.pt 或 D1。保持足够内存和至少 4 GiB 空闲磁盘。

```bash
set -euo pipefail
umask 077
: "${REV:?完整固定提交号}" "${V21_PYTHON:?原Python}"
[[ "$REV" =~ ^[0-9a-f]{40}$ ]]
export REV V21_PYTHON
git fetch --no-tags origin refs/heads/research/hades-v25-fit-probe
git merge-base --is-ancestor "$REV" FETCH_HEAD
job="$HOME/jepa-v33-cues"
if [[ ! -e "$job" ]]; then
    mkdir "$job"
    GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$job/src" "$REV"
fi
cd "$job/src"
test "$(git rev-parse HEAD)" = "$REV"
test -z "$(git status --porcelain)"
if [[ -n ${OLD_ZIP:-} ]]; then bash scripts/v33_local.sh audit "$OLD_ZIP"; fi
bash scripts/v33_local.sh task
```

## 汇报

仅向用户提供本机路径、ZIP 的 SHA-256、版本、路线、耗时、峰值显存和原片复核情况。逐个种子列出 cue_learned、cue_force、cue_average、cue_swap、cue_invert、cue_zero、motion_adapt、motion_recent、space_blend 和 mean 的第 4 秒视觉变化 skill、MSE 与 choice。给出 calibration 中同步音视频、纯视觉、错位音频各自的 gate、average 和 V31 空间分支权重，列出失败检查。gate 为零或空间分支权重为零时明确说明没有实际启用修正。REPORT.md 的 skill 已转 ppm。旧包按实际版号汇报。只讨论开发筛查，勿宣称已通过独立验证。详见 [研究记录](docs/V33.md)。

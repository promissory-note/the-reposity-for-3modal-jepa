# OpenCode 本机任务 · V22.8-M 共享记忆

收到用户明确交付的本机运行指令后，用现有 DeepSeek V4.1 Flash 1214 会话执行一次。只运行本项目的本机实验。先读 [技术说明](docs/V228M.md)。检查 `nvidia-smi` 和本机 JEPA 任务，已有任务占用显卡时保留现场，等空闲后再执行，禁止并行启动或终止别的进程。无需配置额外 API。不改旧工作区，不创建远程请求，不操作 runner，不推送 Git，不删除数据或下载新模型。

## 准备独立工作区

在原仓库用同一个 Bash 会话操作。若用户提供提交 SHA，先设置 `EXPECTED_REV`，必须匹配。旧工作区可以有未提交修改，保持原状。所有本机路径可按现有安装校正。

```bash
set -euo pipefail
umask 077
case "$(git remote get-url origin)" in
  https://github.com/promissory-note/the-reposity-for-3modal-jepa|https://github.com/promissory-note/the-reposity-for-3modal-jepa.git|git@github.com:promissory-note/the-reposity-for-3modal-jepa.git) ;;
  *) echo 'origin 不匹配，停止且不显示凭证'; exit 2 ;;
esac
git fetch --no-tags origin refs/heads/research/hades-v22.8-m
REV="$(git rev-parse FETCH_HEAD)"
test -z "${EXPECTED_REV:-}" || test "$REV" = "$EXPECTED_REV"
git merge-base --is-ancestor 354f91649606305571327264d06efb287bcc1416 "$REV"
JOB="$(mktemp -d "$HOME/JEPA-v228m-XXXXXXXX")"
printf 'REV=%s JOB=%s\n' "$REV" "$JOB"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
export ROOT="$JOB/results"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export AUDIT="${AUDIT:-$OLD/full_check}"
export V21_READONLY_ASSETS="${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
export V228_STEPS=2000 V228_FIT=1024 FEATURE_BATCH=8 HORIZON=64
nvidia-smi
df -h "$JOB"
"$V21_PYTHON" -c 'import torch, torchvision, bitsandbytes, scipy; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
FRONT=all bash scripts/v228m_local.sh plan
```

核对 `plan` 中 fit、search 的平均远期秒数、覆盖完整窗口数、空历史数。核对旧 H4 缓存、字幕索引、锚点及其同目录 result.json。需要至少 11 GiB 可用空间存放三份权重与报告。单进程 PyTorch 显存分配预算为 7.2 GiB，额外 CUDA 开销仍可能导致 OOM。如已有合法 EPIC 动作或声音 CSV，可导出 `EPIC_ACTIONS` 或 `EPIC_SOUNDS`，也可另选 `PROBE_LABELS` 窗口表。缺少标注时留空，禁止编造标签。

## 只执行一轮

优先复用之前 V22.8 同预算提取好的 `features` 目录。检查旧任务记录，或在 `$HOME/JEPA-v228-*/results/features/index.json` 中定位它。确认与旧版 2,000 步、1,024 个探针窗口对应，设置 `SIDE` 为该目录的绝对路径。完整模式会校验特征签名和分片。不得把 H4 原缓存当成 SIDE。

- 若已有匹配特征，选 `study`。使用全部近期旁路，原目录只读。
- 若没有已完成的特征目录，首轮默认选 `cached`，使用原 H4 三模态特征和残差旁路。先记录缺少 V22.8 特征的原因，报告中标明 `front=skip`。七组内部保持同一前端。若用户指定完整模式，在有原媒体、审核目录、模型资产和足够空间时，先用 `export SIDE="$JOB/features"` 和 `FRONT=all bash scripts/v228m_local.sh build` 单独新建缓存，另预留 plan 的 side_gib 加 2 GiB。缺少必需资产则停止并说明。
- 若存在哈希不符、缓存损坏、版本不匹配等异常，保留错误并停止。不要绕过校验或在失败后换模式重跑。

明确决定后只执行下面一条命令。`cached` 模式将最后一个词替换为 `cached`。

```bash
bash scripts/v228m_study.sh study
```

脚本按顺序完成测试、计划、七组各 24 步预检、七组各 2,000 步正式短训、M5 连续回放。固定保存 M0、M3、M5 权重。只用 fit 和 search。禁止擅自追加 8,000 步、全训、改分、自动选模型或打开 guard、validation。后台执行请记录进程号和日志，跟踪到完成，避免重复启动。失败时保留现场，报告首个错误、阶段、退出码和日志尾部。

## 交付

保留整个 `$JOB` 目录。报告 `$ROOT/revision.txt`、`plan.json`、`study/REPORT.md`、`study/summary.json`、`study-metrics.zip`、`stream/stream.json` 的实际位置。生成的指标包不包含模型权重。连续回放在指标包之后产生，需单独保留。权重、媒体、字幕、缓存、凭证全部留在本机。

用中文简要报告实际模式、提交、时长、显存、梯度裁剪率、覆盖率和所有组相对 M0 的表现。首先比较 M3 与 M0、M1、M2，检查关闭、乱序、异视频替换是否使错误增加。分别报告音频配对与 MSE 相对复制的收益、文字错配与清空差值、远期三模态贡献和有效秩，最后报告 M5 的 `bounded_minus_continuous` 及窗口数。明确区分旧 V22.7 的 8,000 步数据和本轮 2,000 步结果。未满足复验条件时如实汇报，不调整评分。

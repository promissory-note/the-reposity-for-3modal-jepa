# OpenCode 本机任务 · V22.8-M 的 D4 与 G0 对照

收到用户明确交付的本机运行指令后，用现有 DeepSeek V4.1 Flash 1214 会话执行一次。只运行本项目的本机实验。先读 [共享记忆说明](docs/V228M.md) 和 [动态注意力说明](docs/V228M_ATTENTION.md)。本次只执行 geometry，保留完整 D4，并从同一锚点独立训练去掉显式张量交互的 G0。不要复用之前已训练的 D4 权重。除非用户指定其他套件，不要启动整套联合训练。检查 `nvidia-smi` 和本机 JEPA 任务，已有任务占用显卡时保留现场，等空闲后再执行，禁止并行启动或终止别的进程。无需配置额外 API。不改旧工作区，不创建远程请求，不操作 runner，不推送 Git，不删除数据或下载新模型。

## 准备独立工作区

在原仓库用同一个 Bash 会话操作。若用户提供提交 SHA，先设置 `EXPECTED_REV`，必须匹配。旧工作区可以有未提交修改，保持原状。所有本机路径可按现有安装校正。其他套件仅在用户明确指定时修改下方 SUITE。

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
git merge-base --is-ancestor 236faedefb19223e2357c47f0bb2023706bd4c43 "$REV"
JOB="$(mktemp -d "$HOME/JEPA-v228m-XXXXXXXX")"
printf 'REV=%s JOB=%s\n' "$REV" "$JOB"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
test -f tests/test_v228m_geometry.py
export ROOT="$JOB/results"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export AUDIT="${AUDIT:-$OLD/full_check}"
export V21_READONLY_ASSETS="${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
export SUITE=geometry
export V228_STEPS=2000 V228_FIT=1024 FEATURE_BATCH=8 HORIZON=64
nvidia-smi
df -h "$JOB"
"$V21_PYTHON" -c 'import torch, torchvision, bitsandbytes, scipy; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
FRONT=all bash scripts/v228m_local.sh plan
```

核对 `plan` 中 fit、search 的平均远期秒数、覆盖完整窗口数、空历史数。核对旧 H4 缓存、字幕索引、锚点及其同目录 result.json。geometry 与 attention 均需至少 8 GiB 可用空间，combined 需 17 GiB，若用户只要求旧七组则设置 SUITE 为 memory 并预留 11 GiB。单进程 PyTorch 显存分配预算为 7.2 GiB，额外 CUDA 开销仍可能导致 OOM。如已有合法 EPIC 动作或声音 CSV，可导出 `EPIC_ACTIONS` 或 `EPIC_SOUNDS`，也可另选 `PROBE_LABELS` 窗口表。缺少标注时留空，禁止编造标签。

## 只执行一轮

优先复用之前 V22.8 同预算提取好的 `features` 目录。检查旧任务记录，或在 `$HOME/JEPA-v228-*/results/features/index.json` 中定位它。确认与旧版 2,000 步、1,024 个探针窗口对应，设置 `SIDE` 为该目录的绝对路径。完整模式会校验特征签名和分片。不得把 H4 原缓存当成 SIDE。

- 若已有匹配特征，选 `study`。使用全部近期旁路，原目录只读。
- 若没有已完成的特征目录，首轮默认选 `cached`，使用原 H4 三模态特征和残差旁路。先记录缺少 V22.8 特征的原因，报告中标明 `front=skip`。各组保持同一前端。该模式只能验证文字的时间分辨率和门控，不能测试额外的 Qwen 词组粒度。若用户指定完整模式，在有原媒体、审核目录、模型资产和足够空间时，先用 `export SIDE="$JOB/features"` 和 `FRONT=all bash scripts/v228m_local.sh build` 单独新建缓存，另预留 plan 的 side_gib 加 2 GiB。缺少必需资产则停止并说明。
- 若存在哈希不符、缓存损坏、版本不匹配等异常，保留错误并停止。不要绕过校验或在失败后换模式重跑。

明确决定后只执行下面一条命令。`cached` 模式将最后一个词替换为 `cached`。

```bash
bash scripts/v228m_study.sh study
```

脚本按顺序完成测试、计划、各组 24 步预检、各组 2,000 步正式短训及连续回放。geometry 只跑 D4、G0，共 4,000 步正式训练和 48 步预检，保存并回放两组权重。其他套件预算见动态注意力说明。只用 fit 和 search。禁止擅自追加 8,000 步、全训、改分、自动选模型或打开 guard、validation。后台执行请记录进程号和日志，跟踪到完成，避免重复启动。失败时保留现场，报告首个错误、阶段、退出码和日志尾部。

## 交付

保留整个 `$JOB` 目录。报告 `$ROOT/revision.txt`、`plan.json`、`study/REPORT.md`、`study/summary.json`、`study-metrics.zip`、`stream-d4/stream.json`、`stream-g0/stream.json` 与 `stream/stream.json`（如有）的实际位置。生成的指标包不包含模型权重。连续回放在指标包之后产生，需单独保留。权重、媒体、字幕、缓存、凭证全部留在本机。

用中文报告提交、SUITE、前端、真实历史覆盖、耗时和峰值显存。geometry 重点回答以下问题。

1. 核对两组种子、训练步数、样本流摘要、评估目标和探针是否一致。G0 的 reader_mode 应为 d4，explicit_interactions 为 false。出现不匹配时停止比较。
2. 读取 study/REPORT.md 中的显式张量交互消融表及 summary.json 的 geometry 字段。逐项报告 G0 减 D4 的分差、视听配对相对复制的收益、MSE、文字贡献及错配、未来有效秩、梯度裁剪率、裁剪前梯度范数 P95。结合 800 步和末步曲线，检查不同参与者的配对分差是否同向。
3. 比较精读次数、填充后 Token 数、读槽数及回放中的 bounded_minus_continuous 和有效样本量。没有足够历史时明确写出无法判断。单种子接近持平只说明尚未分出胜负，不调整评分或自动晋级。

如用户指定 combined，另对比 M3 与 M0–M2，以及 D2 与 D1、D3 和 D4 与 M5。对 attention 和 memory 按相应说明报告精读换位、记忆干预和各模态结果。禁止将 2,000 步数据与旧 8,000 步结果直接排名。

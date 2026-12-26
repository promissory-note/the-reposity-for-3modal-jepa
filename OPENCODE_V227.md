# 交给 OpenCode 的 V22.7 本机训练指令

收到用户明确发来的本任务后，在 Linux 训练机上用现有 DeepSeek V4.1 Flash 1214 会话执行。沿用现有环境，不调用其他付费模型。目标是验证延长训练能否帮助 V22.6，随后在同一基线上独立比较七个改动。0.60 只是研究目标。保持原来的缓存、评分、晋级阈值、训练预算和参数上限。

## 任务范围

默认运行一次 `study`，包含旧权重审计、预检、三个基线以及七个单项和一个同期对照。如果用户只指定 `pilot`，运行同名模式并在基线后结束。只启动一个进程串行训练。此次禁止执行 `confirm`，禁止接入 V23、再跑其他种子、改评分或部署权重。绝不创建 `REMOTE_RUN.json`，不操作 runner，不推送 Git，不上传权重、字幕、原始数据、缓存或凭证。保持旧工作区、未提交改动、旧环境及模型不变。

## 取代码和预检

在原 JEPA 仓库目录中使用同一个 Bash 会话。确认 origin 是 `promissory-note/the-reposity-for-3modal-jepa`。如果用户提供了指定提交，验证 `REV` 一致。不要从 main 启动。网络仅用于获取该仓库代码。若本机已是正确的独立干净工作树，也可核对提交后沿用它。找不到仓库时可以只克隆指定分支到全新目录。

```bash
set -euo pipefail
umask 077
case "$(git remote get-url origin)" in
  https://github.com/promissory-note/the-reposity-for-3modal-jepa|https://github.com/promissory-note/the-reposity-for-3modal-jepa.git|git@github.com:promissory-note/the-reposity-for-3modal-jepa.git) ;;
  *) echo '检查仓库地址，不打印含凭证的 URL'; exit 2 ;;
esac
git fetch --no-tags origin refs/heads/research/hades-v22.7
REV="$(git rev-parse FETCH_HEAD)"
git merge-base --is-ancestor 6a0bb51afb381698e3acf62e9476d76ccdfb3e5e "$REV"
JOB="$(mktemp -d "$HOME/JEPA-v227-XXXXXXXX")"
printf 'JOB=%s  REV=%s\n' "$JOB" "$REV"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export WORLD="${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}"
export ROOT="$JOB/results"
nvidia-smi
df -h "$JOB"
"$V21_PYTHON" -c 'import torch, bitsandbytes, transformers; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
```

阅读本文件和 `docs/V227.md`，确认没有异常改动。如果路径不同，只调整到现有匹配资产路径。核对旧 V21.2-H4 锚点目录有原始 result.json、V22 cap327 目录有 model.pt 和 result.json，缓存有 index.json。确保独立显卡空闲、接通电源、散热正常、输出盘剩余至少 14 GiB。避免系统休眠，不抢占已有 GPU 任务。不安装依赖、不改系统设置、不删除已有文件。若有阻碍，保留现场并报告原因。

## 执行一次

```bash
bash scripts/v227_study.sh study
```

若用户指定仅跑基线，将上面最后的 `study` 换成 `pilot`。使用可持久运行的本机终端会话，记录 JOB 和进程信息。追踪至结束，不因界面超时重复启动。只摘要读取日志，逐步记录由 Python 自动写入。监控显存与温度。若出现异常、OOM、非有限值、梯度缺失、哈希不符或磁盘不足，停止并记录首个错误及日志尾部。不要私自调整参数重跑。此版本不支持中途断点续训。

流程和预期输出如下。

1. `test`、`count`，核对控制模型和参数预算。`audit` 复算 cap327 的 search 分数，参考 0.54747868，绝对偏差超过 0.001 时脚本会停止。
2. `smoke` 跑 13 个配置，每个 24 步。按配置核对 `before_clip`、`clip_counts`、`active_steps` 及显存峰值。24 步只验证可运行性。
3. `baseline` 串行训练 V22.1、V22.2、V22.6，每个 8,000 步。同一余弦计划下记录第 800、4,000、8,000 步的 search 指标。保留最终权重。
4. `study` 继续执行 `screen`，根据锁定的基线报告选择基底，未达门槛就沿用 V22.1。对照和七个单项各 8,000 步。只留指标。selected 为空也算正常完成。全部共 88,000 次正式更新及 312 次预检。任何情况下都不接着运行完整训练。
5. 若之前已经成功完成 pilot，用户后来只要求补筛选，沿用同一 JOB、环境、提交，设置 `ROOT="$JOB/results"`，仅执行下方命令，切勿重新执行 study。

```bash
OUT="$ROOT/screen" SEED=43 QUEUE=128 bash scripts/v227_local.sh screen --lock "$ROOT/baseline/summary.json"
```

## 返回结果

保留 JOB 全目录，尤其是权重和出错时的日志。用中文汇报实际运行时间、REV、每阶段状态、ROOT 路径、各臂三点评分、delta、文字、视听 pair 相对 copy 的差值、三路 drops、各组梯度裁剪比例、增量秩、三次文字错配测试和按参与者平均的结果。检查 `paths` 是否实际使用多个分支。对照重跑差距也要汇报。注明哪些是 search 上的探索性结果、哪些还没有验证。

检查每个阶段的 `REPORT.md`、`summary.json` 以及同级 `*-metrics.zip`。返回这些路径和 `revision.txt`、`counts.json` 的位置。保留所有模型在本机。完成后停止，等待用户决定是否上传小型指标及开展下一阶段。

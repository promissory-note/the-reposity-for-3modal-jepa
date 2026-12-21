# 给 OpenCode 的本机任务 · HADES V19

使用原来跑 V18 的 Linux 或 WSL 电脑及 NVIDIA GPU。保持三模态 JEPA 和 560,344,252 个在线参数。本轮不蒸馏，不下载模型，不运行 V18 入口，不清理视频、旧权重或源码，不改入选条件，不自动部署。

## 一次执行

使用原环境 tav-jepa-c。若工作目录或资产已移动，先将 OLD、PARENT、VIDEO_CACHE 设置为本机对应的绝对路径。确认 OLD 仓库 origin 指向 promissory-note/the-reposity-for-3modal-jepa。

```bash
set -euo pipefail
export PATH="$HOME/miniconda3/envs/tav-jepa-c/bin:$PATH"
if [[ "${CUDA_VISIBLE_DEVICES-unset}" == "" ]]; then unset CUDA_VISIBLE_DEVICES; fi
export OLD="${OLD:-$HOME/Documents/tav-hades-v16}"
cd "$OLD"
export OLD="$PWD"
git fetch origin research/hades-v19
TREE="$(dirname "$OLD")/tav-hades-v19-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$TREE" FETCH_HEAD
cd "$TREE"
export OUT="$TREE/runs/v19_$(date +%Y%m%d_%H%M%S)"
nvidia-smi
bash scripts/v19_local.sh
python -m zipfile -t "$OUT-metrics.zip"
printf '完整目录 %s\n回传指标 %s\n' "$OUT" "$OUT-metrics.zip"
```

## 资产与训练

- PARENT 默认 `$OLD/runs/v16_1_target_20261220_212411/candidate/model.pt`，即 V18 和本轮共同起点 V16.1 C。脚本核验权重、分词器和清单。请勿换成 V18 候选。
- VIDEO_CACHE 默认 `$HOME/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt`。需要 stage26 清单对应的源媒体。入口在新工作树内为缺失媒体和分词器建链接，依次从 OLD 及 ~/Documents/TAV-JEPA-C 查找。无需 Qwen、onsets.pt、小主干缓存或历史 LFS 模型。
- 需要已有的 PyTorch、bitsandbytes、pytest 等训练依赖和支持 BF16 的 GPU。输出盘至少 10 GiB 可用。默认 SEED=42、STEPS=800、EVERY=100。运行回归、全宽合成检查和 18 步真实 GPU 预检后从 C 重新开始。batch=1、AdamW8bit、激活检查点。PyTorch 显存分配器限额约 7.2 GiB，检查时可用显存不足 512 MiB 会停止。8 GB 上的真实峰值需要实测。
- 两组串行训练。候选先检查第 0 步仅校准读出的结果，再搜索后续检查点。按选定步数用相同学习率计划和样本顺序重跑对照，再看复核与验证。若无合格候选，使用最后一步诊断。
- 遇到缺文件、校验错误、显存不足或非有限损失时保留工作树、报错和 run.log。记录 nvidia-smi、git 提交号、缺失路径。不要自行改小参数、切换 CPU、绕过校验或延长训练。

## 交付

保留整个 `$OUT`。回传 `$OUT-metrics.zip` 和 GPU 型号即可。自动包仅含 Markdown、TXT、JSON 和 JSONL，排除权重、原始媒体和 run.log。

先读 REPORT.md、train/summary.json，再看 train/candidate/locked.json、train/control/locked.json、train/guard.json、train/validation.json、各自的 motion.json 和 steps.jsonl。特别报告变化配对、词频对比、三路贡献和移除统一预测后的 MSE。

搜索通过时保留 train/candidate/selected.pt，否则仅有 train/candidate/diagnostic.pt。对照为 train/control/control.pt。worth_repeating=true 仅建议换种子复验。release 保持 false。

参阅 [设计及实测结果](reports/HADES_V19.md)。

# OpenCode 任务 · 用本机已训好的 A、B、C 验证 V17.1

本轮执行第 1 至 3 节，**只用 CPU，保留原目录和部署**。原机 560M 主干已有三套特征，先测真实任务收益。研究细节见 [报告](reports/HADES_V17_1.md)。不要合并旧分支，不上传模型、媒体、标签或原始缓存。

## 1. 准备

从原 V16 工作区执行。若工作区已移动，先找到包含以下两个 runs 目录的真实路径。激活之前已成功的 tav-jepa-c 环境。若 V17.1 已检出到独立工作区，确认提交后直接进入它。避免重复创建或覆盖工作树。

```bash
set -euo pipefail
export PATH="$HOME/miniconda3/envs/tav-jepa-c/bin:$PATH"
cd "$HOME/Documents/tav-hades-v16"
ORIGINAL="$PWD"
OLD="$ORIGINAL/runs/v16_20261220_141444"
REC="$ORIGINAL/runs/v16_1_target_20261220_212411"
CLIPS="$HOME/JEPA_Assets/V15/crema_clips"
QWEN="$HOME/JEPA_Assets/V15/qwen2.5-0.5b-instruct"
test -d "$OLD/downstream/control"
test -d "$OLD/downstream/candidate"
test -d "$REC/downstream/candidate"
test -d "$CLIPS"
git fetch origin research/hades-v17.1
TREE="$(dirname "$ORIGINAL")/tav-hades-v17-1-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$TREE" FETCH_HEAD
cd "$TREE"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=src:scripts:tests
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git rev-parse HEAD
python -m pytest -q -p no:cacheprovider tests/test_v1[2-7]*.py
python scripts/v171_review.py
```

最后一条只复查仓库内的云端结果。预期 V17 短句命中 354，实验分支 351，屏蔽 JEPA 后 349，共 528 条。三者都使用 V13 声学路径。云端的 experimental.pt 只适用于对应小主干。

## 2. 跑一次真实 A/B/C 复核

默认用原 Qwen 目录生成一次事件标签。若有上次的 V13 targets.pt，可以将下面的 `--qwen "$QWEN"` 改成 `--labels /绝对路径/targets.pt`，文件需要含同一 manifest 与 table。onsets.pt 属于训练教师，不能用作该标签文件。这里不会加载三套 560M 主干。

```bash
OUT="$PWD/runs/v17_1_cpu_$(date +%Y%m%d_%H%M%S)"
python scripts/v171_local.py --previous "$OLD" --recovery "$REC" \
  --clips "$CLIPS" --qwen "$QWEN" --out "$OUT"
cat "$OUT/REPORT.md"
python -m zipfile -t "$OUT-summary.zip"
```

脚本核对 A、B、C 每套的 CREMA、media、text 三个 gzip 文件摘要，以及特征来源、参与者、样本顺序、有效掩码和 CREMA 固定目标。只用原始缓存。若缺少 EPIC 输入，保留错误信息，另建新 OUT，把 `--qwen "$QWEN"` 换成 `--speech-only` 执行三套 CREMA。缺任何一套 CREMA 时记录缺项并停止，不修改摘要。单套调试可用 `scripts/v171_readout.py --cache ... --clips ... --out 新目录`。不可用单套结果代替横向比较。

## 3. 交付与停止

每套 10 种读出、每种 3 个种子。比较短句答对数、音视频未来首选和 MSE、各演员的变化以及去掉各通道后的差异。查看每套的 speech/locked.json 与 report.json。EPIC 分别看 media 和 text 的守门结果、错位对照、各模态移除和三模态齐全窗口数。不同缓存可能使用不同窗口，不直接相减。只在相同输入上判断增益。不要根据验证结果重挑种子或修改选择规则。

保留整个 OUT。向用户返回实际提交号、命令、REPORT.md、summary.json 与已核验的 `$OUT-summary.zip` 位置。压缩包只含实验 JSON 和中文表。若失败，返回具体异常和已完成部分。至此停止，不用额外消耗显卡。

## 单独实验，默认不执行

下列命令仅用于用户后续选择做 560M 续训时。恢复原机 CUDA 环境，确保新版工作区能访问原分词器、原媒体和视频缓存。GPU 版需要 OLD/onsets.pt、REC/candidate/model.pt、原 manifest、AdamW8bit 及至少 6 GiB 可用磁盘。先运行一对固定比例和动态调权。18 步显存预检通过后，各自从 C 开始 160 步。单进程显存上限 7.2 GiB，逐步记录剩余显存，阶段结束时不足 512 MiB 就中止后续实验。无法保证每台 8 GB 机器都能通过。

```bash
unset CUDA_VISIBLE_DEVICES
python scripts/v171_pair.py --previous "$OLD" --recovery "$REC" \
  --video-cache "$HOME/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt" \
  --stage adaptive --seed 42 --steps 160 --out "runs/v17_1_pair_$(date +%Y%m%d_%H%M%S)"
```

comparison.json 要求父模型、样本流、回放数、初始评估和目标摘要一致。两种未来的配对胜率与相对复制得分各占 25%。比初始和同期对照都高出 0.005 以上，且各项退步限制均通过，才标记值得复现。即使值得复现也不自动发布。其他可选阶段为 memory、correct、tensor 和单独对比排序的 matched。每次使用新输出目录。合成联调可用 `python scripts/v171_pair.py --demo --out runs/v171_demo_新编号`。

## 可选的云端结果重放

只重放读出的三批复核需要下载仓库 V9 的 LFS 主干和公开 CREMA-D 片段。在独立工作区执行，复用本机已有片段可省略下载选项。不要把下载的媒体提交进仓库。

```bash
git lfs pull --include="results/hades_v9_pilot/A_cosine_s42/model.pt"
python scripts/v171_confirm.py --world results/hades_v9_pilot/A_cosine_s42/model.pt \
  --routes weights/hades_v17_1/experimental.pt --clips runs/confirm_clips --download \
  --out runs/v171_recheck
python scripts/v171_review.py --reports runs/v171_recheck
```

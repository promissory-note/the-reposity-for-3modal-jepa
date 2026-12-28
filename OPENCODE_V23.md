# 交给 DeepSeek / OpenCode 的 V23 本机任务

## 第一阶段只处理数据

请在本机已有 JEPA 仓库使用 Bash，执行下方第一段代码。只做 CPU 测试、参数统计、H4 缓存检查和训练索引生成。完成后停止并发回摘要。不要开始 GPU 训练，不改动现有工作区、原视频、旧缓存、权重和 runner，不提交 REMOTE_RUN.json。若当前有运行中的训练占用资源，等结束后再操作。遇到错误保留日志，报告失败命令及最后 40 行，禁止删除原始材料或跳过校验。

沿用 V21.2-H4 环境和已有路径设置。若默认路径无效，先从旧的本机成功运行记录确定 OLD、CACHE21、ANCHOR、V21_PYTHON。使用独立工作树，不在训练目录切换分支。离线测试不需要重新下载 CNN、BEATs、Qwen 或视频。下面的 Git 操作需要联网。

```bash
set -euo pipefail
umask 077
git fetch --no-tags origin refs/heads/research/hades-v23
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor 7a37d9b7725608034ff295bf283757774615117a "$REV"
JOB=$(mktemp -d "$HOME/jepa-v23-XXXXXXXX")
printf 'JOB=%s REV=%s\n' "$JOB" "$REV" | tee "$JOB/version.txt"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export AUDIT23="$JOB/audit"
test -x "$V21_PYTHON"
test -f "$CACHE21/index.json"
test -f "$ANCHOR"
df -h "$JOB" "$CACHE21"
bash scripts/v23_local.sh test 2>&1 | tee "$JOB/tests.log"
bash scripts/v23_local.sh count | tee "$JOB/counts.json"
OUT="$AUDIT23" bash scripts/v23_local.sh audit 2>&1 | tee "$JOB/audit.log"
```

请返回 JOB 本地路径、REV、测试结果、audit.json 中的 summary、plan_sha、stride4_pairs 和 A6 可训练参数。无需发送完整视频、原文字幕、fit_plan.json 或模型。记录路径，之后沿用同一工作树。

### 数据检查的含义

- 复用 G0 的固定 V21.2-H4 缓存。核对索引身份、参与者分组、已登记分片的 SHA256、形状、有限性、视频音频配对以及字幕时序。只加载 fit/search 分片。每秒有四个 250 ms 的时段。原视频的帧率没有被修改。
- 计算可连续读取的缓存区间，遇到缺失分片就分段。统计至少 1、5、15、30 分钟的连续段数、总秒数、最长段和有历史字幕的窗口数。秒数按连续区间计，不能把重叠训练窗口长度相加。历史文本包括 H4 允许的已结束字幕沿用。缺字幕保留空掩码。
- summary 描述原有缓存，fit_plan.json 只包含 stride4 子集的训练对。沿用同视频间隔至少 5 秒的既定配对。种子 43 的顺序索引应有 40,067 对。A5/A6 两路各自沿时间向前，训练时重建计划并核对清单。换种子时按新种子重排视频。
- 当前代码不把新 EPIC 文件直接混进此对照。遇到新的视频或不同缓存，报告其独立路径与大小，保留供后续单独建库。缓存错配、缺文件、哈希失败时停止，报告问题，不改指纹、不填零修补。原始媒体质量、音画偏移和标签语义还需要独立检查。

## 以下阶段留待明确启动训练后使用

在之前的工作树和同一环境下执行。若换了终端，先恢复 JOB、AUDIT23、OLD、CACHE21、ANCHOR、V21_PYTHON。单个输出目录必须全新。保留所有 logs，任何一步失败就停止。不能强杀其他进程。使用已有支持 BF16 的 CUDA 环境及 bitsandbytes。

```bash
cd "$JOB/src"
export AUDIT23="$JOB/audit"
nvidia-smi
df -h "$JOB"
ARM=a6 OUT="$JOB/smoke-a6" bash scripts/v23_local.sh smoke
```

先审查 24 步的峰值显存、非有限数值、梯度、各加权项和读取长度。预检不保存权重。完整实验每组约需 2.25 GB 权重空间，预留额外余量。预检通过后才按下列模板逐组运行，禁止自动跑完全部阶段。

```bash
set -euo pipefail
export ARM=ramp STEPS=800 SEED=43
export OUT="$JOB/$ARM-s$SEED-n$STEPS"
bash scripts/v23_local.sh study 2>&1 | tee "$OUT.log"
```

按 docs/V23.md 的阶梯验证。每次使用新 OUT。交付 REPORT.md、result.json 和同级的指标 zip，保留本地 model.pt。不要把指标包当成权重。若只收到数据准备指令，就在第一阶段结束后停止。

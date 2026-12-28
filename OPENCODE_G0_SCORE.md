# G0 评分引导实验

只在用户明确要求本机运行时执行。本轮要检验的问题是，加入逐步可微评分后，模型在未参与反向传播的窗口上，能否更准确地预测未来及其变化。原 G0 完整轮次照常完成。本目录属于独立分支，原工作区、旧权重、数据和 runner 都不改动。

## 训练分

每个训练对来自同一视频内相隔至少 5 秒的两个 fit 窗口。先完成历史输入的前向计算，再用实际未来评分。固定标签和复制基线不接收梯度。两组均记录训练分，仅 guided 参与反向传播。

对正确误差 e 和参照误差 b，使用 s(e,b) = 0.5 + 0.5 × (b − e)/(b + e + 0.02)。误差用均方误差，0.5 对应打平。分母常数用于抑制几乎不变的片段产生过大梯度。

| 比重 | 项目 | 计算方式 |
|---|---|---|
| 50% | 视听误差 | 每种模态分别取复制最近有效历史和全零输出中误差较小者作参照。训练时若该模态被遮掉，就跳过它。 |
| 30% | 内容和变化配对 | 将预测与同一视频的真实未来、另一个窗口的未来比较。再对各自减去历史基线的变化量做同样比较。取两个分数中较低的一个。 |
| 20% | 未来文字配对 | 用预测文字的时间均值匹配真实未来字幕向量和配对窗口的未来字幕向量。两边都要有有效且不重复的目标。 |

若某一项无有效样本，记中性分 0.5 且梯度为零。日志记录有效数量。原来的 JEPA 损失、记忆损失和动态注意力损失都保留。总损失为 L原 + λ × (0.5 − S训练)。对照组 λ 为零，引导组在训练前 5% 步数内线性增至 0.20。系数属于待验证的实验选择。每步复用已有的同一次预测，不增加模型参数。

训练分只作优化信号。旧综合分、有效秩、移除模态后的贡献、文字错配、梯度裁剪率均独立记录。这样可以检查模型有无通过牺牲文字或其他能力抬高训练分。旧综合分没有改权重，search 不参与更新、调学习率、选点或早停，guard 和 validation 不读取。

## 本机操作

等其他 GPU 任务结束后再运行。复用已有 H4 数据、虚拟环境和硬件。不要结束正在运行的进程。在原仓库的 Bash 中执行，路径可按本机已有位置设置。不要在已有任务的源码目录中切换分支。旧任务的源码校验与本分支不同，不可把旧检查点当成本轮的续训状态。

```bash
set -euo pipefail
umask 077
git fetch --no-tags origin refs/heads/research/hades-v22.8-m-score
REV=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor 74c4ee3bdb7f01b8d154af00deb74e87e685249b "$REV"
JOB=$(mktemp -d "$HOME/JEPA-G0-score-XXXXXXXX")
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
printf 'JOB=%s REV=%s\n' "$JOB" "$REV"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi
df -h "$JOB"
exec 9>>"$HOME/.jepa-v228m.lock"
flock -n 9 || { echo "已有任务持锁，停止"; exit 1; }
bash scripts/v228m_local.sh test tests/test_score_guide.py
args=(--cache "${CACHE21:-$OLD/cache}" --anchor "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}" --seed 43)
"$V21_PYTHON" -m v228m.score_study "${args[@]}" --steps 24 --out "$JOB/smoke" 2>&1 | tee "$JOB/smoke.log"
"$V21_PYTHON" -m v228m.score_study "${args[@]}" --steps 8000 --out "$JOB/study" 2>&1 | tee "$JOB/study.log"
```

使用 skip 前端、64 秒历史、stride4 的 40,067 个训练对中按种子 43 抽取的前 8,000 对。两组依次从相同的 H4 锚点训练，模型、学习率、遮蔽策略和数据顺序相同。两组在 800、2,000、4,000、8,000 步使用原 458 窗口的 search，最后也复核 460 窗口的原始 search。两套窗口有重叠。每组 8,000 步用于筛选方案，不能拿来替代完整 Epoch 或与不同训练预算的历史分数直接作因果比较。

预留至少 14 GiB 空间以存放两轮共四个最终检查点和日志。没有断点续训或自动重跑。中途异常保留目录与日志。不要改校验、下载模型、自动提交远程任务或上传权重。

## 如何作判断

优先读 study/REPORT.md、study/summary.json 与 study-metrics.zip。保留整个 JOB。

1. 看最后一步的 delta、video_mse_gain 和 audio_mse_gain。增益等于复制误差减预测误差。相对对照提高和绝对超过复制基线分开汇报。
2. 看 text、三模态贡献、wrong_minus_matched、有效秩和梯度裁剪率。训练分上涨但真实任务变差时保留原版。检查逐步日志的 original_loss 与 fit_score，切勿直接比较两组总损失。
3. 查看 dense_score 是否支持主评估的方向。种子 43 只用于初筛。若有一致改善，再单独授权以 44、45 复验。没有自动选优、合并或部署。

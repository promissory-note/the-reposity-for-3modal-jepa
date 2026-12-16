# OpenCode 执行任务 · HADES V4

请在原 Linux 训练机上执行下列工作，先复核 V3，再完成 V4 对照训练。使用原有 PyTorch 和合法 EPIC 数据。最终给出逐模态结果、失败项和下一步建议。不要上传媒体、标注、缓存或新权重，不要自动替换现用模型。代码分支为 [research/hades-v4](https://github.com/promissory-note/the-reposity-for-3modal-jepa/tree/research/hades-v4)。先读 [云端报告](reports/HADES_V4.md)。

## 1. 与已有训练隔离

先看 `git status -sb`、`git remote -v`、`git worktree list`、`nvidia-smi` 和 `df -h .`。保留 V3 进程、未提交文件、缓存和 runs。不要在运行中的目录切换分支。若同一块显卡正忙，先做 CPU 工作，等待它空闲后再开始 GPU 阶段。复用原 Conda 环境 `tav-jepa-c`。以下命令在确认 origin 为用户原仓库后执行，使用未占用的 worktree 名称。若已有对应 V4 工作树则复用。

```bash
raw=$(realpath -e data/raw)
git fetch origin research/hades-v4
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-hades-v4 FETCH_HEAD
cd ../tav-hades-v4
git log -1 --oneline
git lfs pull --include="results/hades_v3_screen_2026-12-16/models/*/best.pt,results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt"
if [ ! -e data/raw ] && [ ! -L data/raw ]; then ln -s "$raw" data/raw; fi
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export V4_OUT="runs/hades_v4_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$V4_OUT"
set -eo pipefail
bash scripts/train_v4.sh check | tee "$V4_OUT/tests.log"
bash scripts/train_v4.sh demo | tee "$V4_OUT/demo.log"
```

如果项目里的 data/raw 是已有目录，核对其中的路径是否可读，只有在缺少对应目录时才链接原数据子目录。检查 `configs/real_stage26.yaml` 中绝对路径的只读视频缓存，缓存不存在时数据集将尝试原视频。只用 `data/real/stage26_trainval.jsonl`。不读取测试集。保留同一终端的 `V4_OUT`，新实验换空目录。

## 2. 先用冻结模型验证时钟假设

```bash
bash scripts/train_v4.sh frozen | tee "$V4_OUT/frozen.log"
```

默认 CPU。显卡空闲时可在命令前加 `V4_DEVICE=cuda`。此阶段对 trial 03 和教师文件校验 SHA-256，校准只用训练集，然后对 80 个验证窗口以真实输入及保留原时间戳和掩码的无内容输入分别推理。输出 `frozen/{prior.json,metrics.json,validation.jsonl}` 与 `teacher.pt`。白化教师沿用 trial 03 的配置，教师只提供训练监督，预测端没有未来标签。

* 在 `frozen/metrics.json` 复核 raw 的参与者宏平均 MSE。文字约 0.834396、音频约 0.036176、视频约 0.027256。任一绝对偏差超过 0.001 时先查清单、解码、缓存、帧时间、分词器、权重和 completed 策略。这个容差是本次复现实验的排查线。
* 在 scores 中按参与者、by_video 中按视频分别查看 `clock_cosine` 与 `clock_minus_full_U`。重点看 P29_04、P30_01。差值为正说明真实内容降低了预测误差。保持内容只改过去帧时间时，比较 `grid_minus_full_U` 和 `grid_cosine`。另列 `text_prior`、`text_blend`、`text_blend_half_video_text` 和原始值。若真实帧时间的结果与模拟不符，保留反例，继续按下表做受控实验，报告里下调时钟假设的置信度。
* 如果有原始视频和缓存，记录 ffprobe 的帧率与实际解码帧 PTS，核对缓存使用的时间是否做过舍入。请勿用猜测帧率替换原始时间。completed 只说明片段在窗口内结束，无法保证线上字幕在该时刻已到达。

## 3. 在单卡上串行训练

```bash
bash scripts/train_v4.sh pilot | tee "$V4_OUT/pilot.log"
bash scripts/train_v4.sh screen | tee "$V4_OUT/screen.log"
```

先完成 2 次 20 步试跑。检查峰值保留显存、NaN、跳步和三模态样本计数。再跑下列 6 次 400 步对照，均为 seed 42，四层预测器，固定白化教师，关闭记忆，微批量 1，梯度累积 16，PyTorch 分配器预算 7.2 GiB。训练期间不同时运行其他 GPU 任务。脚本逐次核对真实三模态样本、验证集合、训练常量和步数。脚本拒绝覆盖已存在的训练结果。中断后请保留现场，在确认输入与代码一致时按原命令只给未完成的那一次 `tav_jepa.experiment` 加 `--resume auto`，需要存在 `checkpoints/last.pt`。用 `scripts/check_v4.py` 检查完成的结果。没有检查点时在新目录重跑缺项。

| 目录前缀 | 要检验的问题 |
|---|---|
| none | trial 03 复训基线，保留原帧时间 |
| grid | 固定帧时间格中心的影响 |
| grid_horizon | 再加入四个预测时刻各自的历史中心 |
| content | 再关闭目标视频编码器的帧位置编码 |
| residual | 只更改观测输出头，以训练均值为起点 |
| content_residual | 在 content 上更改观测输出头 |

## 4. 交付结果

逐次读取 `screen/*/comparison.json` 和 `metrics.json`，在 `$V4_OUT/REPORT.md` 汇总每个参与者、各模态 MSE、最佳简单对照、交换预测后的增量、内容对照、有效秩、语义宏召回及覆盖、显存、耗时和运行版本。保留验证窗口明细。`minus_best_baseline < 0` 表示优于三种简单预测的最小误差。`shift_minus_mse > 0` 表示交换同视频不同时间的预测后误差增大。仅当同一模态同时具有这两项优势，且多数参与者通过内容对照，再考虑扩大实验。若所有候选都不满足，请明确写出，无需继续增加计算量。

本轮不自动晋升。建议下一轮独立固定候选并加新参与者，用种子 42、43、44 与基线配对复验。先确认输入内容的贡献，再单独接入双时间尺度记忆，比较正常、置零、反序以及同预算无记忆分支。V3 旧搜索不能用 V4 脚本续跑，程序会核对源码指纹。

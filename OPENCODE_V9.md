# 给 OpenCode 的 V9 复验任务

仓库为 `promissory-note/the-reposity-for-3modal-jepa`，分支 `research/hades-v9-atg`。请先读 [V9 结论与限制](reports/HADES_V9.md)。请在新工作树操作，保留原来的 V8 工作树、本地教师缓存和数据。请逐阶段记录命令、退出码与指标。默认只跑阶段 1。收到本机使用者的训练任务时再跑阶段 2 和 3。

## 1. 独立工作树与离线校验

在现有仓库根目录执行。建议复用原始 V9 运行的 `tav-jepa-c` 环境。Git LFS 仅拉取这次需要的权重。若目录已经存在，选择新目录并同步调整变量。

```bash
set -euo pipefail
git fetch origin research/hades-v9-atg
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-v9-review origin/research/hades-v9-atg
cd ../tav-v9-review
git lfs pull --include="results/hades_v9_pilot/*/*.pt,results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export V9_RUN="runs/v9_$(date +%Y%m%d_%H%M%S)"
bash scripts/test_core.sh
bash scripts/v9_local.sh offline
```

在同一终端继续，跨终端先恢复环境变量及同一 `V9_RUN`。四个 SHA-256、每组 697 个顶层张量和额外状态必须通过校验。核对 `reports/v9` 中的记录。浮点计算、CPU 时间和张量环拟合可能随平台变化。禁止通过放宽检查把指针文件当权重。训练快照不要用无限制反序列化。

### 试用问答与导出

```bash
A=results/hades_v9_pilot/A_cosine_s42/model.pt
python scripts/v9_transfer.py --world "$A" --heads weights/hades_v9/A.pt \
  --question "What do plants use to make food?" \
  --choice sunlight --choice plastic --choice metal --choice glass
python scripts/v9_export.py --world "$A" --semantic --out "$V9_RUN/dense.pt"
python scripts/v9_export.py --world "$A" --semantic --mode triangle --out "$V9_RUN/triangle.pt"
```

问答会分别给出四种读出器的结果，仅支持 2 至 5 个英文候选。换用 B 或 V3 时必须匹配相应主干与读出器包。导出器生成统一未来预测模型。省略 `--semantic` 会删除未来文字语义头。`dense` 是保留原计算的裁剪版。`triangle` 有损，仅用作实验。载入方式如下，`context` 取自 `prepare_batch` 的历史输入，不能混入未来。

```python
from tav_jepa.compact import CompactForecast
reader = CompactForecast.load(path)
prediction = reader(context)
```

## 2. 原始媒体复验

原 V9 的工作树通常为 `/home/promissory/Documents/tav-hades-v8`。核对目录并复用其原始 EPIC 只读链接，确认显卡没有被其他任务占用。不要改写旧文件。此阶段会在 CPU 上逐项比较完整及压缩模型，之后用单卡诊断 A/B 和拟合训练均值。

```bash
OLD=/home/promissory/Documents/tav-hades-v8
test -d "$OLD/data/raw"
if [[ ! -e data/raw && ! -L data/raw ]]; then ln -s "$OLD/data/raw" data/raw; fi
export V9_TEACHER="$OLD/runs/hades_v9_pilot/teacher_qwen.pt"
nvidia-smi
bash scripts/v9_local.sh media
```

核对 `$V9_RUN/media/wires.json`。应覆盖全部 80 个验证窗口，`only` 和 `dense` 在保留输出上的最大绝对误差须不超过 1e-5。报告每个模态相对 full 的 MSE 变化，不能仅报告统一向量偏差。A、B 分别查看各自 `COLLAPSE_REPORT.json` 和 `MODALITY_ANALYSIS.json`。诊断只回传四批常规损失，不能代替有教师的训练梯度记录。检查 `center/prior.json` 元数据为训练分区。本阶段失败时记录原因，不进入长训。

## 3. 先做一个种子的配对训练

```bash
bash scripts/v9_local.sh pair 42
```

每次按顺序从头训练两组，各 400 步，仅末步验证。两组使用相同的 V9 教师缓存、低显存配置和数据顺序，禁用原型损失和液态记忆。`standard` 沿用 A 的观测头。`residual` 使用训练均值加小残差。缓存与原交付不一致时先查明来源，新生成的缓存请单独记录成新实验。脚本设定的显存预算为 7.2 GiB，仍需记录实测峰值。遇到 OOM、非有限损失、分区重叠或非预期输出目录时保留日志并停止该阶段。

首个种子技术检查通过且本次任务包括完整三种子复验时，顺序执行下列命令。不要根据第一个种子成绩改变其他种子的超参数。

```bash
bash scripts/v9_local.sh pair 43
bash scripts/v9_local.sh pair 44
```

按种子、参与者、有效样本数报告三路 MSE 与训练均值之比、同视频错位代价、去模态变化、语义宏召回、文字 token 和窗口有效秩。报告三种子的范围和所有退化项。若某一模态仍不如常数或错位后没有变差，先排查对应路径。新参与者复核前保持原有默认模型。交付日志、配置、指标和权重摘要，跳过原始媒体、教师缓存与第三方模型。不要自动合并或替换历史版本。

## 可选的科学问答复现实验

复用 V8 题库。`ROOT` 应包含 `Train.jsonl`、`Dev.jsonl`、`book.zip`、`sci.zip`、`Blind.jsonl`，训练旧主干读出器还需要旧版的 `jepa.pt` 特征缓存。数据准备见 [V8 说明](OPENCODE_V8.md)。本组在 CPU 上运行，不需要 Qwen 或 MiniLM 推理。

```bash
ROOT="$OLD/runs/v8"
python scripts/v9_transfer.py --world "$A" --heads weights/hades_v9/A.pt \
  --arc "$ROOT/Blind.jsonl" --out "$V9_RUN/replay_A.json"
python scripts/v9_suite.py --root "$ROOT" --out "$V9_RUN/qa"
python scripts/v9_questions.py --root "$ROOT" --out "$V9_RUN/qa/V3"
python scripts/v9_pack.py --heads "$V9_RUN/qa/A_cosine_s42" --out "$V9_RUN/new_A.pt"
```

A、B 分别用对应的冻结文字编码器重算训练特征。`Blind.jsonl` 是此前评测过的 ARC-Easy 去重分区，仅供回归。不要在此选择超参数。

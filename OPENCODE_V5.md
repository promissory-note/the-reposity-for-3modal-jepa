# OpenCode 任务 · 在本地验证 HADES V5

请在原 Linux 训练机执行。使用 [research/hades-v5](https://github.com/promissory-note/the-reposity-for-3modal-jepa/tree/research/hades-v5) 和现有 PyTorch 环境，先阅读 [研究报告](reports/HADES_V5.md)。保留旧分支、训练进程、权重、缓存和未提交文件。只使用训练及验证数据。不上传本地媒体、标注或新训练结果，不自动替换模型。

## 1. 准备独立工作目录

核对 `git status -sb`、`git remote -v`、`git worktree list`、`nvidia-smi` 和 `df -h .`。确认 origin 指向用户的 promissory-note/the-reposity-for-3modal-jepa。建议在含原始 data/raw 的项目目录执行以下命令。如果已有此分支对应的独立工作树，直接复用它。新建时使用未占用的目录名。

```bash
set -eo pipefail
raw=$(realpath -e data/raw)
git fetch origin research/hades-v5
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-hades-v5 FETCH_HEAD
cd ../tav-hades-v5
git lfs pull --include="results/hades_v3_screen_2026-12-16/models/*/best.pt,results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt"
if [ ! -e data/raw ] && [ ! -L data/raw ]; then ln -s "$raw" data/raw; fi
export PYTHONPATH=src
export V5_OUT="runs/hades_v5_$(date +%Y%m%d_%H%M%S)"
export V4_OUT="$V5_OUT/reference"
mkdir -p "$V5_OUT"
git rev-parse HEAD | tee "$V5_OUT/revision.txt"
```

目录已存在时核对原始数据链接，避免覆盖。记录 `V5_OUT`，所有命令复用它。没有原视频时仍能从已有 V5 工作树运行下节全部 CPU 命令。已确认 CPU 使用 PyTorch 2.8，原机可保留原 CUDA 版本。

## 2. CPU 自检与轻量实验

```bash
bash scripts/train_v5.sh check | tee "$V5_OUT/tests.log"
bash scripts/train_v5.sh demo | tee "$V5_OUT/demo.log"
bash scripts/train_v5.sh controls | tee "$V5_OUT/controls.log"
bash scripts/train_v5.sh text | tee "$V5_OUT/text.log"
```

`demo` 在微型三模态媒体上训练四组各 3 步，跑通先验、低秩预测和自动选择。`controls` 检查加法、三路乘积、噪声和有延迟的模拟反馈。`text` 只需要三份 V3 权重和 trainval 标注，重新生成文字侧的小头及擦除词 ID 对照。云端 24 次合成训练已经执行过。如需完整复现，用 `bash scripts/train_v5.sh benchmark`，对照 `reports/V5_NEURAL.json`。不同媒体文件路径会改变清单摘要。

## 3. 本地原始音视频实验

先确认 `data/real/stage26_trainval.jsonl`、分词器和原始媒体可用，旧 GPU 作业如尚未结束则串行等待。首次在本目录运行需要生成 V4 冻结对照和教师，已有匹配结果时直接指定其 `V4_OUT`。不要复用不匹配的清单或篡改摘要。

```bash
bash scripts/train_v4.sh frozen | tee "$V5_OUT/frozen.log"
bash scripts/train_v5.sh pilot | tee "$V5_OUT/pilot.log"
```

核对冻结 trial 03 的 80 个验证窗口、3 名参与者和 5 个视频。原始文字、音频、视觉 MSE 约 0.83440、0.03618、0.02726，各项绝对偏差超过 0.001 时先排查缓存及解码。报告无内容输入的 `clock_cosine`、`clock_minus_full_U` 和只改变帧时间的 `grid_minus_full_U`。试跑每组 20 步，检查 NaN、显存、跳步、三模态样本和完整报告。

```bash
bash scripts/train_v5.sh screen | tee "$V5_OUT/screen.log"
```

正式对照在单卡串行执行，共 4 组 × 3 种子 × 400 步。采用低显存配置、7.2 GiB 分配器预算、相同白化教师、V4 content、关闭记忆。base 组无新增分支，add 组等参数加法，cp 组有限精度乘法，float 组浮点乘法。中断保留已完成数据。完整阶段重跑请换空的 `V5_OUT` 并继续指向匹配的 `V4_OUT`。部分重跑时从脚本取出对应单次命令，存在 `checkpoints/last.pt` 且源码、清单、配置及步数一致时可加 `--resume auto`。按脚本尾部重新生成对照和汇总。

将 `screen/summary.json`、每次 `comparison.json` 和 `screen/tav/metrics.json` 汇总到 `$V5_OUT/REPORT.md`。报告分种子结果、各参与者收益、逐模态时间错位增量、显存、时间及失败项。冻结小头固定使用 cp 的 seed 42，以免从多次验证里挑最好一次。至少要求候选在同一模态上同时优于简单先验和时间错位对照，且多数参与者通过 V4 内容对照，再考虑独立新参与者复验。乘法需和等参数量加法比较。单看有效秩、内部潜向量损失或者一个随机种子的排名都不足以晋升。若没有可靠增益，请如实报告并结束本轮。

## 4. 直接加载现有文字修正

以下用 trial 02 举例，`context` 为 `prepare_batch` 已处理好的历史输入。03、08 各有对应的 `configs/v5_text_03.json`、`configs/v5_text_08.json`。加载时检查原权重摘要、分词器和标注策略。此功能对原始输出没有覆盖。

```python
from tav_jepa.forecast import forecast, load_world
from tav_jepa.training.tensor_search import load_heads

world = load_world("results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt")
heads = load_heads("configs/v5_text_02.json")
result = forecast(world, context, tensor_heads=heads)
raw = result["observations"]["text"]
corrected = result["tensor_observations"]["text"]
```

## 5. 持续学习接口

只有 `verified` 策略、具备真实发布时间且允许用于学习的数据流，才使用在线接口。现有 completed EPIC 小头只做离线实验。可以用上面 `demo` 产生的 `demo/tav/heads.pt` 及对应 `demo/cp_42/model.pt` 测试。每条独立数据流、每个输出模态各创建一次 `GuardedStream`。若搜索退回先验，跳过该模态。下面假设只处理 batch 中第一个窗口。真实反馈要在后续实际收到时另行处理。

```python
from tav_jepa.training.tensor_stream import GuardedStream

stream = GuardedStream.for_head(heads, "text")
result = forecast(world, context, tensor_heads=heads)
ticket, prediction = stream.issue(
    t, t + 1,
    result["tensor_features"]["text"][0],
    result["tensor_observations"]["text"][0],
)
# 后续收到允许学习的真实标签时，用同一流实例登记。
stream.feedback(
    ticket, now, available_at, target, valid, approved=training_eligible
)
```

`target` 为四时刻未来观测描述符，`valid` 为长度 4 的布尔掩码。用 `descriptors` 构造目标，实际收到完整窗口标签的时间满足 `t + 1 ≤ available_at ≤ now`。无授权或永久缺失的窗口可调用 `stream.expire(ticket)`，不要用模型自己生成的标签替代。默认最多 32 个待反馈窗口和 256 次更新。进程退出后修正丢弃，主干权重保持原样。

# TAV-JEPA-C · HADES V13

[实验报告](reports/HADES_V13.md) · [交给 OpenCode 的任务](OPENCODE_V13.md) · [小型权重](weights/hades_v13) · [实测和复核](reports/v13)

V13 增加短时语音识别、四步未来匹配、事件起止监督和科学问答比较器。16 位新演员的六选一短句识别从 74/192 提升到 115/192。中心化未来匹配有改善，常识迁移、文字塌缩与三模态互补仍待解决。原有默认权重保持不变。

## TAV-JEPA-C · HADES V12

[实验报告](reports/HADES_V12.md) · [交给 OpenCode 的任务](OPENCODE_V12.md) · [适配器与读出权重](weights/hades_v12) · [实测记录](reports/v12)

V12 在冻结的 V9 主干上加入等宽张量交互、连续遮蔽、门控残差、液态记忆和多步纠错。三种子音视频综合误差下降约 2.5%，文字塌缩仍待解决。真实同步三路需用本机 EPIC 媒体复验。保留旧版默认行为。

## TAV-JEPA-C · HADES V11

[实验报告](reports/HADES_V11.md) · [交给 OpenCode 的任务](OPENCODE_V11.md) · [原生文字权重与控制器](weights/hades_v11) · [实测记录](reports/v11)

V11 可单独训练 JEPA 文字编码器，分开评估语义和事实检索，并在十种等参数拓扑上实测液态早停。两份主干均有原生文字提升，常识迁移仍落后于 V10。保留旧版默认行为，V11 作为实验分支。

## TAV-JEPA-C · HADES V10

[固定总参数的能力实验与自进化](reports/HADES_V10.md) · [OpenCode 本机复核](OPENCODE_V10.md) · [候选权重](weights/hades_v10) · [原始结果](reports/v10)

V10 用音视频私有解码器的跨层共享换取蒸馏知识容量。提供三模态候选共享计算、同宽结构选型和独立替换检查。问答有改善且存在子任务退化，保留 V9 默认行为。

## TAV-JEPA-C · HADES V9

[交付复核与算术张量几何实验](reports/HADES_V9.md) · [OpenCode 复验与配对训练](OPENCODE_V9.md) · [三组问答读出器](weights/hades_v9) · [原始交付](results/hades_v9_pilot)

V9 增加了按输出裁剪、解码器跨层张量压缩和小型问答读出器。旧版 400 步主干与 A/B 的 20 步试跑分别报告。压缩后的真实音视频表现待本机验证。旧接口保持不变。

## TAV-JEPA-C · HADES V8

[实验与限制](reports/HADES_V8.md) · [交给 OpenCode 的训练任务](OPENCODE_V8.md) · [六份轻量权重](weights/hades_v8) · [独立复测和在线反馈](reports/HADES_V8_REPLICATION.json)

V8 增加英文科学选择题读出、词汇蒸馏、概念预测、句子检索和延迟反馈保护。原三模态主干保持冻结。复测中等权融合在 2,239 道保留题上答对 1,267 道。尚未达到通用语言模型目标。

安装 `requirements-cpu.txt` 中的依赖后，可先用单份概念表离线推理。下列命令无须下载主干或教师模型。

```bash
bash scripts/train_v8.sh ask --mode concept --question "What do plants use to make food?" \
  --choice sunlight --choice plastic --choice metal --choice glass
```

## V8.1 英文句对与增量学习

[结果与失败案例](reports/HADES_ORDER.md) · [读出器](weights/hades_order) · [OpenCode 训练与复核](OPENCODE_V8.md) · [打包验证](reports/HADES_ORDER_RELEASE.json)

给定两个英文句子，判断是否表达相同意思。轻量模式 `protected` 不需要 JEPA 权重，带主干的对照使用 `protected_native`。这是独立的研究接口，未改变原问答或三模态模型的默认行为。

```bash
bash scripts/train_order.sh compare --mode protected "Mira arrived before Leo." "Leo arrived after Mira."
```

## TAV-JEPA-C · HADES V7

[研究记录与限制](reports/HADES_V7.md) · [OpenCode 复现和训练任务](OPENCODE_V7.md) · [蒸馏读出权重](weights/hades_v7) · [延迟反馈结果](reports/HADES_V7_STREAM.json)

从已结束的英文动作描述预测下一动作。已有 V3 02 号主干和三个小型蒸馏头即可执行下列命令，无需加载 Qwen。分支同时包含延迟反馈、可选三模态原型损失和 ARC 科学问答对照。当前未达到通用智能目标。原主干和默认推理保持不变。

```bash
git lfs pull --include="results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"
bash scripts/train_v7.sh predict --event 1 "open fridge" --event 2.7 "take milk"
bash scripts/train_v7.sh check
```

另有 [真实音视频台词匹配实验](reports/CREMA_V7.md)，提供 [六句匹配权重](weights/hades_v7/crema.pt)。支持纯音频、纯视频和双流文件。在已设置 PYTHONPATH=src 后运行 `python scripts/crema_predict.py --clip 文件路径`。

## TAV-JEPA-C · HADES V6

[算术张量几何原文、定理与 JEPA 实验](reports/ATG.md) · [OpenCode 复核任务](OPENCODE_ATG.md)

本分支基于 `804c35d`。根据 OpenAI 的 [Arithmetic tensor geometry](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026) 实现共享索引的几何权重、结构替换必要条件与几何预算搜索。V5 原算法保持可用，V6 是可选实验。以下 CPU 命令可以复现数学对照，无需下载模型。

```bash
export PYTHONPATH=src
python scripts/atg_lab.py --controls --out runs/atg_math
bash scripts/test_core.sh
```

## TAV-JEPA-C · HADES V5

[研究报告及逐项结果](reports/HADES_V5.md) · [OpenCode 本地任务书](OPENCODE_V5.md)

V5 基于 `1fa6639`，探索低秩多模态交互、按参与者筛选的冻结预测头和有延迟反馈的持续学习。新增分支按配置启用，原始 V3 和 V4 权重与默认推理保留。下列 CPU 命令不需要 EPIC 原视频。第三条使用三份 V3 LFS 权重重新拟合文字修正头。

```bash
bash scripts/train_v5.sh check
bash scripts/train_v5.sh demo
bash scripts/train_v5.sh text
```

以下为历史说明。V5 使用本页顶部任务书。

## TAV-JEPA-C · HADES V4

[OpenCode 训练任务](OPENCODE_V4.md) · [三份新权重的审查和 27 次合成训练](reports/HADES_V4.md)

V4 基于用户上传权重的提交 `ea85396`。保留 V3 权重和默认推理接口，加入真实帧时间对照、时间格干预、按预测时刻中心化、文字分路校准、残差观测头和更严格的自进化筛选。先复核固定输入的预测，再训练候选。原始 EPIC 媒体保留在本地。

```bash
bash scripts/train_v4.sh check
bash scripts/train_v4.sh demo
```

以下为历史说明。旧的 V3 搜索请在原分支继续，V4 训练以本页顶部任务书为准。

## TAV-JEPA-C · HADES v3

[交给 OpenCode 的训练任务书](OPENCODE_TRAINING.md) · [算法、云端实验和限制](reports/HADES_V3.md)

本分支基于 `c767752`，保留原三模态 JEPA 的历史输入和 EMA 目标，新增冻结文字教师、分路防塌缩、动态模态读取、快慢液态状态、低显存增量训练和有预算的架构搜索。默认脚本只读训练及验证清单，原始 EPIC 视频须在本地。已有 Git LFS 权重仍在原路径。下面两条可在 CPU 上先检查流程，第二条需要下载无记忆权重。

```bash
bash scripts/train_hades.sh check
bash scripts/train_hades.sh probe
```

以下保留 v2 及更早版本的历史说明，当前训练以本页顶部任务书为准。

## TAV-JEPA-C · 预测时序与三模态实验版 v2

[表征塌缩诊断与 18 次合成数据结果](reports/collapse/README.md)

本版基于 GitHub 的部分源码快照 `d4f6856` 重建训练主链。先读 [中文审查、实验结果与接入指南](reports/CAUSAL_LIQUID_V2.md)。下方旧版打包说明记录原机产物，本次 GitHub 快照不含其中列出的 best.pt、原始视频、训练清单及完整历史脚本。请使用新版入口。旧权重与重建模块的对应关系尚未核实。

## 从空环境运行

Python 3.12。CPU 验证版使用 PyTorch 2.8.0+cpu。已有兼容 PyTorch 的 GPU 环境可省略安装 CPU wheel 的命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
export PYTHONPATH=src
python -m tav_jepa.evaluation.timing data/manifest
python -m tav_jepa.experiment --demo --small --steps 12 --cross 0.1 --shadow --out runs/first
bash scripts/test_core.sh
```

输出目录需为新目录。示例自动生成小型三模态数据，读取仓库已附的分词器，不需要下载 EPIC。验证结果和每窗口指标见 `runs/first/metrics.json`、`runs/first/validation.jsonl`。[可复现实验结果](reports/v2/summary.json) 与 [原清单审计](reports/causal_audit.json) 已随附。历史数据源、对话与推理系统测试依赖这次未上传的模块，核心测试命令明确列出了本次验证范围。

---

# TAV-JEPA-C 最佳模型打包（2026-12-14）

来源项目：`/home/promissory/Documents/TAV-JEPA-C`
内容：当前性能最好的 JEPA 模型代码、权重（3 个模型家族 × 3 seeds，共 9 个 JEPA `best.pt` + 1 个辅助原生 LM）+ 关键报告与评测结果。
环境：conda `tav-jepa-c`（`/home/promissory/miniconda3/envs/tav-jepa-c`），单卡 RTX 5070 Laptop 8GB。

> 指标说明：`U = predicted`（uncentered，L2 归一化后的 cosine loss + SmoothL1），`C = centered_predicted`（减去全局 target 均值）。越低越好。这不是分类正确率。

## 1. 模型家族与排名

| 排名/角色 | 权重目录 | stage26 test (372) U / C | stage32 test (382) U / C | 新参与者 audit (118) U / C | 备注 |
|---|---|---|---|---|---|
| 1. 最佳候选（action_short） | `weights/action_short_421_s42..44/` | **0.034155 / 0.049569** | **0.039567 / 0.054439** | **0.058592 / 0.066316** | 使用 context 最后 1.5s 的 verb/noun 动作条件；需 action 标签 |
| 2. 参数高效候选（loop2） | `weights/art_p1_loop2_421_s42..44/` | 0.035343 / 0.052604 | 0.040087 / 0.056956 | — | shared predictor 2 层块×2，online 参数 12.65M（-7.3%）；stage32 centered 略差 |
| 3. 正式默认（fixed baseline） | `weights/stage26_jepa26m4_expanded_s42..44/` | 0.036381 ± 0.000422 / 0.054321 ± 0.003081 | 0.041820 / 0.054890 | 0.062404 / 0.072400 | 标准 26M 三模态 JEPA；无额外条件，部署默认更安全 |
| 辅助 | `weights/aux_stage26_native_lm_9m/` | — | — | — | 原生 LM（9.16M，非 JEPA 预测头） |

> 除 fixed 行的 `stage32 test` 为报告值（0.041820 / 0.054890）外，其余指标均为 3-seed 均值；fixed 的 stage26 与 new audit 均值由 3 个 seed 结果计算得出。

相对 fixed 基线的改善（3-seed 均值）：

```text
action_short: stage26 U -6.1% / C -8.7%；stage32 U -5.4% / C -0.8%；新参与者 U -6.1% / C -8.4%
loop2:        stage26 U -2.9% / C -3.2%；stage32 U -4.1% / C +3.8%（centered 退化）
```

### 各 seed 明细

action_short（`config.json` 中 `context_action_condition=true`）：

| seed | ckpt step | stage26 U / C | stage32 U / C | new audit U / C |
|---|---|---|---|---|
| 42 | 8000 | 0.03234 / 0.04451 | 0.03648 / 0.04846 | 0.05254 / 0.06052 |
| 43 | 8800 | 0.03174 / 0.05221 | 0.03703 / 0.05667 | 0.06206 / 0.06976 |
| 44 | 5600 | 0.03839 / 0.05198 | 0.04519 / 0.05819 | 0.06118 / 0.06866 |

loop2（`shared_predictor_loops=2`）：

| seed | ckpt step | stage26 U / C | stage32 U / C |
|---|---|---|---|
| 42 | 8400 | 0.03678 / 0.04645 | 0.04189 / 0.05135 |
| 43 | 7600 | 0.03672 / 0.05698 | 0.04064 / 0.06066 |
| 44 | 7200 | 0.03253 / 0.05438 | 0.03773 / 0.05885 |

fixed baseline：

| seed | ckpt step | stage26 U / C | new audit U / C |
|---|---|---|---|
| 42 | 10400 | 0.03689 / 0.05032 | 0.06266 / 0.07651 |
| 43 | 8800 | 0.03639 / 0.05483 | 0.04929 / 0.05620 |
| 44 | 7200 | 0.03586 / 0.05782 | 0.07525 / 0.08449 |

每个权重目录下 `evaluations/` 内含对应的评测 JSON/CSV 原始结果（与上表一致）。`MANIFEST.json` 记录每个 `best.pt` 的 sha256、大小、step 与指标。

## 2. 目录结构

```text
TAV-JEPA-C_BEST_2026-12-14/
├── README.md                 # 本文件
├── MANIFEST.json             # 权重清单：sha256 / 大小 / step / 指标
├── requirements.txt
├── src/tav_jepa/             # 模型、数据、训练、评测源码
├── scripts/                  # 训练/评测/构建脚本（含 evaluate_evolution.py 等）
├── configs/                  # base.yaml、stage26_jepa_26m.yaml 等
├── tests/                    # 单元测试
├── data/
│   ├── processed/*.model     # SentencePiece tokenizer
│   └── manifest/             # 已包含评测用 test/audit 清单（小体积，见下）
├── weights/
│   ├── action_short_421_s42/{best.pt, config.json, evaluations/}
│   ├── action_short_421_s43/...
│   ├── action_short_421_s44/...
│   ├── art_p1_loop2_421_s42/{best.pt, config.json, evaluations/}
│   ├── art_p1_loop2_421_s43/...
│   ├── art_p1_loop2_421_s44/...
│   ├── stage26_jepa26m4_expanded_s42/{best.pt, config.json, evaluations/}
│   ├── stage26_jepa26m4_expanded_s43/...
│   ├── stage26_jepa26m4_expanded_s44/...
│   └── aux_stage26_native_lm_9m/{best.pt, config.json}
└── reports/                  # 关键研究报告与审计报告
    ├── TAV_JEPA_RESEARCH_REPORT_2026-12-13.md
    ├── SESSION_HANDOFF_ART.md
    ├── STAGE26_JEPA26M4_3SEED.json
    ├── art/{ART_P1_LOOP2_REPORT.md, ART_WAVE1_PLAN.md, ART_P0_PERFORMANCE_BASELINE.md}
    └── hades/{ACTION_CONDITIONING_REPORT.md, AUDIO_TEXT_TARGET_AUDIT.md, ...}
```

已包含的清单：
`data/manifest/{stage26_trimodal_test.jsonl, stage32_trimodal_test.jsonl, new_participants_audit.jsonl}`、
`data/manifest/action/{stage26_action_short_test.jsonl, stage32_action_short_test.jsonl, new_participants_action_short_audit.jsonl}`。

未包含（体积过大）：原始视频、`data/processed/cache/stage26_video_windows.pt`（5.5GB 视频缓存）以及训练全量清单。完整训练/评测需从原项目 `TAV-JEPA-C/data` 引用。

## 3. 快速加载（已验证）

```python
# 使用 conda 环境: /home/promissory/miniconda3/envs/tav-jepa-c/bin/python
import sys, torch
sys.path.insert(0, "src")
from tav_jepa.models import JepaCore
from tav_jepa.training import load_checkpoint

path = "weights/action_short_421_s42/best.pt"
ckpt = torch.load(path, map_location="cpu", weights_only=False)
model = JepaCore(ckpt["config"])          # checkpoint 内含完整 config
load_checkpoint(path, model, map_location="cpu")
model.eval()
print("step:", ckpt["step"], "seed:", ckpt.get("seed"))
```

`best.pt` 为 dict，键包括 `format_version, model, config, mode, step, seed, video_cache`。`config.json` 为同份训练配置（含 `model.context_action_condition` 等开关）。

## 4. 复现评测

本目录脚本以自身根目录为 `PROJECT_ROOT`。除已打包的 test 清单外，还需视频缓存与原始视频（默认在 `data/processed/cache/` 与 `data/raw/`）。可先建立软链：

```bash
ln -s /home/promissory/Documents/TAV-JEPA-C/data/processed/cache data/processed/cache
ln -s /home/promissory/Documents/TAV-JEPA-C/data/raw data/raw
```

评测命令（以 action_short 为例）：

```bash
/home/promissory/miniconda3/envs/tav-jepa-c/bin/python scripts/evaluate_evolution.py \
  --checkpoint weights/action_short_421_s42/best.pt \
  --manifest data/manifest/action/stage26_action_short_test.jsonl \
  --video-cache data/processed/cache/stage26_video_windows.pt \
  --split test \
  --output-dir /tmp/eval_action_short_s42_stage26
```

- fixed 基线 / loop2 评测用 `data/manifest/stage26_trimodal_test.jsonl`（stage32 用 `stage32_trimodal_test.jsonl`）。
- 新参与者 audit 用 `data/manifest/action/new_participants_action_short_audit.jsonl`（action_short）或 `data/manifest/new_participants_audit.jsonl`（fixed）。
- 评测器包含 mean / persistence / temporal / random / shuffled baseline、per-source、centered、cluster bootstrap。

## 5. 复现训练

训练脚本：`scripts/train_stage19d_video_pe.py`，配合 `configs/stage26_jepa_26m.yaml`。

- action_short：参考 `scripts/run_action_short_seeds.sh`（注意脚本内为原项目绝对路径）。关键参数：
  `--train-manifest data/manifest/action/stage26_action_short_train.jsonl --validation-manifest data/manifest/action/stage26_action_short_validation.jsonl --context-action-condition --context-action-mode token --predictor-layers 4 --unified-state --video-loss-weight 5.0 --max-steps 12000 --accum-steps 8 --seed {42,43,44}`
- loop2：在相同 COMMON 参数基础上加 `--shared-predictor-loops 2`（其余与 fixed 相同，训练清单为 `data/manifest/stage26_trimodal_{train,validation}.jsonl`）。
- fixed baseline：直接使用 `configs/stage26_jepa_26m.yaml` + 上述 COMMON 参数，不加额外条件。

## 6. 注意事项与已知局限

- `action_short` 依赖推理时的 context action 标签（verb/noun token）；无标签部署场景请使用 fixed baseline。
- 模型功能上是 video-centric：消融显示 drop video 崩（U 0.0369→0.1505），drop audio/text 几乎无变化；audio/text 尚未被有效利用。
- 单一 EPIC 子集数据、无外部预训练、cluster bootstrap 下仅 6 个来源，temporal 对比统计功效有限；不是 SOTA。
- 所有模型权重为研究原型，未 commit/push。
- 完整结论与失败实验见 `reports/TAV_JEPA_RESEARCH_REPORT_2026-12-13.md`。

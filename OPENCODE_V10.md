# 给 OpenCode 的 HADES V10 任务

请读 [实验报告](reports/HADES_V10.md)。按使用者指定的阶段执行。保留旧工作树和数据，不自动替换现有模型。默认先做第一阶段。所有命令在同一个已配置 V9 Python 环境的终端执行。目录名冲突时使用新目录。

## 第一阶段 · CPU 上复核

从现有仓库根目录开始。

```bash
set -euo pipefail
git fetch origin research/hades-v10-evolution
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-v10 origin/research/hades-v10-evolution
cd ../tav-v10
git lfs pull --include="results/hades_v9_pilot/*/model.pt"
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="runs/v10_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
sha256sum -c reports/v10/SHA256SUMS
bash scripts/test_core.sh
python scripts/v10_atg.py --out "$OUT/speed.json"
python scripts/v10_exchange.py --out "$OUT/exchange.json"
python scripts/v10_ask.py --arm A --question "What do plants use to make food?" \
  --choice sunlight --choice plastic --choice metal --choice glass
```

`v10_ask.py` 加载原 V9 权重并在内存中重排矩阵，读取旧版 MiniLM 蒸馏表和新的三份读出器。启动时会暂时使用额外内存。程序只处理 2 至 5 个英文选项。若 V9 权重只有百余字节，请先解决 LFS 下载。不要绕过摘要校验。V10 读出权重属于研究候选，B 在 ARC 子集退步。

## 第二阶段 · 真实三模态复验

复用本地已有 EPIC 路径。若旧工作树路径不同，请先定位真实目录。A 优先进行完整验证，B 仅作回归检查。先检查显卡是否空闲。这里不会启动 400 步训练。

```bash
OLD=/home/promissory/Documents/tav-hades-v8
test -d "$OLD/data/raw"
if [[ ! -e data/raw && ! -L data/raw ]]; then ln -s "$OLD/data/raw" data/raw; fi
python scripts/v10_exchange.py --media --out "$OUT/media_exchange.json"
A=results/hades_v9_pilot/A_cosine_s42/model.pt
COMMON=(--world "$A" --manifest data/real/stage26_trainval.jsonl --device cuda --budgets 2 3 4.5)
python scripts/atg_lab.py "${COMMON[@]}" --out "$OUT/serial"
python scripts/atg_lab.py "${COMMON[@]}" --compiled --out "$OUT/shared"
```

核对 80 个验证窗口及所有输出字段，特别报告音频与视频私有向量相对偏差。`media_exchange.json` 只比较与原模型的输出差异。使用两份 `metrics.json` 比较相同训练划分下选择的结构与三路固定观测目标误差。分别记录解码耗时、搜索时间与峰值显存。数值微差导致不同选型时，保留两份结果并复查阈值。没有真实媒体时跳过本阶段，不能以生成数据代替实测。

## 第三阶段 · 复现问答与进化

复用 V8 离线题库。`ROOT` 中需要 `Train.jsonl`、`Dev.jsonl`、`sci.zip`、`book.zip` 和 `Blind.jsonl`。数据准备步骤见 [V8 任务书](OPENCODE_V8.md)。训练数据、教师词表及词表来源与云端实验保持一致。

```bash
ROOT=/home/promissory/Documents/tav-hades-v8/runs/v8
for arm in A B; do
  if [[ "$arm" == A ]]; then name=A_cosine_s42; else name=B_prototype_s42; fi
  WORLD="results/hades_v9_pilot/$name/model.pt"
  REF="weights/hades_v9/$arm.pt"
  python scripts/v10_ask.py --arm "$arm" --regression "$ROOT" --out "$OUT/deploy$arm.json"
  python scripts/v10_evolve.py --root "$ROOT" --world "$WORLD" --reference "$REF" --audit --out "$OUT/$arm"
  python scripts/v10_recheck.py --root "$ROOT" --world "$WORLD" --reference "$REF" --folder "$OUT/$arm"
  python scripts/v10_evolve.py --root "$ROOT" --world "$WORLD" --reference "$REF" --reinvest --out "$OUT/${arm}plus"
  python scripts/v10_decide.py --root "$ROOT" --world "$WORLD" --baseline "$OUT/$arm" --proposal "$OUT/${arm}plus" --out "$OUT/decision$arm.json"
  python scripts/v10_release.py --folder "$OUT/${arm}plus" --out "$OUT/new$arm.pt"
done
```

`v10_decide.py` 的结论只表示是否值得做进一步媒体试验。`v10_release.py` 负责打包实验候选，不写入默认路径。请回传两套题各自的逐种子结果、分题型增退、错误替换、保留集变化和各阶段搜索时间。新一轮训练应提前保留未用于本次研究的新题及新参与者，避免把已评过的回归题变成进化奖励。

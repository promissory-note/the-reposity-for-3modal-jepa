# HADES V11 本机任务

目标是复验原生文字模型、按需查证和 HADES 搜索成本。请先读[实验结论](reports/HADES_V11.md)。在现有可用的 V9 Python 环境中执行，Python 3.12、CPU PyTorch 2.8 和单线程与本次实验最接近。复用现有模型和原始媒体，不重写其他工作树。保留所有失败日志和实际跳过的项目。

## 1. 核验并试用 A 的原生文字权重

从已有仓库的根目录开始。在同一 Bash 会话继续后面的命令。目录已存在时换一个新目录。

```bash
set -euo pipefail
git fetch origin research/hades-v11
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-v11 origin/research/hades-v11
cd ../tav-v11
git lfs pull --include="results/hades_v9_pilot/A_cosine_s42/model.pt"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT="runs/v11_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/revision.txt"
python -m pip freeze > "$OUT/packages.txt"
sha256sum -c reports/v11/SHA256SUMS
bash scripts/test_core.sh | tee "$OUT/core.log"
A=results/hades_v9_pilot/A_cosine_s42/model.pt
B=results/hades_v9_pilot/B_prototype_s42/model.pt
python scripts/v11_ask.py --mode native --question "What do plants need for photosynthesis?" \
  --choice sunlight --choice iron --choice glass --choice plastic --out "$OUT/smoke.json"
```

单题支持 2 到 5 个英文选项。原生模式只读 A、分词器和已发布的文字参数。全体同分时返回空答案。只把 LFS 指针下载到本地时，先完成 LFS 拉取。不要绕过摘要检查。

## 2. 复验冻结模型

按[旧任务书](OPENCODE_V8.md)准备原 V8 的五个离线文件。优先查找原工作树。`ROOT` 要指向实际位置，并确保 `Blind.jsonl` 是去重后的 2,239 道 ARC-Easy 训练题。数据不同会造成词典或索引摘要不符。

```bash
ROOT=/home/promissory/Documents/tav-hades-v8/runs/v8
for f in Train.jsonl Dev.jsonl sci.zip book.zip Blind.jsonl; do test -s "$ROOT/$f"; done
python scripts/v11_ask.py --root "$ROOT" --mode all --regression --out "$OUT/deploy.json"
curl -fLsS https://s3.amazonaws.com/commensenseqa/dev_rand_split.jsonl -o "$OUT/csqa-dev.jsonl"
python scripts/v11_transfer.py --root "$ROOT" --data "$OUT/csqa-dev.jsonl" \
  --world "$A" --out "$OUT/transfer.json"
```

核对 [部署结果](reports/v11/deploy.json) 和 [外部验证](reports/v11/transfer.json)。重点看总预算 13,745,643、原生 675 / 809、单证据 942 / 1,279。`--mode facts` 只跑检索打分，`hybrid` 直接融合，`protected` 仅允许改动检索分差小的题，`adaptive` 先看原生分差再按需查证，`connected` 和 `connected_native` 加入双证据。`all` 为对照会实际计算全部分支，不用它衡量节时。

## 3. 重训两套文字模型并复验自进化

在 CPU 依次执行。无需 Qwen、MiniLM 或显卡。这一步只训练文字补丁和搜索控制器，保留旧三模态权重。`--extract` 仅供内部从已核验模型提取的文字副本使用，本机用完整模型。

```bash
git lfs pull --include="results/hades_v9_pilot/B_prototype_s42/model.pt"
for arm in A B; do
  WORLD="$A"
  if [[ "$arm" == B ]]; then WORLD="$B"; fi
  python scripts/v11_fit.py --world "$WORLD" --root "$ROOT" --out "$OUT/fit$arm" | tee "$OUT/fit$arm.log"
  python scripts/v11_eval.py --world "$WORLD" --root "$ROOT" --fit "$OUT/fit$arm" \
    --out "$OUT/eval$arm" | tee "$OUT/eval$arm.log"
  mkdir "$OUT/package$arm"
  cp "$OUT/fit$arm/native.pt" "$OUT/eval$arm/readout.pt" "$OUT/package$arm/"
  python scripts/v11_ask.py --world "$WORLD" --release "$OUT/package$arm" --root "$ROOT" \
    --regression --mode all --out "$OUT/check$arm.json"
done
python scripts/v11_race.py --world "$A" --root "$ROOT" --fit "$OUT/fitA" --out "$OUT/race" | tee "$OUT/race.log"
```

单次实验的时间会波动。测速度时关闭其他重负载任务，记录 CPU 型号、线程数和 3 次独立运行结果，每次给 `--out` 指定新目录。与固定加法、早期损失、线性控制和穷举对照。保留每场选择、最后的留出成绩、控制器训练时间和总耗时。禁止把新外部题集用作搜索奖励。跨平台特征向量的符号和浮点舍入可能变化，重训时对照指标、输入和索引摘要，发布的原始文件才要求字节相同。

## 4. 在原始 EPIC 数据上验证

按 [V10 任务书第二阶段](OPENCODE_V10.md) 用 `v10_exchange.py --media` 和 `atg_lab.py` 复测两份模型，V11 复用相同的私有解码器压缩方式。那里额外注册的旧词表不参与媒体前向。不要把 QA 补丁永久装入三模态网络。对照完整权重和压缩后 80 个窗口的误差、跨模态消融、搜索耗时和峰值显存。没有真实媒体时明确记录无法复验。保留原来的训练配置，先不启动 400 步训练。

回传 `fit.json`、`report.json`、`race.json`、`check*.json`、`deploy.json`、`transfer.json`、测试摘要与真实媒体报告。不要上传原始题库、索引、训练目标、个人路径、音视频或缓存。下一轮若修改算法，应另选未参与本轮的独立题集。

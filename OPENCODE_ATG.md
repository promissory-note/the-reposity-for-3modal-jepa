# OpenCode 任务 · 检验算术张量几何能否减少 JEPA 的搜索成本

在 `research/hades-v6` 的独立工作树上执行。先读 [研究记录](reports/ATG.md)。保留训练中的旧目录、权重和数据，不自动晋升任何头。不需要重训已完成且满足下列配置的冻结主干。只用训练和验证数据。

## 1. 验证数学例子和 CPU 流程

使用原项目的 Python 与 PyTorch 环境。若尚无 V6 工作树，从原仓库运行 `git fetch origin research/hades-v6` 和 `GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-hades-v6 FETCH_HEAD` 后进入新目录。保持原始数据私有。若需 EPIC，在新工作树缺少 data/raw 时只读复用原机相应目录。

```bash
set -eo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ATG_OUT="runs/atg_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ATG_OUT"
git rev-parse HEAD | tee "$ATG_OUT/revision.txt"
bash scripts/test_core.sh | tee "$ATG_OUT/tests.log"
python scripts/atg_lab.py --controls --out "$ATG_OUT/controls"
export V5_OUT="$ATG_OUT/source"
bash scripts/train_v5.sh demo
python scripts/atg_lab.py --manifest "$V5_OUT/demo/source/inputs/demo.jsonl" \
  --world "$V5_OUT/demo/cp_42/model.pt" --compare-v5 --out "$ATG_OUT/demo"
```

`demo` 是 3 步流程检查。完整合成复现可选用下列命令，CPU 用时取决于机器。

```bash
bash scripts/train_v5.sh benchmark
python scripts/atg_benchmark.py --manifest "$V5_OUT/benchmark/source/inputs/demo.jsonl" \
  --world "$V5_OUT"/benchmark/cp_{42,43,44,45,46,47}/model.pt \
  --repeats 10 --out "$ATG_OUT/benchmark.json"
```

## 2. 使用真实三模态数据检验

重点使用 Stage26 固定采样网格、时间格中心化开启的 V5 训练导出 `model.pt`。不要用未消除摄像机相位的 V3 权重顶替。优先复用实际 V5 screen 目录，将 `V5_OUT` 设为其上一级目录。若尚未完成，按 [V5 任务](OPENCODE_V5.md) 的环境、LFS、冻结复核、pilot 和 screen 部分执行，工作树继续使用 V6。记录是否缺少任何媒体或缓存。没有原始素材时不声称完成真实三路验证。

```bash
for seed in 42 43 44; do
  python scripts/atg_lab.py --manifest data/real/stage26_trainval.jsonl \
    --world "$V5_OUT/screen/cp_$seed/model.pt" --device cuda \
    --compare-v5 --out "$ATG_OUT/real_$seed"
done
```

每份导出都在读取验证窗口前确定预测头。`heads_2.pt`、`heads_3.pt` 和 `heads_4.5.pt` 对应三个几何预算。`chosen.pt` 在预算 3 与旧 V5 之间逐模态按训练折选择。如果只需要运行 52 个候选的方案，单独给 `--budgets 3` 并移除 `--compare-v5`。完整比较会遍历 84 个候选并额外运行旧版搜索。请勿把完整比较的耗时当作受限搜索耗时。

## 3. 报告与推理

逐种子汇报 `metrics.json` 的候选数、原先验、预测误差、同视频错位误差、训练小头的参数数量与搜索用时。核心指标为每一路 `shifted.mse - selected.mse`，正数表示交换预测后误差增加。比较同一主干和同一批窗口。若数据不足或错位误差未升高，保留原模型并写明原因。不要将几何权重换算成 GPU 显存或训练秒数。

可在已有 `prepare_batch` 产生的历史输入 `context` 上测试。替换路径为同一主干与其对应的小头。

```python
from tav_jepa.forecast import forecast, load_world
from tav_jepa.training.tensor_search import load_heads

world = load_world(world_path)
heads = load_heads(heads_path)
out = forecast(world, context, tensor_heads=heads)
raw = out["observations"]
adjusted = out["tensor_observations"]
```

保留原始预测供对照。`completed` 离线头不得当作有实际反馈发布时间的在线流。`verified` 头可用 V5 的 `GuardedStream`，换结构后须使用新实例。坐标系改变会让先前的更新失去含义。

# 给 OpenCode / DeepSeek 的 JEPA 本机任务

在我发送这份任务后才执行。使用本机已配置的 DeepSeek V4.1 Flash 1214；若没有该版本先报告，不自动换供应商。无需 OpenAI API。只在我的 Linux 训练机、指定项目和本地输出目录操作。禁止写入或提交 REMOTE_RUN.json，禁止推送、重写历史、删除旧成果或更改系统配置。不下载新模型，禁止上传原始数据、密钥、字幕和权重。

## 首次任务范围

本轮执行阶段 A 和 B。只在允许范围内串行调用确定性的训练程序，不自行设计替代模型或修改评分门槛。遇到错误保留整个输出和终端报错，报告失败命令、退出码、最后成功阶段，不自动重跑。不要让大模型逐步读取训练日志。不要抢占正在运行的 GPU 任务。

在已有仓库中核对 origin 为 promissory-note/the-reposity-for-3modal-jepa，使用新工作树。不要从 main 启动。在同一 Bash 会话设置变量，必要时按实际路径覆盖 V21_PYTHON、OLD、CACHE21、ANCHOR、WORLD、V21_READONLY_ASSETS。

```bash
set -euo pipefail
git remote get-url origin
git fetch --no-tags origin refs/heads/research/hades-v22-lab
REV="$(git rev-parse FETCH_HEAD)"
git merge-base --is-ancestor 97b1513a4e9e5f1bc3ce69019233b431f1152c65 "$REV"
ROOT="$(mktemp -d "$HOME/JEPA-lab-XXXXXXXX")"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$ROOT/src" "$REV"
cd "$ROOT/src"
test ! -e REMOTE_RUN.json
printf '%s\n' "$REV" > "$ROOT/revision.txt"
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export WORLD="${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}"
export V21_READONLY_ASSETS="${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
export SEED=43
unset STEPS TRIALS
S=scripts/lab22_local.sh
printf 'ROOT=%s\n' "$ROOT"
```

若代码不可信、目录不匹配或依赖缺失，先报告。阅读 docs/LAB22.md 后执行。

## A 诊断和预检

先确认 GPU 空闲、磁盘有余量、数据缓存与历史模型可读；核对环境 PyTorch、CUDA、BF16、bitsandbytes。所有输出都保存在 ROOT 下不同目录。严禁改动基线文件。

```bash
nvidia-smi
df -h "$ROOT"
"$V21_PYTHON" -c 'import torch,bitsandbytes,transformers; print(torch.__version__,torch.version.cuda,transformers.__version__,bitsandbytes.__version__); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
test -r "$CACHE21/index.json" && test -r "$ANCHOR" && test -r "$WORLD/model.pt"
bash "$S" test
bash "$S" count | tee "$ROOT/counts.json"
OUT="$ROOT/audit" bash "$S" audit
"$V21_PYTHON" - "$ROOT/audit/summary.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))["search"]
print("baseline",r["score"],r["ranks"],r["health"])
if abs(r["historical_search_delta"])>0.001:
    raise SystemExit("核对 cap327 缓存、权重及评估精度")
PY
OUT="$ROOT/probe" bash "$S" probe --fit 512 --limit 64
OUT="$ROOT/smoke" bash "$S" smoke --arms v22.1 v22.2 v22.2-parallel v22.2-refine v22.2-liquid v22.3 v22.3-audio v22.3-text v22.3-rank v22.4 v22.4-text v22.4-half v22.5 v22.6
```

验收时核对所有臂每臂 12 步、梯度有限，冻结与 EMA 状态正确。若 OOM、系统空闲显存不足、校验错误、GPU 过热、梯度异常或缺少文件，停止并汇报，禁止暗中降参数。诊断和 12 步短测不能当作性能结论。

## B 同预算筛选

通过 A 后只跑一次 14 臂 × 800 次更新，上限 11200 次；实际耗时随显卡和评估而变。只使用 fit 和 search，不查看 guard 或 validation。输出目录必须全新。

```bash
OUT="$ROOT/screen" STEPS=800 TRIALS=14 bash "$S" screen
cat "$ROOT/screen/REPORT.md"
```

到此停止。返回 ROOT、代码提交号、各臂可训练参数、显存峰值、耗时、search 分、秩、音频 pair 对 copy_pair、文字与音频 drop、候选及被否决原因。保留所有原始目录，给出 REPORT.md、summary.json 和同级 *-metrics.zip 的路径。若 selected 为空须如实报告。不要自动扩大训练、修改门槛或部署。等待我判断是否继续。

## C 后续正式复验，仅当用户另行明确要求

恢复同一工作树、同一环境和上面 ROOT 路径，确认至少有 18 GiB 的剩余空间。必须有非空候选。命令见 docs/LAB22.md。每个种子下重新训练 v22.1 和已锁定候选各一遍 80279 步，只有两者均完成才能读取保留集。先跑种子 43。不要将保留集用于调参，不自动跑额外种子。

## D 后续 V23，仅当用户另行明确要求

先比较固定世界模型的历史和预测线性探针，再执行语言桥。冻结 JEPA 和 Qwen 主干。按 docs/LAB22.md 比较空前缀、错配历史、无未来预测、纯语言与完整前缀。检查点只保存在本地。
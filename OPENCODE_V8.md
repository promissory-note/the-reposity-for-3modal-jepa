# OpenCode 任务书 · TAV-JEPA HADES V8

在原仓库的独立工作目录复现 V8 训练与评估。先读[实验记录](reports/HADES_V8.md)。V8 只更新问答读出层、蒸馏投影、概念表和融合器。保留 V3 主干、用户上传的权重和已有实验。执行完毕交付版本号、命令、日志、各模式结果及失败原因。不要上传训练材料、原始题目、第三方模型、特征缓存或带标签的逐题预测。

## 1. 获取代码与验证环境

使用 Linux 或 WSL，已在该分支的独立目录时可跳过 worktree 步骤。只取一份 LFS 主干。所有命令从项目根目录运行。

```bash
set -euo pipefail
git fetch origin research/hades-v8
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../tav-v8 FETCH_HEAD
cd ../tav-v8
git rev-parse HEAD
export V8_WORLD=results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt
git lfs pull --include="$V8_WORLD"
echo "604278a951737edc87a97be99b28f4414ad9ca947f91f67a968503632bf491d8  $V8_WORLD" | sha256sum -c -
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export V8_OUT=runs/v8_repro
```

优先复用环境。云端采用 Python 3.12、PyTorch 2.8.0 CPU、SciPy 1.17.0、NumPy 2.5.5、SentencePiece 0.2.3。新环境安装 `requirements-cpu.txt`，训练和外部模型对照还需 `python -m pip install "transformers==4.57.6" safetensors`。已有 CUDA 环境保留相容的 PyTorch。此处优先用 CPU 复核。先验证已发布参数。

```bash
bash scripts/train_v8.sh check
for mode in concept lex portable; do
  bash scripts/train_v8.sh ask --mode "$mode" --question "What do plants use to make food?" \
    --choice sunlight --choice plastic --choice metal --choice glass
done
```

`concept` 仅加载 4.84 MB 概念表，`lex` 用词汇表和读出权重，`portable` 还要 V3 主干。输入英文题干与 2 至 5 个非空选项。完全同分时命令行拒猜，基准为兼容旧协议使用首个最大值。数值为相对分数。所有推理命令离线执行。

## 2. 准备公开数据

确认可使用下文链接的研究材料。建议为依赖之外的输入和缓存预留至少 3 GiB。只需运行一次下载。若所有文件已经准备好，可直接运行 verify。下载器优先复用 runs/v7/ 中校验通过的同名文件，使用硬链接，同一文件系统内不要原地修改共享文件。模型文件和官方原始压缩包均验证 SHA-256，部分上游链接指向 main，内容变化时须核对版本。压缩包中只读所需条目。仅部署 `strict_lex_fact` 或 `uniform` 时运行 `python scripts/prepare_v8.py --root "$V8_OUT" --download --data-only` 即可准备知识库。

```bash
bash scripts/train_v8.sh download
bash scripts/train_v8.sh verify
bash scripts/train_v8.sh ask --mode uniform --question "What do plants use to make food?" \
  --choice sunlight --choice plastic --choice metal --choice glass
```

如需 Qwen 对照，以上 download 和 verify 两行均加 `--qwen`，会额外准备 Qwen2.5-0.5B-Instruct。本次数据来源包括 [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc)、[OpenBookQA](https://allenai.org/data/open-book-qa)、[SciQ](https://allenai.org/data/sciq)、[MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 和 [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。原始输入的摘要见 [BASE](reports/HADES_V8_BASE.json)、[HELD](reports/HADES_V8_HELD.json) 和 [REPLICATION](reports/HADES_V8_REPLICATION.json)。公开验证集和整个 ARC-Easy 流程没有使用官方 test 分区。

## 3. 训练并切换到新权重

```bash
bash scripts/train_v8.sh cache
bash scripts/train_v8.sh train
export V8_WEIGHTS="$V8_OUT/export"
bash scripts/train_v8.sh v7
bash scripts/train_v8.sh replicate
bash scripts/train_v8.sh support
bash scripts/train_v8.sh release
```

cache 独立编码新旧 JEPA 和 MiniLM，再建检索缓存。train 运行种子 42、43、44，生成 fit、router、export 和 concepts。训练和评估禁止覆盖既有结果，重做请另选 V8_OUT。复用缓存时保证来自完全一致的语料、代码和编码器，尤其不可混用不同 tokenizer。新一轮结果在 `$V8_OUT/export`，保留原分支权重。省略 V8_WEIGHTS 时推理和验证默认读取打包权重。v7 重新拟合旧 ARC 头，只作对照。replicate 会先固定预测，再单独回放 1、16、64 题延迟的反馈。support 在校准时去除相关说明句，比较受影响的检索权重。release 从原始文本重新执行三个严格校准模式，核对 [打包复核](reports/HADES_V8_RELEASE.json)。

在低算力环境，可用 `--mode strict_lex_fact` 加载词汇头、检索器与严格校准参数。只需数据文件和分支内的权重，不读取三模态主干、MiniLM 或 Qwen。`--mode strict_all` 加入 JEPA 读出。`--mode uniform` 使用五路等权融合。

无 Qwen 时执行以下两行。有 Qwen 时改用下一组，避免重复写文件。

```bash
bash scripts/train_v8.sh evaluate --v7 "$V8_OUT/v7/arc.pt"
bash scripts/train_v8.sh mix
```

```bash
bash scripts/train_v8.sh qwen
bash scripts/train_v8.sh evaluate --v7 "$V8_OUT/v7/arc.pt" --lm "$V8_OUT/lm_Easy.json"
bash scripts/train_v8.sh mix --lm-arc "$V8_OUT/lm_Dev.json" --lm-easy "$V8_OUT/lm_Easy.json"
```

qwen 是可选的本地 CPU 对照，逐批原子写入分数，可中断后用同一命令继续。不要在训练中读取验证或复测答案。不要将 2,239 题当成新的可反复调参的验证集。已公开结果的集合以后只用于回归，新增候选需另留干净样本。

## 4. 验收

- 确认基础训练 13,995 题，校准 3,532 题，开发集 1,799 题，ARC-Easy 两次评估分别 569 和 2,239 题。如果数量、摘要或标签映射改变，先排查输入。
- 对比 [复测结果](reports/HADES_V8_REPLICATION.json) 的 frozen、paired、replay 和 posthoc_guard。等权融合 1,267 题正确，概念预测 956 题正确。核对 held.json 中逆转选项后分数是否等价。对小数差异核对精度、BLAS 和线程数，记录实际结果。不得按参考数调参凑分。
- 逐项报告检索、MiniLM、JEPA 的作用和成本。下一轮先冻结候选与推理预算，再用新采集的同协议题目、半开放回答和真实缺模态视频检查迁移。旧开发集上的最高分不足以批准主干替换或开启在线调权。线上没有可信反馈时使用静态模型。

## 5. 独立复现 V8.1 关系识别与增量训练

先读[关系实验说明](reports/HADES_ORDER.md)。此组任务与科学问答的数据下载、MiniLM、Qwen 无关。只复现此组时执行第 1 节的环境和 LFS 步骤即可。分支内的轻量英文句对推理不需要 DuckDB 或 JEPA 权重。调用带主干的模式时沿用 V8_WORLD。

```bash
bash scripts/train_order.sh compare --mode protected "Mira arrived before Leo." "Leo arrived after Mira."
bash scripts/train_order.sh compare --mode protected_native "Mira arrived before Leo." "Mira arrived after Leo."
bash scripts/train_order.sh check
```

使用新的输出目录，安装额外的 Parquet 读取依赖。确认有权在研究中使用 [PAWS-Wiki](https://huggingface.co/datasets/google-research-datasets/paws) 和 [GLUE MRPC](https://huggingface.co/datasets/nyu-mll/glue)。download-train 下载固定版本的四个文件，按 SHA-256 校验。已有本地 train.parquet、validation.parquet、mrpc.parquet、mrpc_train.parquet 时可改用 train。任何模式均不访问官方 test 分区。训练与复核使用单线程 CPU，建议预留 4 GiB 可用内存与 500 MiB 磁盘。

```bash
python -m pip install "duckdb==1.4.4"
export ORDER_OUT=runs/order_repro
bash scripts/train_order.sh download-train
bash scripts/train_order.sh release
```

训练脚本分阶段执行整句和位置特征、直接对齐、随机初始化对照、反事实样本、JEPA 读出和跨域增量训练。最后依次核对 `$ORDER_OUT/release.json` 与 `$ORDER_OUT/packaged.json`。前者使用重训的五份权重，后者使用分支内权重。独立调试时可在 `scripts/train_order.sh` 中找到各步命令，已完成的目录切勿覆盖。默认使用分支权重做单句对推理，重训结果可通过 `ORDER_WEIGHTS="$ORDER_OUT/export"` 切换。

以 [原始验证记录](reports/HADES_ORDER_RELEASE.json) 复核 15 种模式。汇报每个数据集的正确数、平衡准确率、负对数似然、错分样本类型和耗时。对比 protected_native 与 hybrid，同时比较 protected 与 curriculum。检查路由门槛只用保留的旧域训练样本确定，MRPC 训练应剩 3,615 对，旧域门槛参考应为 11,164 对。下一轮用新的未见来源验证跨域稳定性，再决定是否集成到上层训练流程。不要把句对匹配得分作为通用智能或三模态能力达标证据。

> 本文件只适用于 research/hades-v3。当前分支请执行 [OpenCode V4 任务](OPENCODE_V4.md)。

# OpenCode 执行任务 · TAV-JEPA HADES v3

请在用户现有 Linux 训练机上执行本文件。仓库为 https://github.com/promissory-note/the-reposity-for-3modal-jepa ，分支为 `research/hades-v3`。先做环境检查和试跑，通过后按下列顺序串行完成筛选、复验和结果报告。使用 Python 和 PyTorch。

## 1. 保护已有数据和实验

优先在原项目根目录运行。先看 `git status -sb`、`git remote -v` 和 `df -h .`，核对 origin。已有工作目录有未提交修改时保留它，使用单独 worktree，按原项目的实际位置只读复用 data/raw。保留旧 runs、权重、视频缓存及 Conda 环境。不要 reset、清理未跟踪文件、覆盖旧模型或自动推送结果。没有本地仓库才克隆。

```bash
git fetch origin research/hades-v3
git switch research/hades-v3
git merge --ff-only origin/research/hades-v3
git log -1 --oneline
git lfs install --local
git lfs pull --include="results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt"
```

如果原项目有未提交修改，改用 `git worktree add --detach ../tav-hades-v3 origin/research/hades-v3`，进入新目录再执行 LFS 两条命令。只在新目录缺少 data/raw 且已找到有使用权的原始数据时，为它建立指向原目录的符号链接。使用既有合法 EPIC 媒体，不上传数据、标注、缓存或模型。

## 2. 预检

目标环境为 RTX 5070 Laptop 8 GiB，单进程，建议至少 18 GiB 可用磁盘。既有环境曾位于 `/home/promissory/miniconda3/envs/tav-jepa-c`，按本机实际位置激活。优先保留已能运行 stage26 的 CUDA、PyTorch、解码库。不要直接重装仓库旧版 requirements.txt 中的 CUDA 包。新代码默认无需 transformers 或 bitsandbytes。

```bash
export PYTHONPATH=src
export HADES_OUT=runs/hades_v3
nvidia-smi
python -c 'import torch,av,cv2,numpy,scipy,yaml,pytest,sentencepiece; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),torch.cuda.is_bf16_supported())'
python - <<'PY'
from tav_jepa.config import resolve_path
from tav_jepa.data.manifest import load_manifest
from collections import Counter
rows=load_manifest("data/real/stage26_trainval.jsonl")
counts=Counter(r.split for r in rows)
print(counts)
assert counts=={"train":421,"validation":80}
missing={p for r in rows for p in (r.video_path,r.original_audio_path) if not p or not resolve_path(p).is_file()}
assert not missing, f"{len(missing)} missing paths, including {next(iter(missing))}"
PY
```

清单给出的相对路径以项目根目录为准。如果缺失，先查本机旧项目的对应数据。不要用合成素材代替真实训练，也不要改清单去混入测试集。缺原视频时仍可运行 check 和 probe。默认用 completed 离线标注，结论只能解释为历史标注完整可用时的离线预测。不要将其标成实时在线实验。

## 3. 串行运行

每一步执行成功且达到下述条件后自动继续。只使用一张卡和一个训练进程。每次调用都有独立的时间上限，禁止并发执行旧版多通道脚本。记录命令、耗时和退出码。

```bash
bash scripts/train_hades.sh check
bash scripts/train_hades.sh probe
bash scripts/train_hades.sh pilot
bash scripts/train_hades.sh screen
bash scripts/train_hades.sh confirm
```

- check 运行新旧关键测试和两次合成烟测。probe 用原仓库无记忆权重做四组冻结文字实验。两项都不需要真实音视频解码。
- pilot 做两组各 20 步，上限 45 分钟。检查 `pilot/trial_01/metrics.json`，确认真实三模态出现次数大于零、无非有限损失、无跳步、reserved 不超过 7.2 GiB。检查训练日志存在 semantic_past 和 semantic_future，稀疏未来事件可使部分批次为零。若报错，保留日志并定位首个错误。不要自动扩大显存上限。
- screen 做 16 个各 400 步的独立试验，上限 6 小时。前 13 项为预定对照，后 3 项由搜索器选出。每次只保留一个训练进程。默认微批 1，累积 16，启用梯度检查点和设备支持的混合精度。分配器上限不含其他进程和驱动开销。
- confirm 对同一候选和无记忆基线使用 42、43、44 三个配对种子，每次从头训练 1000 步，共六次，上限 8 小时。只使用与筛选一致的数据及源码。没有符合条件的候选就记录原因并停止。400 步筛选可能低估收敛慢的结构。
- 如果时间用尽或中断，保留已完成结果并报告剩余任务。下一次继续时在相同目录重跑同一阶段即可。中途中断的任务有 last.pt 时自动恢复，没有时原目录改名保留。恢复会重新进入数据迭代，不能保证逐样本复现。正式对比注明中断，必要时用新 HADES_OUT 从头重跑。代码、配置、权重、清单或步数有变化时使用新输出目录。
- CUDA OOM 时先查看 nvidia-smi 和显存日志，停止本次队列，不终止其他进程。调小图像、模型或更换优化器属于新协议，另建输出目录并记录变化。不要无限重试。

## 4. 交付结果

结果在 `$HADES_OUT/{pilot,screen,confirm}/`。每个阶段有 history.json 和 REPORT.md，单次有 trial_NN.log、trial_NN.yaml 和 trial_NN/ 下的 metrics.json、validation.jsonl、diagnostics、model.pt、checkpoints。可运行 `python scripts/hades_report.py "$HADES_OUT/screen"` 重建报告。训练脚本比较最后一步的同预算预测，best.pt 按内部验证损失保存，二者需分开解释。

请写 `$HADES_OUT/OPENCODE_RESULTS.md`，列出提交 SHA、环境、清单哈希、三种子逐项差值、各参与者差值、时间错位、训练常量、逐路移除影响、文字有效秩、语义覆盖率及宏召回、记忆置零和倒序影响、峰值显存及总时间。比较时优先看相同固定描述量。移除输入或关闭记忆后误差增大才是该支路有帮助的信号。给出负结果、异常和下一步建议。对照条件见 [算法与云端验证](reports/HADES_V3.md)。

只返回总结和本地路径。不要用已看过的测试集调参，不要自动替换主模型。三名验证参与者上的结果属于探索性证据，正式结论要留出新参与者。

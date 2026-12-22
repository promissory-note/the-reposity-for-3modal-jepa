# 给 OpenCode 的任务 · V20.1 至 V20.5

在原 Linux 或 WSL 电脑使用 NVIDIA GPU。只在新的工作树运行，不清理已有仓库、下载、媒体、模型或 V20.0 审计。严禁把媒体、标注、权重、个人路径、缓存提交进仓库。首次硬件测试建议按下列顺序执行。不要自动发布候选。

## 下载期间即可完成

原项目 origin 应指向 promissory-note/the-reposity-for-3modal-jepa。使用 Python 3.10～3.12，需 ffmpeg、ffprobe、NVIDIA 驱动和可用的 CUDA 12.8 PyTorch 环境。安装脚本在独立虚拟环境里安装对应轮子。下载前检查流量、授权和可用磁盘。所有环境变量可用绝对路径覆盖。

```bash
set -euo pipefail
cd "${OLD:-$HOME/Documents/tav-hades-v16}"
git fetch origin research/hades-v20.5
TREE="$(dirname "$PWD")/tav-v205-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$TREE" FETCH_HEAD
cd "$TREE"
git rev-parse HEAD
nvidia-smi
df -h "$HOME"
export V20_HOME="${V20_HOME:-$HOME/JEPA_Assets/V205}"
bash scripts/v205_install.sh
bash scripts/v205_local.sh demo
bash scripts/v205_local.sh assets
```

已安装并测试过相符环境的机器可设 V20_PYTHON 为该解释器的绝对路径，跳过安装脚本。demo 用 CPU 和合成特征检查出错回退，不下载任何数据。assets 获取 torchvision ConvNeXt-Tiny、微软 BEATs Iter3 **预训练版** 及 Qwen3-Embedding-0.6B。下载后会依次离线加载三个真实权重，用两帧合成图像、两段正弦波和两条示例文本做前向检查，检查输出维数、转成 FP16 后的有限性和输入改变后输出是否改变。通过后将探测值与分配器峰值写入运行根目录的 encoders.json。探测值不能作为精度指标。失败时先查看 assets.log，保留现场，修复后重新跑 assets，不能用旧的 encoders.json 判定本次成功。模型各自的使用条款以发布页为准。若 OneDrive 直链失效，使用 [微软官方表格](https://github.com/microsoft/unilm/tree/51efcc539594757abf9801102c834a63406b5084/beats) 的 Iter3 行 Pre-Trained Model 列，设置 BEATS_PT 指向下载的 .pt，再执行 assets。请勿使用 Tokenizer 或分类微调文件，不关闭安全加载。不要自行切换模型。

## 新媒体下载完成后

先按 [V20.0 审计说明](OPENCODE_V20.md) 对已完成下载执行全片检查。已有同版本的 full_check 可复用。核实这是允许用于训练的 EPIC 子集。V20.0 按参与者自建分组，不会自动落实其他官方竞赛的保留规则。不要将官方不可训练的资源混入。确认审计没有空组，三路标注充分，class_id 已按官方表映射成 class 名称。匿名数字不能当作语义描述。

在新工作树设置 AUDIT 为含 V20_DATA_INVENTORY.json 和 windows.jsonl 的 **完整解码审核目录**，不能使用 download_snapshot。若未做过全片审核，可在本工作树执行下方命令，EPIC_ROOT 和 EPIC_ANN 由本机发现的实际路径提供。

```bash
export AUDIT="$V20_HOME/full_check"
python3 scripts/v20_audit.py --verify --root "$EPIC_ROOT" "$EPIC_ANN" --stride 2 --out "$AUDIT"
```

该审计命令仅在目录不存在时运行。已有审核目录直接设置 AUDIT 即可。不要迁移或覆盖已被审核的原视频。

```bash
bash scripts/v205_local.sh cache
bash scripts/v205_local.sh pilot
bash scripts/v205_local.sh check
```

- cache 按视频顺序分片，依次只加载一个冻结模型。默认 FEATURE_BATCH=8，可单独减小以降低提取峰值。缓存 FP16，音视频约 106 MiB/小时，另计文字、索引、元数据和文件系统开销。输入快照变更后设置新的 CACHE 和 RUN_ROOT，原缓存不覆盖。
- pilot 默认 100 步，使用 19.58M 小主干验证真实训练、评估和重载。check 用默认 560.34M 模型在拟合集运行 12 步，记录实际显存，未读取复核和验证特征。遇到显存不足、文件校验异常、缺标注、损失异常时停止，保留完整日志和目录，禁止绕过检查。显存检查不保证后续所有架构都能适配。
- CAP 默认 512，每个评估分组按视频等间距取样。若无法凑足同视频相隔五秒的文字目标，先检查原始标注和时间对齐，必要时在新 RUN_ROOT 增大 CAP。CAP=0 使用全部评估窗口，长视频的成对比较会消耗较多内存。
- 只进行工程检查时在此停止。具备真实训练数据和足够资源且要跑完整实验时再运行下一节。

## 正式对照及 HADES

```bash
bash scripts/v205_local.sh race
```

race 使用默认 8 个短程试验，各 25 步，再以相同的样本顺序从头训练固定对照和一个挑战者，各 800 步。默认训练更新数共 1800，预检另计。支持环境变量 SEED、STEPS、PROBE_STEPS、TRIALS。至少 7 次短训才会触发小网络提议。只要固定对照时运行 full。无需在 race 之前单独跑 full。已有 AUDIT 且从零开始时也可一次执行 `bash scripts/v205_local.sh all`，自动串联 assets、cache、pilot、check 和正式搜索。请勿重复开多个进程写同一个目录。

默认目录为 `$V20_HOME/runs/s42`。中断后在同一工作树使用相同路径、版本和参数重复原命令。完整模型跑前需至少 14 GiB 输出空间，该值不含安装、缓存和资产。建议把 RUN_ROOT 放到容量充足的本地 SSD。任务会写 trial、anchor 和 candidate 的 steps.jsonl、显存、锁定记录、模型及 active.pt。保留全部文件。只回传对应运行目录里的 metrics.zip、GPU 型号和 git 提交号。压缩包只含指标、报告和日志的结构化部分。

重点报告同视频变化配对、三路移除贡献、ATG 三项消融、各路有效秩、文字目标覆盖量和拒绝原因。即使 worth_repeating=true 也只建议换 SEED 复验。不要因为评分低而降低门槛。此版本从新的投影和预测器随机初始化，不会读取 V19 权重。详见 [技术报告](reports/HADES_V205.md)。

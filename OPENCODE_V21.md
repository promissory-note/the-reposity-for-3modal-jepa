# 给 OpenCode 的任务 · HADES V21.1-A

使用配置 A，冻结 torchvision ConvNeXt-Tiny ImageNet-1K V1，同时取中层和深层特征。无需申请 Meta 访问权限，不需要 Hugging Face Token。禁止自动切换骨干或让 HADES 搜索视觉配置。保留已有实验、模型和数据。先读 [配置 A 的设计与验证](reports/V211_VISION.md)。

## 视频下载期间

需要 Python 3.10～3.12、ffmpeg、ffprobe、支持 BF16 的 NVIDIA GPU 及兼容 CUDA 12.8 的驱动。先检查磁盘、网络和模型许可。若原项目目录不同，设置 OLD。使用新工作树、新环境及 V21 专用资产目录。

```bash
set -euo pipefail
cd "${OLD:-$HOME/Documents/tav-hades-v16}"
git remote get-url origin
git fetch origin research/hades-v21.1-a
TREE="$(dirname "$PWD")/tav-v211-a-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$TREE" FETCH_HEAD
cd "$TREE"
git rev-parse HEAD
nvidia-smi
df -h "$HOME"
export V21_HOME="$HOME/JEPA_Assets/V21.1-A"
export CACHE21="$V21_HOME/cache"
unset RUN21 V21_READONLY_ASSETS
bash scripts/v21_install.sh
# 可选。仅在 V21.0 权重齐全且哈希匹配时取消下一行注释
# export V21_READONLY_ASSETS="$HOME/JEPA_Assets/V21/assets"
bash scripts/v21_local.sh assets
```

assets 下载约 2 GB，逐个核对[权重清单](v21/assets.py)，离线调用三个模型做前向检查，生成 assets/probe21.json。视觉探测字段 global_deep_local 应为三个正数。使用 [生成式 Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)、[torchvision ConvNeXt-Tiny](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html) 和 [微软 BEATs Iter3 预训练版](https://github.com/microsoft/unilm/tree/51efcc539594757abf9801102c834a63406b5084/beats)。微软 OneDrive 链接在云端返回 401，默认使用 [lpepino 镜像](https://huggingface.co/lpepino/beats_ckpts) 的固定版本。若已从官方取得同一份权重，可在 assets 前设 BEATS_PT 为其绝对路径。校验不同应暂停核对来源。禁用远程自定义代码，保留受限加载。不要混用 V20 的 Embedding 权重与缓存。

设置 V21_READONLY_ASSETS 后，整个流程只读该目录，探测报告写在 $V21_HOME/probe21.json。后续命令保持同一环境变量。目录缺文件或版本不匹配时停止，取消该变量后可在新目录重新执行 assets。不能用配置 B 目录。两种方式都必须重建 A 的特征缓存，旧 V21.0 仅有 2×2 特征，输出维数相同也不兼容。

## 媒体下载完成后

读取 [V20 审计说明](OPENCODE_V20.md) 确定实际 EPIC_ROOT 和 EPIC_ANN。核实所选来源和标注允许训练，排除不可用于训练的保留集。需要英文短语或已映射的类别名。若能复用相同数据的完整审核，直接设置 AUDIT。新审核仅在新目录执行。

```bash
export AUDIT="$V21_HOME/full_check"
python3 scripts/v20_audit.py --verify --root "$EPIC_ROOT" "$EPIC_ANN" --stride 2 --out "$AUDIT"
```

确认 fit、search、guard、validation 均有数据。正式复核需要 guard 和 validation 各至少两名参与者。检查标注覆盖量，缺失标注不能编造。下载快照不能用于训练。

```bash
bash scripts/v21_local.sh cache
bash scripts/v21_local.sh pilot
bash scripts/v21_local.sh check
```

- cache 使用新的 FP16 分片，约 106 MiB/小时音画裸特征，未计文字和元数据。FEATURE_BATCH 默认 8，可设 2 降低提取峰值。更换输入后改用新的 CACHE21 和 RUN21。缓存含私有文字，留在本机。
- pilot 使用 19.92M 模型，预热 25 步、输入校准 10 步、主体 50 步，再用 12+6 步测试语言链路。仅作联调，分数低不代表整个设计失败。
- check 只在 fit 跑 12 步全尺寸训练，检查可训练参数预算、梯度、峰值显存和剩余显存。它不保证长程或语言训练能装进 8 GiB。出现 OOM、数据分组冲突、非有限值或完整性错误则立即停止并保留日志。禁止暗中缩减参数量或绕过验证。

## 正式实验

有完整授权数据且上述工程检查通过后执行。仅做准备时停在上节。全尺寸输出盘额外留至少 18 GiB 空间。

```bash
bash scripts/v21_local.sh race
bash scripts/v21_local.sh speak
```

race 做 200 步预热、60 步校准、8 个各 25 步的短训和两个各 800 步的独立对照。speak 为两个模型分别训练自己的输出头，100 步真实前缀和 40 步混合前缀。已有完整审核、确认允许完整运行时，也可以直接执行 `bash scripts/v21_local.sh all`。不要同时运行两个写入同一目录的任务。

默认运行根目录为 `$V21_HOME/runs/s42`。SEED、CAP、WARM、CALIBRATE、TRIALS、PROBE、STEPS、TEACHER、MIXED 和 LIMIT 均可在启动前设置。至少 7 次短训才能触发小网络提议。CAP 默认每组 512 个窗口，需要覆盖每个有效视频的至少两个分离窗口。容量不够需在新运行目录提高 CAP。LIMIT 默认对每组抽取 16 个有文字的样本做生成复核，正式复验应扩大。相同配置、代码和路径重跑原命令可续训。新的预算和种子使用新的目录。

保留整个运行目录，尤其是 warm、input、anchor、candidate、language、world.json 与 lock.json。工程预检汇报 GPU 型号、提交号、实际显存、报错步骤。正式实验只回传 race/metrics.zip（含 REPORT.md 和 metrics.json）。复验前不得自动部署。若前缀检查或主体检查失败，报告具体原因，不改门槛。

## 独立推理

从 cache/index.json 的 rows 中取一个真实窗口 id 赋给 WINDOW_ID。默认只输出隐状态，添加 `--assets "${V21_READONLY_ASSETS:-$V21_HOME/assets}"` 后使用已完成的对应语言头生成英文短语。OUT 必须是新文件。

```bash
"$HOME/.venvs/tav-v21/bin/python" -m v21.predict \
  --cache "$V21_HOME/cache" --run "$V21_HOME/runs/s42/race" \
  --arm anchor --device cuda --id "$WINDOW_ID" --out "$V21_HOME/forecast.pt"
```

原始输出含 world_state、latent、change、first、context、private、pred、present。它们是当前融合历史、未来共享状态、相对末格变化、首轮预测、分路摘要、分路未来状态、未来特征、模态可见性。未来尚未实际到达时无真实残差。

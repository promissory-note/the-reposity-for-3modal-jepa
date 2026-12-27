# OpenCode 本机任务 · 三模态 JEPA V22.8

用户交付本指令后，使用现有 DeepSeek V4.1 Flash 1214 会话和 Linux 训练环境，按用户指定模式执行一次。默认选择 `study`。先检查 V22.7 或其他 GPU 任务是否仍在运行。已经在运行时保留现场，不要并行、终止或替换已有进程。可继续进行只读核对。仅使用本机已有权重和数据，不调用新的付费服务。

## 取代码

在原仓库中确认 origin 指向 `promissory-note/the-reposity-for-3modal-jepa`。所有命令在同一 Bash 会话执行。若用户提供 SHA，将 EXPECTED_REV 设置为指定值，核对通过再启动。保留主工作区和未提交修改。禁止写入 REMOTE_RUN.json、操作 runner 或推送 Git。

```bash
set -euo pipefail
umask 077
case "$(git remote get-url origin)" in
  https://github.com/promissory-note/the-reposity-for-3modal-jepa|https://github.com/promissory-note/the-reposity-for-3modal-jepa.git|git@github.com:promissory-note/the-reposity-for-3modal-jepa.git) ;;
  *) echo 'origin 不匹配，先检查，不打印凭证'; exit 2 ;;
esac
git fetch --no-tags origin refs/heads/research/hades-v22.8
REV="$(git rev-parse FETCH_HEAD)"
test -z "${EXPECTED_REV:-}" || test "$REV" = "$EXPECTED_REV"
git merge-base --is-ancestor beb3a722252795021e4fb09f559bbc82e4810497 "$REV"
JOB="$(mktemp -d "$HOME/JEPA-v228-XXXXXXXX")"
printf 'REV=%s JOB=%s\n' "$REV" "$JOB"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$JOB/src" "$REV"
cd "$JOB/src"
test ! -e REMOTE_RUN.json
export V21_PYTHON="${V21_PYTHON:-$HOME/.venvs/tav-v21/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export CACHE21="${CACHE21:-$OLD/cache}"
export ANCHOR="${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
export WORLD="${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}"
export AUDIT="${AUDIT:-$OLD/full_check}"
export V21_READONLY_ASSETS="${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
export V228_STEPS=2000 V228_FIT=1024 FEATURE_BATCH=8
export ROOT="$JOB/results"
nvidia-smi
df -h "$JOB"
"$V21_PYTHON" -c 'import torch, torchvision, transformers, bitsandbytes, av, scipy; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
bash scripts/v228_local.sh plan
```

## 选择并执行一个模式

阅读 `docs/V228.md`。核对路径是否对应本机历史资产，允许按实际位置修正。WORLD 默认为旧 cap327 权重目录，含 model.pt 及 result.json。缓存含 index.json、identity.json 和 captions.json。训练还需要原 H4 锚点及同目录 result.json。请核对原标注许可和路径，已有对应 EPIC 动作或声音类别 CSV 时，可将 EPIC_ACTIONS、EPIC_SOUNDS 设置为本地绝对文件路径，只有一类时只设置该类。也可单独提供 PROBE_LABELS 窗口表，与事件文件二选一。没有相应标注时不设置这些变量，不编造标签。

- `study` 为正式首轮。要求原 H4 深度审核目录含 V20_DATA_INVENTORY.json 和 windows.jsonl，原视频仍在清单位置，冻结模型资产可读。运行前确认空闲空间超过 plan 中 side_gib 至少 3 GiB。完成测试、旧模型复核、逐层探针、独立缓存提取、六组各 24 步预检、六组各 2,000 步筛选。正式更新共 12,000 步。缓存额外耗时可能明显超过训练本身。
- `cached` 只在用户指定，或训练缺少原视频、完整审核清单或冻结前端资产且旧缓存和锚点可用时选择。先报告降级原因，随后完成复核、探针、原模型与残差旁路各 2,000 步。不列为六组完整结果。若无法确认旧缓存匹配则停止。
- `probe` 只做复核和逐层诊断，不更新 JEPA。用户只要求检查旧权重时选用。也可将 WORLD 指向 V22.7 某个已保存的 control 目录，代码会校验来源、缓存及哈希。

选定后仅执行下面一次。其他模式只替换最后一个词。后台运行时保留持久终端和进程号，持续跟踪直到完成。禁止重复启动。

```bash
bash scripts/v228_study.sh study
```

默认不保存筛选模型，仅保存诊断、曲线和指标。若用户事先明确要求保留全部权重，训练阶段需另用单独入口并加 `--keep`，为六组额外预留 18 GiB。严禁擅自转入全量训练、开启 guard 或 validation、修改评分、下载新模型、删除旧数据、创建远程训练请求或上传任何文件。

## 异常和复核

- 旧 cap327 的 search 分数参考 0.54747868，绝对偏差超过 0.001 会停止。出现哈希不符、数据缺失、OOM、非有限值、无梯度或磁盘不足时保留首个失败命令、退出码、日志尾部和环境。不要更改参数自动重跑。
- 同一 JOB 下的缓存构建支持按校验成功的分片恢复。仅在明确要求恢复时，在相同提交和原环境中设置 `SIDE="$ROOT/features"` 并用 `bash scripts/v228_local.sh build` 继续。已完成的输出目录不可覆盖。训练无自动断点恢复。
- 如需自定义窗口标注，UTF-8 CSV 的 `id` 必须与缓存中的窗口 ID 完全一致。可选列为 `object,location,action,verb,noun,relation,sound,future_action,future_object,future_relation`。位置需为离散区域标签。空值跳过，标签仅参与探针。
- 保留整个 JOB。中文汇报实际模式、提交、耗时、峰值显存、各臂分差、视听相对复制的增益、文字 drop、三次错配差值、探针有效样本量和多数类基线。特别说明音频、文字在哪一层出现下降，旁路是否在提升探针的同时提高未来预测。没有真实标签时明确写出代理指标的限制。
- 输出每阶段的 REPORT.md、summary.json 和同级 *-metrics.zip 路径。所有缓存、媒体、字幕、凭证和权重留在本机。等待用户决定下一步。

# HADES V20.0 · EPIC 数据准备

在原训练电脑的 Linux / WSL 运行。保留全部下载、旧实验、模型与数据。只读扫描源目录，不启动训练，不更新编码器。需要 Python 3.10+、pytest、FFmpeg 和 ffprobe。先定位用户实际下载目录和标注目录，设置 EPIC_ROOT 和 EPIC_ANN。下面默认沿用旧项目路径，若新视频在其他盘请覆盖 EPIC_ROOT。无须在下载目录中检出代码。

```bash
set -euo pipefail
export PATH="$HOME/miniconda3/envs/tav-jepa-c/bin:$PATH"
cd "${OLD:-$HOME/Documents/tav-hades-v16}"
git fetch origin research/hades-v20
TREE="$(dirname "$PWD")/tav-v20-$(date +%Y%m%d_%H%M%S)"
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$TREE" FETCH_HEAD
cd "$TREE"
python -m pytest -q tests/test_v20_audit.py
export EPIC_ROOT="${EPIC_ROOT:-$HOME/Documents/TAV-JEPA-C/data/raw}"
export EPIC_ANN="${EPIC_ANN:-$EPIC_ROOT}"
python scripts/v20_audit.py --root "$EPIC_ROOT" "$EPIC_ANN" --models "$HOME/JEPA_Assets" --out runs/download_snapshot
```

下载完成，确认下载器已完成且最后一个文件稳定至少 5 分钟，再在同一目录运行全片检查。每次使用全新输出目录，失败时保留原结果。检查会顺序读取所有候选视频并计算 SHA-256，完整解码用时可能较长。

```bash
python scripts/v20_audit.py --verify --root "$EPIC_ROOT" "$EPIC_ANN" --models "$HOME/JEPA_Assets" --stride 2 --out runs/full_check
python -m zipfile -t runs/full_check/metrics.zip
```

## 输入和处理规则

- 自动扫描完整 EPIC ID 文件，例如 P01_107.MP4。未识别命名标记 unknown_id。默认排除近 300 秒写入或有下载侧文件的媒体。快照 provisional 仅作估算，下载器暂停、预分配等不能仅凭文件时间识别。下载完成后必须重跑。仅扫描内嵌原声，没有音轨、起点时间不明、起点差超过 100 毫秒、尾部差超过 250 毫秒等分别隔离。时间戳检查不能确认语义同步。
- 同 ID 同 SHA 只留一条，同 ID 不同版本或不同 ID 内容完全相同均隔离。无法检测重新编码后的近重复。参与者按视频 ID 前缀统计，不推断实际厨房数。
- 自动发现 EPIC_100_train.csv、EPIC_100_validation.csv、EPIC_Sounds_train.csv、EPIC_Sounds_validation.csv。可加 --csv 文件1 文件2 显式指定全部标注。需要 video_id、start_timestamp、stop_timestamp、narration 或 class。仅 class_id 无类别名的计入 needs_class_mapping，不伪造文字。不同发布版本只指定一套标注。使用前确认数据和分组授权，官方保留测试集不要放入根目录。
- 保留 V19 原有参与者分组，新参与者按固定哈希分组，约 70/10/10/10。检查 missing_folds 和每组人数。旧覆盖率为匹配视频 ID 中拟合集时间区间并集占候选总时长的比例，仅反映旧清单。新增验证来源应独立保留。
- 同时统计步长 1、2、5 秒，实际索引默认步长 2 秒。过去 4 秒完整结束的事件可见，未来 1 秒内开始的事件仅作标签。triple 表示有历史文字标注，不保证现场语音。只有音画的窗口单列。
- windows.jsonl 是 V20 候选索引，按 video_id 关联 V20_DATA_INVENTORY.json 的有效文件和 events 列表。事件格式为 [起点,终点,类别,文字]，past_ids 和 onset_ids 为零基索引。输入只能使用 past_ids，禁止把整个事件列表送进编码器。此索引不直接替换 V19 校验过的训练清单。空分组、标注缺失、隔离文件需先复核。
- 本地保留完整目录。V20_DATA_INVENTORY.json 和 V20_RESOURCE_REPORT.json 包含本机路径，仅回传 metrics.zip，其中只有 V20_DATA_AUDIT.md 和 summary.json。不要提交原视频、标注、权重或本地路径。

## 云端测试

使用原 stage26_trainval 清单和 V18 报告中的固定分组，核验 260/85/76/80。合成 256×144、30 FPS、16 kHz 媒体及微型标注测试通过，含损坏、下载中、重复内容跨组隔离和报告打包。未访问本机新下载视频。
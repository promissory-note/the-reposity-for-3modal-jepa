# HADES V14 复现实验步骤

## 0. 环境与资源

- 仓库根目录运行；Python 3.11 + PyTorch 2.13.0+cu132 + transformers 4.57.6 + bitsandbytes 0.51.0（AdamW8bit）。
- 本地上游资源（未上传，需本机准备或通过环境变量指向）：
  ```bash
  export V12=/path/to/v12_run              # 含 {media,text,speech}/cache.gz, 对应适配器/校准/temporal；V12/media/teacher.pt
  export CLIPS=/path/to/v12_crema_clips    # 264+192 个 CREMA 片段
  export QWEN=/path/to/qwen                # 本地 Qwen2.5-0.5B-Instruct
  export MANIFEST=data/real/stage26_trainval.jsonl
  export LABELS=/path/to/labels.pt         # 或按 OPENCODE_V13 第 2 节用 v13_targets.py 生成
  export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  ```
- 真实 EPIC 媒体通过只读软链接挂到 `data/raw/EPIC-KITCHENS-100`；缓存/媒体不随仓库发布。
- 主干 560.3M `model.pt` 未上传；本仓库的 `reports/v14` 与 `weights/hades_v14` 是本次本地训练产物的只读归档。

## 1. 重新训练 560.3M 世界（GPU，约 4.5 分钟/640 步）

```bash
WORLD_OUT=runs/v14_world_repro
python scripts/v14_train_world.py \
  --manifest "$MANIFEST" --out "$WORLD_OUT" \
  --steps 640 --seed 42 --device cuda --max-vram-gib 7.2 \
  --grad-accum 1 --validate \
  --teacher-cache "$V12/media/teacher.pt"
export WORLD="$WORLD_OUT/model.pt"
```

注意：`--grad-accum 16` 在 8GB 卡会 OOM（峰值约 6.80GiB reserved、空闲约 0.02GiB）；`--grad-accum 1` 成功（峰值 reserved 5.7168GiB、空闲 1.0989GiB）。只保存 weights-only `model.pt`（2.4GB，因磁盘限制不保存优化器 checkpoint）。

## 2. 重建 V14 缓存、Recovery 适配器、校准与 temporal

```bash
V14_OUT=runs/v14_repro
python scripts/v12_cache.py --world "$WORLD" --mode text --manifest "$MANIFEST" \
  --teacher "$V12/media/teacher.pt" --out "$V14_OUT/text/cache.gz" --batch 4 --device cuda
python scripts/v12_cache.py --world "$WORLD" --mode media --manifest "$MANIFEST" \
  --teacher "$V12/media/teacher.pt" --out "$V14_OUT/media/cache.gz" --batch 1 --device cuda \
  --video-cache data/processed/cache/stage26_video_windows.pt
python scripts/v12_cache.py --world "$WORLD" --mode crema --crema "$CLIPS" --qwen "$QWEN" \
  --out "$V14_OUT/speech/cache.gz" --batch 2 --device cuda

for mode in media text speech; do
  python scripts/v12_train.py --cache "$V14_OUT/$mode/cache.gz" \
    --out "$V14_OUT/$mode/race" --epochs 8 --meta 2 --seed 42
  best=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["best"])' "$V14_OUT/$mode/race/selection.json")
  python scripts/v12_calibrate.py --cache "$V14_OUT/$mode/cache.gz" \
    --adapter "$V14_OUT/$mode/race/$best.pt" --out "$V14_OUT/$mode/error"
  python scripts/v12_calibrate.py --cache "$V14_OUT/$mode/cache.gz" \
    --adapter "$V14_OUT/$mode/race/$best.pt" --out "$V14_OUT/$mode/balanced" --balanced
done
python scripts/v12_transcript.py --cache "$V14_OUT/speech/cache.gz" \
  --adapter "$V14_OUT/speech/race/no_teacher.pt" --out "$V14_OUT/speech/temporal"
```

## 3. V13 读取头与独立复核

```bash
export V12="$V14_OUT"
bash scripts/run_v13.sh "$V12" "$V14_OUT/v13/media" media
bash scripts/run_v13.sh "$V12" "$V14_OUT/v13/text" text
bash scripts/run_v13.sh "$V12" "$V14_OUT/v13/speech" speech
```

把语音选中的小权重整理为 release 目录（与仓库 `weights/hades_v14/` 对应）：

```bash
REL="$V14_OUT/release"; mkdir -p "$REL"
cp "$V14_OUT/speech/race/no_teacher.pt" "$REL/speech.pt"
cp "$V14_OUT/speech/temporal/temporal.pt" "$REL/temporal.pt"
cp "$V14_OUT/speech/balanced/calibration.pt" "$REL/balanced.pt"
cp "$V14_OUT/speech/error/calibration.pt" "$REL/error.pt"
cp "$V14_OUT/v13/speech/future/future.pt" "$REL/future.pt"
cp "$V14_OUT/v13/speech/linear/speech.pt" "$REL/linear.pt"
cp "$V14_OUT/v13/speech/phonetic/phonetic.pt" "$REL/phonetic.pt"
```

独立验证（192 个新演员片段 1064–1079；需已有验证过 SHA 的片段目录）：

```bash
python scripts/v13_holdout.py --device cuda --world "$WORLD" --adapter "$REL/speech.pt" \
  --dir "$V14_OUT/new_clips" --out "$V14_OUT/held.pt"
python scripts/v13_confirm.py --cache "$V14_OUT/held.pt" --adapter "$REL/speech.pt" \
  --old "$REL/temporal.pt" --linear "$REL/linear.pt" --phone "$REL/phonetic.pt" \
  --out "$V14_OUT/confirm.json"
python scripts/v13_future_check.py --device cuda --world "$WORLD" \
  --dir "$V14_OUT/new_clips" --release "$REL" --head "$REL/future.pt" \
  --centers "$V14_OUT/centers.json" --write-centers-from "$V14_OUT/speech/cache.gz" \
  --out "$V14_OUT/future_confirm.json"
python scripts/v13_predict.py --device cuda --world "$WORLD" --adapter "$REL/speech.pt" \
  --head "$REL/phonetic.pt" --clip "$CLIPS/1048_DFA_ANG_XX.flv" --out "$V14_OUT/example.json"
```

## 4. 测试

```bash
python -m pytest -q tests/test_v14.py tests/test_v12.py tests/test_v13.py
bash scripts/test_core.sh
```

要求：GPU 7.5GiB 可见显存（RTX 5070 Laptop 8GB），磁盘至少预留 5GB 用于 2.4GB 主干及缓存；不要在验证集上选参，先搜索/guard 锁定，再一次性审计 validation 与新演员独立集。

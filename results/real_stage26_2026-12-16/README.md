# Real-data training results (2026-12-16)

- Full report: `TRAINING_REPORT_2026-12-16.md` (also at `reports/TRAINING_REPORT_2026-12-16.md`)
- `summary/`: ablation and scale summaries, real-data audits
- `runs/<run>/`:
  - `metrics.json`, `validation.jsonl` (final paired validation from training)
  - `diagnostics/`: `train_metrics.csv`, `validation_metrics.csv`, `training_curves.svg`
  - `rich_eval_validation/report.json`, `rows.jsonl` (80 windows, rich metrics)
  - `rich_eval_test/report.json`, `rows.jsonl` (372 windows, locked final test; scale runs only)

Excluded from git: checkpoints/model weights (~71–178 MB each, see report §8), large latent `.npz` files, raw videos/audio caches.

Re-run rich eval:
```bash
PYTHONPATH=src python scripts/evaluate_real.py \
  --checkpoint runs/real_scale/C_liquid_cross0_1000_s42/checkpoints/best.pt \
  --split validation --manifest data/real/stage26_trainval.jsonl \
  --device cuda --batch-size 8 --num-workers 2 --output-dir runs/eval_tmp
```

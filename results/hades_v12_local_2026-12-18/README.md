# HADES V12 Local Delivery (2026-12-18)

- Base: `research/hades-v12` @ `e2c104fbf8e6e88d032986dc7f131e294260b123`
- Full report: `REPORT.md` (also `reports/HADES_V12_LOCAL.md`); short summary: `SUMMARY.md`
- Source local run: `runs/v12_20261218_1534/` (not committed; caches/teacher/media stay local)

## Contents
- `demo/`: synthetic 18-window interface smoke test (selection/report/audit only)
- `media/`: EPIC-KITCHENS-2023 stage26 real tri-modal run; `race/` = HADES self-evolution selection/report/controller and candidate adapters; selected `r8` (not eligible for promotion)
- `text/`: EPIC text-only run; selected `mask_obs` (not eligible for promotion); `race/` retains self-evolution records
- `speech/`: CREMA-D audiovisual run; selected `no_teacher` (eligible_for_trial=True); `race/` = self-evolution records; `temporal/` and `blackout.json` are auxiliary time-retrieval/blackout checks
- `best_weights/`: explicit copies of the three selected adapters (`media_best_r8.pt`, `text_best_mask_obs.pt`, `speech_best_no_teacher.pt`) plus `speech_temporal.pt`
- `*/error/` and `*/balanced/`: calibration reports + calibration weights; `*/continual/`: streaming replay reports + protected weights
- `logs/`: core test, per-mode stdout, example predictor logs; per-mode `log.txt` also retained
- `hades_v12_review.tgz`: light review bundle (JSON/TXT/LOG/MD only; no media, teacher cache or weights)
- `revision.txt`, `packages.txt`, `example.json/log`: environment and sample predictor record

Not uploaded: raw EPIC/CREMA media, Qwen2.5-0.5B-Instruct model, teacher caches, cache.gz, and default `weights/hades_v12` (already on base branch). Default/old models were not overwritten.

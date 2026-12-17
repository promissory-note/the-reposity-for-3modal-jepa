# HADES V9 Phase 1 Local Pilot Deliverables

- Date: 2026-12-17
- Target branch: `research/hades-v8` (base commit `9c354fa59cf0c5454d58330494922e3613ad407e`)
- Repo: https://github.com/promissory-note/the-reposity-for-3modal-jepa

Contents:
- `ENVIRONMENT.md`, `TRAINING_REPORT.md`, `GPU_MEMORY.json`
- `COLLAPSE_REPORT.json`, `MODALITY_ANALYSIS.json` (native JEPA diagnostics: trained `trial_02_unified_teacher` vs same-structure random-init)
- `HADES_V9_DIAGNOSTICS.zip` (reports/JSONs/logs/patch; no raw media, no Qwen model, no teacher cache)
- `logs/`, `A_cosine_s42/`, `B_prototype_s42/` (20-step GPU pilot: metrics, validation windows, diagnostics CSV/curves)
- `hades_v9_code.patch`, plus new scripts `scripts/diagnose_v9.py`, `scripts/run_v9_pilot.sh`
- Pretrained pilot weights under `A_cosine_s42/` and `B_prototype_s42/` (Git LFS): see README in each folder if present.

Not uploaded here: original EPIC audio/video, local Qwen2.5-0.5B-Instruct model files, offline teacher cache `teacher_qwen.pt` (derived from third-party model; kept locally under `runs/hades_v9_pilot/`).

# HADES V10 Local Validation Results (2026-12-18)

- Base: `research/hades-v10-evolution` @ `d9a50e11069a412f4c1c7f97277126438e17a7d7`
- Report: `REPORT.md` (also `reports/HADES_V10_LOCAL.md`)
- Raw run output source: `runs/v10_20261218_0941/` (not committed; local worktree)
- Contents:
  - `speed.json`: synthetic ATG compiled-vs-scalar search timing/parity
  - `exchange.json`, `media_exchange.json`: strict budget exchange output drift (text vs real media 80 windows)
  - `reallocation_diag.json`: prediction and representation-collapse metrics before/after parameter reallocation (A/B)
  - `serial/metrics.json`, `shared/metrics.json`: real EPIC ATG search serial vs compiled
  - `deployA.json`, `deployB.json`: 3-seed QA deployment replay
  - `A/`, `B/`: native self-evolution reports/replays/search; `Aplus/`, `Bplus/`: reinvest proposals
  - `decisionA.json`, `decisionB.json`: allocation guard decisions (A eligible; B not eligible)
  - `newA.pt`, `newB.pt`: experimental candidate weights (443 KB each; NOT default/promoted)
  - `logs/`: command stdout/stderr and GPU monitor logs
  - `v10_open_diag.py`, `v10_local_code.patch`: new local diagnostic script and patch
- Not included: raw EPIC audio/video, Qwen model, teacher cache, V9 base 70MB weights (already on base branch via LFS)

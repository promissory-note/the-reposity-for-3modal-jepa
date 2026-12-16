# Selected 1000-step model weights (Git LFS)

Uploaded via Git LFS (files are ~175–178 MB each; original `checkpoints/best.pt`, including optimizer/scheduler state for resume).

| model | memory | cross | seed | checkpoint step | best val loss | validation U | test U |
|---|---|---|---:|---:|---:|---:|---:|
| `A_off_cross0_1000_s42/best.pt` | off | 0.0 | 42 | 950 | 0.2999 | 0.03455 | 0.03439 |
| `C_liquid_cross0_1000_s42/best.pt` | liquid | 0.0 | 42 | 950 | 0.2967 | 0.03342 | 0.03318 |

- `SHA256SUMS`: original file checksums
- Loading (inference): `payload = torch.load(path, map_location="cpu", weights_only=False)`; build `JepaCore(payload["config"])`, `model.load_state_dict(payload["model"])` (or use `tav_jepa.training.load_checkpoint` / `tav_jepa.forecast.load_world`)
- Git LFS clone: `git lfs install && git lfs pull`

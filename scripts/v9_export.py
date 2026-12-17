"""Create a CPU deployment checkpoint without overwriting existing artifacts."""

import argparse
from pathlib import Path

import torch
from v9_audit import MANIFEST, contexts
from v9_wires import baseline, drift, flatten, split_text

from tav_jepa.compact import CompactForecast
from tav_jepa.forecast import load_world
from tav_jepa.models.depth_wires import MODES
from tav_jepa.training.checkpoint import file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=MODES, default="dense")
    p.add_argument("--semantic", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    net = load_world(a.world)
    compact = CompactForecast(net, a.semantic, a.mode)
    x = next(split_text(contexts(MANIFEST, net, split="train", active=True)))
    with torch.inference_mode():
        ref = flatten(baseline(net, x))
        result = flatten(compact(x))
        check = {k: drift(ref[k], v) for k, v in result.items()}
        if a.mode == "dense" and max(v["max_abs"] for v in check.values()) > 1e-6:
            raise ValueError(check)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        compact.save(a.out)
        restored = CompactForecast.load(a.out)
        torch.testing.assert_close(flatten(restored(x)), result, atol=1e-6, rtol=1e-6)
    print(
        "online",
        net.online_parameter_count(),
        "export",
        sum(p.numel() for p in compact.parameters()),
    )
    print("First training text batch only", check)
    print(a.out, file_sha256(a.out))


if __name__ == "__main__":
    main()

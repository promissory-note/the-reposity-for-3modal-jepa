"""Check the compiled HADES search against the scalar implementation, CPU single-thread."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from tensor_controls import task

from tav_jepa.models.atg import plans
from tav_jepa.models.observation_prior import Samples
from tav_jepa.training.atg_compiled import compile_pool, fold_errors
from tav_jepa.training.atg_search import features, search
from tav_jepa.training.tensor_search import errors, ridge, setup


def benchmark():
    gen = torch.Generator().manual_seed(42)

    def draw(*dims):
        return torch.randn(*dims, generator=gen)

    def seen(*dims):
        return torch.rand(*dims, generator=gen) > 0.2

    n = 421
    x = {k: (draw(n, 32), seen(n)) for k in ("audio", "text", "video")}
    y = draw(n, 4, 12)
    y[:, :, 0] += 4 * x["video"][0][:, 0, None]
    s = Samples(
        draw(n, 16, 12),
        seen(n, 16),
        y,
        seen(n, 4),
        [str(i % 19) for i in range(n)],
        "train",
    )
    train = torch.arange(n) % 19 >= 4
    _, _, base, z = setup(s, "video", x, train)
    pool = tuple(plans())

    def scalar():
        result = []
        for e in pool:
            a = features(z, e)
            w = ridge(a[train], (s.target - base)[train], s.valid[train], 8.0)
            result.append(errors(base + (a @ w)[:, None], s)[~train])
        return torch.stack(result)

    def compiled():
        return fold_errors(z, pool, base, s, train, 8.0)

    def time_both(slow, fast, repeats):
        durations = {"scalar": [], "shared": []}
        for i in range(repeats + 1):
            for name, fn in [("scalar", slow), ("shared", fast)][:: (-1) ** i]:
                start = perf_counter()
                fn()
                if i:
                    durations[name].append(1000 * (perf_counter() - start))
        med = {k: median(v) for k, v in durations.items()}
        return {
            "ms": durations,
            "median_ms": med,
            "speedup": med["scalar"] / med["shared"],
        }

    original = scalar()
    actual = compiled()
    torch.testing.assert_close(actual, original, atol=1e-10, rtol=1e-10, equal_nan=True)
    report = {
        "kind": "synthetic",
        "torch": str(torch.__version__),
        "n": n,
        "people": 19,
        "candidates": len(pool),
        "columns": 7 * len(pool),
        "unique": len(compile_pool(pool)[0]),
        "max_loss_difference": float((original - actual).abs().nan_to_num().max()),
        "fold_scoring": time_both(scalar, compiled, 13),
        "full_cv": time_both(
            lambda: search(s, "video", x),
            lambda: search(s, "video", x, compiled=True),
            5,
        ),
    }
    for key in ("parity", "additive", "noise", "continuous"):
        data, sample = (x, s) if key == "continuous" else task(key, "train", 42)
        name = "video" if key == "continuous" else "audio"
        args = (sample, name, data, (2.0, 3.0, 4.5), 0.25)
        a, b = (search(*args, compiled=flag)[1] for flag in (False, True))
        if any(
            a[k]["diagram"] != b[k]["diagram"] or abs(a[k]["mse"] - b[k]["mse"]) > 1e-10
            for k in a
        ):
            raise ValueError((key, a, b))
        report[key] = b
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    data = benchmark()
    print(
        data["unique"],
        data["max_loss_difference"],
        data["fold_scoring"]["speedup"],
        data["full_cv"]["speedup"],
    )
    with a.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

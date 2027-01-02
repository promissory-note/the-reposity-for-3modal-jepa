"""Isolated CPU calibration microbenchmark. No model, dataset or remote calls."""

import argparse
import json
import resource
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import normalize

from v27 import events


def run(backend, n=256, d=3072, reps=3):
    rng = torch.Generator().manual_seed(429)
    x = {k: normalize(torch.randn(2 * n, d, generator=rng), dim=1) for k in events.ARMS}
    y = torch.randn(2 * n, 4, d, generator=rng)
    people = [f"person_{i % 15}" for i in range(n)]
    seconds = []
    for _ in range(reps):
        start = perf_counter()
        result = events.fit(x, y, people, compact=(backend == "compact"))
        seconds.append(perf_counter() - start)
        fingerprint = sum(float(w.sum()) for w in result[2].values())
        del result
    return {
        "scope": "synthetic_event_fit_only",
        "backend": backend,
        "pairs": n,
        "width": d,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "seconds": seconds,
        "median_seconds": median(seconds),
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "weight_sum": fingerprint,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("explicit", "compact"))
    print(json.dumps(run(parser.parse_args().backend), allow_nan=False))

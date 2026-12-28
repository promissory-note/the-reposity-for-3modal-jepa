"""Atomic, single-run checkpoints for trusted local V23 jobs only."""

import hashlib
import math
import os
import random

import numpy as np
import torch

from v20.common import digest, dump, load, read, save, sha

from .model import Bank


def rng(dev):
    name, keys, *other = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), *other),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
    }


def restore_rng(state, dev):
    random.setstate(state["python"])
    name, keys, *other = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *other))
    torch.set_rng_state(state["cpu"])
    if dev.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], dev)


class Paused(Exception):
    """A requested stop after a committed, recoverable update."""


class Journal:
    def __init__(self, out, config, dev, resume):
        self.out = out
        self.config = config
        self.dev = dev
        self.resume = resume
        self.path = out / "recover.pt"
        self.best = out / "best.pt"
        self.pending = out / "pending_best.pt"
        self.curve = []
        self.best_sha = None
        self.final = None
        self.interval = 2000
        self.pause_at = None
        self.period = config["epoch_steps"]
        if resume:
            if digest(read(out / "config.json")) != digest(config):
                raise ValueError("different run configuration")
            if any(p.is_symlink() for p in out.iterdir()):
                raise ValueError("refuse linked run files")
        else:
            out.mkdir()
            dump(out / "config.json", config)

    def publish(self):
        # If killed after recover.pt was committed, complete its pending best move.
        if (
            self.best_sha
            and self.pending.exists()
            and sha(self.pending) == self.best_sha
        ):
            os.replace(self.pending, self.best)
        dump(self.out / "curve.json", self.curve)

    def observe(self, model, point, search):
        if not math.isfinite(point["score"]):
            raise FloatingPointError("nonfinite search")
        if not self.curve or point["score"] > max(x["score"] for x in self.curve):
            save(self.pending, model.state_dict())
            self.best_sha = sha(self.pending)
        self.curve.append(point)
        if point["step"] == self.config["steps"]:
            self.final = search

    def commit(self, net, opt, fn, log, stats):
        log.flush()
        os.fsync(log.fileno())
        lanes = {i: (k, t, u, tuple(v)) for i, (k, t, u, v) in fn.carry.lanes.items()}
        payload = {
            "contract": digest(self.config),
            "rng": rng(self.dev),
            "net": net.state_dict(),
            "opt": opt.state_dict(),
            "lanes": lanes,
            "resets": fn.carry.resets,
            "stats": stats,
            "curve": self.curve,
            "final": self.final,
            "best_sha": self.best_sha,
            "offset": log.tell(),
        }
        save(self.path, payload)
        self.publish()
        if stats["step"] == self.pause_at:
            raise Paused(stats["step"])

    def start(self, net, opt, fn, pairs):
        if not self.resume:
            return {}
        checkpoint = load(self.path)
        if checkpoint["contract"] != digest(self.config):
            raise ValueError("wrong recovery checkpoint")
        stats = checkpoint["stats"]
        prefix = hashlib.sha256()
        n = stats["step"]
        for ids in pairs[:n]:
            prefix.update(str([ids]).encode())
        if not 0 < n <= len(pairs) or prefix.hexdigest() != stats["stream"]:
            raise ValueError("wrong checkpoint position")
        self.curve = checkpoint["curve"]
        self.final = checkpoint["final"]
        self.best_sha = checkpoint["best_sha"]
        self.publish()
        if self.best_sha and sha(self.best) != self.best_sha:
            raise ValueError("best checkpoint mismatch")
        net.load_state_dict(checkpoint["net"], strict=True)
        opt.load_state_dict(checkpoint["opt"])
        fn.carry.lanes = {
            i: (k, t, u, Bank(*(a.to(self.dev) for a in v)))
            for i, (k, t, u, v) in checkpoint["lanes"].items()
        }
        fn.carry.resets = checkpoint["resets"]
        # Discard only the interrupted, uncommitted suffix of this job's JSONL.
        with (self.out / "steps.jsonl").open("r+b") as f:
            offset = checkpoint["offset"]
            if not 0 < offset <= f.seek(0, 2):
                raise ValueError("truncated step log")
            f.seek(offset - 1)
            if f.read(1) != b"\n":
                raise ValueError("invalid log boundary")
            f.truncate(offset)
        restore_rng(checkpoint["rng"], self.dev)
        return stats

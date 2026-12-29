"""Research reserve only. No import, switch or update in v23t.run.

A frozen, version-pinned V23-T predicts before the delayed transition arrives.
The separate slow adapter lives on CPU. Its predictions are NEVER training labels.
"""

import math
import random
from collections import Counter
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from src.tav_jepa.training.v16 import Replay
from v20.common import load, save
from v228m.history import batch_past


class DiverseReplay(Replay):
    """V16 EMA difficulty and 4:1 cap, with bounded, source-balanced latent records."""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.index = {}
        self.cost = {}
        self.rng = random.Random(seed)
        self.fresh = self.count = 0

    def add(self, key, item, loss):
        if key in self.index:
            raise ValueError("duplicate transition")
        self.index[key] = item
        self.record(key, loss)  # original V16 finite-value check and cost EMA
        if len(self.index) > self.capacity:
            groups = Counter(v[0] for v in self.index.values())
            crowded = groups.most_common(1)[0][0]
            # FIFO within the largest source, so rare sources survive.
            old = next(k for k, v in self.index.items() if v[0] == crowded)
            del self.index[old], self.cost[old]

    def draw(self):
        self.fresh += 1
        if not self.index or self.count >= self.fresh // 4:
            return None
        groups = sorted({v[0] for v in self.index.values()})
        chosen = self.rng.choice(groups)
        ids = [k for k, v in self.index.items() if v[0] == chosen]
        hard = sorted(ids, key=self.cost.get, reverse=True)[: max(1, len(ids) // 4)]
        self.count += 1
        return self.rng.choice(hard if self.rng.random() < 0.6 else ids)


class Reserve(nn.Module):
    """Prequential protocol. Use only a dedicated FIT stream and fixed FIT sentinels.

    Send one completed history at a time to issue(), then settle() as ground truth
    becomes available. The caller owns the fast GRU session and the physical clock.
    reset_episode() discards unresolved predictions, never inventing labels.
    """

    def __init__(
        self,
        width,
        *,
        checkpoint,
        watch_sources,
        enabled=False,
        rank=8,
        capacity=128,
        lr=1e-3,
        tolerance=0.0,
        seed=239,
    ):
        super().__init__()
        if (
            not checkpoint
            or not watch_sources
            or min(width, rank, capacity) < 1
            or not (0 < lr <= 1 and 0 <= tolerance < 1)
        ):
            raise ValueError("invalid reserve policy")
        self.enabled = enabled
        self.contract = (
            width,
            checkpoint,
            tuple(sorted(set(watch_sources))),
            rank,
            capacity,
            lr,
            tolerance,
            seed,
        )
        self.tolerance = tolerance
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.adapter = nn.Sequential(
                nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False)
            )
            nn.init.zeros_(self.adapter[-1].weight)
        self.opt = torch.optim.AdamW(self.adapter.parameters(), lr=lr)
        self.bank = DiverseReplay(capacity, seed)
        self.watch = {}
        self.pending = {}
        self.last = {}
        self.episode = None
        self.clock = -1
        self.accepted = self.rejected = 0
        self.dataset = None

    def forward(self, pred):
        if not self.enabled:
            return pred
        raw = pred.detach().to(device="cpu", dtype=torch.float32)
        return raw + 0.1 * self.adapter(raw).tanh()

    def check(self, net, data, i):
        if (
            not self.enabled
            or not self.training
            or net.training
            or net.ema.training
            or not net.spec.far
        ):
            raise RuntimeError(
                "explicit training reserve and frozen eval H10 model required"
            )
        if i not in data.valid or data.rows[i]["fold"] != "fit":
            raise ValueError("fit stream only")
        key = data.rows[i]["video_id"]
        if self.dataset not in (None, (data.key, data.report["fit_plan"])):
            raise ValueError("changed stream")
        self.dataset = (data.key, data.report["fit_plan"])
        return key, key.split("_")[0], data.time(i)

    def reset_episode(self):
        n = len(self.pending)
        self.pending.clear()
        self.episode = None
        self.clock = -1
        return n

    @torch.no_grad()
    def issue(self, net, data, i):
        key, source, t = self.check(net, data, i)
        if (
            self.episode not in (None, key)
            or t < self.clock
            or t <= self.last.get(key, -1)
        ):
            raise ValueError("reset at video change, no replaying timestamps")
        if len(self.pending) >= self.bank.capacity:
            raise ValueError("settle outstanding transitions first")
        dev = net.position.device
        recent = data.recent(i, dev)
        past = batch_past([data.archive.get(i, data.seconds)], dev)
        out = net((*recent, past))
        q = torch.cat([out["latent"], out["far"]["latent"]], 1).float().cpu()
        pred = self(q)
        if not torch.isfinite(pred).all():
            raise FloatingPointError("bad prediction")
        self.episode = key
        self.last[key] = self.clock = t
        self.pending[i] = (source, t, q, pred)
        return pred.clone()

    def settle(self, net, data, i, now):
        key, source, t = self.check(net, data, i)
        if (
            key != self.episode
            or i not in self.pending
            or not math.isfinite(now)
            or now < max(self.clock, t + 10)
        ):
            raise ValueError("not a matured pending transition")
        # Onset labels may describe actions ending AFTER the tenth second.
        # Do not learn a caption until the action itself is complete.
        if any(t <= start < t + 10 and end > now for start, end in data.events[key]):
            raise ValueError("wait for completed captions")
        _, _, raw, pred = self.pending[i]
        with torch.no_grad():
            dev = net.position.device
            _, near = data.front.batch([i], dev)
            far = data.far([i], dev)
            truth = (
                torch.cat([net.observed(y, True) for y in (near, far)], 1).float().cpu()
            )
            before = float(F.mse_loss(pred, truth))
        if not math.isfinite(before):
            raise FloatingPointError("invalid target")
        self.clock = now
        self.last[key] = max(self.last[key], math.ceil(now) - 1)
        del self.pending[i]
        item = (source, raw, truth)
        status = {"prequential_mse": before, "updated": False}
        if source in self.contract[2]:
            if source not in self.watch:
                self.watch[source] = item
            return dict(status, reason="sentinel")
        if len(self.watch) != len(self.contract[2]):
            return dict(status, reason="missing sentinel")
        replay = self.bank.draw()
        accepted = self._propose(item, replay)
        if replay is not None:
            self.bank.record(replay, float(self.cost(self.bank.index[replay]).detach()))
        self.bank.add(i, item, before)
        return dict(
            status,
            updated=accepted,
            reason="accepted" if accepted else "rollback",
            replay=replay,
        )

    def cost(self, item):
        _, raw, truth = item
        return F.mse_loss(self(raw), truth)

    def _propose(self, item, replay):
        if not self.enabled or not self.training or not self.watch:
            raise RuntimeError("protected training only")
        with torch.no_grad():
            initial = [float(self.cost(v)) for v in self.watch.values()]
            current = float(self.cost(item))
        saved = deepcopy((self.adapter.state_dict(), self.opt.state_dict()))
        accepted = False
        try:
            self.opt.zero_grad(set_to_none=True)
            loss = self.cost(item)
            if replay is not None:
                loss = 0.75 * loss + 0.25 * self.cost(self.bank.index[replay])
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.adapter.parameters(), 1.0, error_if_nonfinite=True
            )
            self.opt.step()
            with torch.no_grad():
                accepted = float(self.cost(item)) < current and all(
                    float(self.cost(v)) <= old + self.tolerance
                    for v, old in zip(self.watch.values(), initial, strict=True)
                )
        finally:
            if not accepted:
                self.adapter.load_state_dict(saved[0])
                self.opt.load_state_dict(saved[1])
                self.rejected += 1
            else:
                self.accepted += 1
            self.opt.zero_grad(set_to_none=True)
        return accepted

    def snapshot(self, path):
        # Separate trusted local artifact, never part of the metrics archive.
        b = self.bank
        save(
            path,
            {
                "contract": self.contract,
                "model": self.state_dict(),
                "optimizer": self.opt.state_dict(),
                "bank": (b.index, b.cost, b.fresh, b.count, b.rng.getstate()),
                "state": {
                    k: getattr(self, k)
                    for k in (
                        "watch",
                        "pending",
                        "last",
                        "episode",
                        "clock",
                        "accepted",
                        "rejected",
                        "dataset",
                    )
                },
            },
        )

    def resume(self, path):
        p = load(path)
        if p["contract"] != self.contract:
            raise ValueError("wrong frozen base or replay contract")
        self.load_state_dict(p["model"], strict=True)
        self.opt.load_state_dict(p["optimizer"])
        b = self.bank
        b.index, b.cost, b.fresh, b.count, rng = p["bank"]
        b.rng.setstate(rng)
        for k in (
            "watch",
            "pending",
            "last",
            "episode",
            "clock",
            "accepted",
            "rejected",
            "dataset",
        ):
            setattr(self, k, p["state"][k])

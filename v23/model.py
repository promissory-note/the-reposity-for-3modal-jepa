"""V23. All state belongs to one stream. No targets or labels in the write path."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from v20.common import BUDGET
from v20.world import unit
from v228m.model import SharedMemory, World

STAGES = {
    "a0": 0,
    "score": 0,
    "flat": 0,
    "ramp": 0,
    "ramp_text": 0,
    "a5_text": 5,
    "last": 0,
    "curriculum": 0,
    "a1": 1,
    "a2": 2,
    "a3": 3,
    "a4": 4,
    "reset": 4,
    "a5": 5,
    "a6": 6,
    "a6_mask": 6,
    "a6_hard": 6,
}
ORDERED = ("a5_text", "reset", "a5", "a6", "a6_mask", "a6_hard")


class Bank(NamedTuple):
    hidden: torch.Tensor
    slots: torch.Tensor
    count: torch.Tensor
    used: torch.Tensor
    age: torch.Tensor
    tail: torch.Tensor
    archive: torch.Tensor
    filled: torch.Tensor
    pending: torch.Tensor


def detached(state):
    return Bank(*(t.detach() for t in state))


def attend(module, q, values, valid, identity=0):
    safe = valid.clone()
    active = valid.any(1)
    safe[:, 0] |= ~active
    result = module(
        q, values + identity, values, key_padding_mask=~safe, need_weights=False
    )[0]
    return result * active[:, None, None]


class Competitive(SharedMemory):
    """32 addresses. Refresh near duplicates, otherwise write at most one new slot."""

    def __init__(self, stage, w, d):
        super().__init__(5, w, d)
        self.stage = stage
        if stage >= 2:
            self.focus = nn.MultiheadAttention(d, 4, batch_first=True)
            self.admit = nn.Linear(d, 1)
            nn.init.constant_(self.admit.bias, 2.5)
        if stage >= 3:
            self.routes = nn.Linear(d, 3 if stage >= 6 else 2)
        if stage >= 4:
            self.value = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 1))
        if stage >= 6:
            self.pool = nn.Linear(d, 1)
            self.retrieve = nn.MultiheadAttention(d, 4, batch_first=True)

    def empty(self, ref):
        h, slots, n = super().empty(ref)
        return Bank(
            h,
            slots,
            n,
            n[:, None].expand(-1, self.k).bool(),
            n[:, None].expand(-1, self.k),
            slots[:, :7],
            h.new_zeros(len(h), 128 if self.stage >= 6 else 0, self.d),
            n,
            slots[:, :8],
        )

    def future(self, base, s):
        """Per-horizon retrieval. Zero memory leaves short-context queries unchanged."""
        with torch.autocast(base.device.type, enabled=False):
            q = self.query(base.float())
            work = attend(self.attend, q, unit(s.slots), s.used, self.identity)
            logits = self.routes(q)
            valid = [torch.ones_like(s.count, dtype=torch.bool), s.used.any(1)]
            if self.stage >= 6:
                live = torch.arange(128, device=q.device)[None] < s.filled[:, None]
                long = attend(self.retrieve, q, unit(s.archive), live)
                valid.append(live.any(1))
            weights = logits.masked_fill(
                ~torch.stack(valid, 1)[:, None], -torch.inf
            ).softmax(-1)
            extra = weights[:, :, 1:2] * self.project(work)
            if self.stage >= 6:
                extra = extra + weights[:, :, 2:3] * self.project(long)
            return base + 0.25 * extra

    def recurrent(self, x, s, n):
        if self.stage == 1:
            return self.gru(x, s.hidden[None].contiguous())[0], s.tail
        # The same previous seven observations are visible at a chunk boundary.
        seq = torch.cat([s.tail, x], 1)
        b, t, d = x.shape
        ctx = seq.unfold(1, 8, 1).transpose(-1, -2).reshape(b * t, 8, d)
        seen = s.count[:, None] + torch.arange(t, device=x.device)
        pad = (torch.arange(7, -1, -1, device=x.device) > seen[..., None]).reshape(
            b * t, 8
        )
        z = self.focus(
            x.reshape(b * t, 1, d), ctx, ctx, key_padding_mask=pad, need_weights=False
        )[0]
        gates = self.admit(z.view(b, t, d)).sigmoid()
        old = s.hidden
        hs = []
        for v, a in zip(x.unbind(1), gates.unbind(1), strict=True):
            candidate = self.gru(v[:, None], old[None].contiguous())[0][:, 0]
            old = torch.lerp(old, candidate, a)
            hs.append(old)
        ids = n[:, None] + torch.arange(7, device=x.device)
        return torch.stack(hs, 1), seq[torch.arange(b, device=x.device)[:, None], ids]

    def advance(self, joint, mask, state=None):
        s = self.empty(joint) if state is None else state
        if not joint.size(1):
            zero = joint.new_zeros(())
            return s, zero, zero
        live = mask.any(-1)
        n = live.sum(1)
        x = F.silu(self.reduce(torch.cat([joint, mask.float()], -1)))
        h, tail = self.recurrent(x, s, n)
        rows = torch.arange(len(n), device=x.device)
        last = torch.where((n > 0)[:, None], h[rows, (n - 1).clamp_min(0)], s.hidden)
        prev = torch.cat([s.hidden[:, None], h[:, :-1]], 1)
        error = (unit(self.forecast(prev)) - joint.detach()).square().mean(-1)
        stamp = s.count[:, None] + torch.arange(h.size(1), device=x.device)
        ready = (stamp > 0) & live
        cost = (error * ready).sum() / ready.sum().clamp_min(1)
        signals = (
            torch.stack([error.detach().clamp(0, 4), ready.float()], -1)
            * ready[..., None]
        )
        logits = self.write(torch.cat([h, mask.float()], -1)) + self.signal(signals)
        slots, used, age = s.slots, s.used, s.age
        archive, filled, pending = s.archive, s.filled, s.pending
        writes = x.new_zeros(())
        for j, current in enumerate(h.unbind(1)):
            # Hard address decisions never claim a gradient. Logits also set
            # differentiable refresh strength. Value is trained via slot removal.
            with torch.no_grad():
                sim = F.cosine_similarity(current[:, None], slots, dim=-1).masked_fill(
                    ~used, -2
                )
                best, near = sim.max(1)
                vacant = (~used).any(1)
                new = logits[:, j].masked_fill(used, -torch.inf).argmax(1)
                replace = age.argmax(1)
                accept = torch.ones_like(vacant)
                if self.stage >= 4:
                    values = self.value(slots).squeeze(-1).sigmoid() - 0.1 * (
                        age.float() / 120
                    ).clamp_max(1)
                    low, replace = values.min(1)
                    incoming = self.value(current).squeeze(-1).sigmoid()
                    accept = incoming + 0.05 * (1 - best) > low
                same = best > 0.92
                idx = torch.where(same, near, torch.where(vacant, new, replace))
                do = live[:, j] & (same | vacant | accept)
                pick = (torch.arange(self.k, device=x.device) == idx[:, None]) & do[
                    :, None
                ]
            strength = logits[:, j].sigmoid()
            # A replaced slot must not retain the evicted event.
            candidate = torch.lerp(
                current[:, None], x[:, j, None], 0.25 * strength[..., None]
            )
            merged = torch.lerp(slots, current[:, None], strength[..., None])
            slots = torch.where(
                pick[..., None],
                torch.where(same[:, None, None], merged, candidate),
                slots,
            )
            used = used | pick
            age = torch.where(pick, 0, age + live[:, j, None].long())
            writes = writes + do.sum()
            if self.stage >= 6:
                # Pool one completed 8-second block, including across chunk boundaries.
                loc = (stamp[:, j] % 8)[:, None]
                put = (loc == torch.arange(8, device=x.device)) & live[:, j, None]
                pending = torch.where(put[..., None], current[:, None], pending)
                emit = (loc[:, 0] == 7) & live[:, j]
                relevance = self.pool(pending) + self.value(pending.detach()).detach()
                summary = (pending * relevance.softmax(1)).sum(1)
                # Prefer the lowest predicted utility when the archive is full.
                with torch.no_grad():
                    minimum, weak = self.value(archive).squeeze(-1).min(1)
                    free = filled < 128
                    dest = torch.where(free, filled, weak)
                    emit = emit & (free | (self.value(summary).squeeze(-1) > minimum))
                    save = (torch.arange(128, device=x.device) == dest[:, None]) & emit[
                        :, None
                    ]
                archive = torch.where(save[..., None], summary[:, None], archive)
                filled = filled + (free & emit).long()
        state = Bank(
            last, slots, s.count + n, used, age, tail, archive, filled, pending
        )
        return state, cost, writes / n.sum().clamp_min(1)


class Forecast(World):
    def __init__(self, arm, anchor=None, *, small=False):
        super().__init__("g0", "skip", anchor, small=small)
        self.arm = arm
        self.prefix = None
        stage = STAGES[arm]
        if stage:
            old = self.predictor.long_term
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(230)
                mem = Competitive(stage, self.position.size(-1), old.d)
                mem.load_state_dict(old.state_dict(), strict=False)
                self.predictor.long_term = mem
        if self.counts()["trainable"] > BUDGET:
            raise ValueError("V23 parameter budget exceeded")

    def advance(self, past, state=None, drop=None):
        # For continuous training, modality dropout applies to recent inputs
        # only. Never erase or contaminate a persisted prefix with dropout.
        if self.prefix is not None and state is None:
            state = self.prefix
            drop = None
        return super().advance(past, state, drop)

    def temporal_memory(self, h):
        if self._pending is not None and STAGES[self.arm]:
            state, stats = self._pending
            stats["state"] = state
            if STAGES[self.arm] >= 3:
                self.predictor.query_context = lambda base: (
                    self.predictor.long_term.future(base, state)
                )
        return super().temporal_memory(h)

    def forward(self, *args, **kwargs):
        try:
            return super().forward(*args, **kwargs)
        finally:
            self.predictor.query_context = None

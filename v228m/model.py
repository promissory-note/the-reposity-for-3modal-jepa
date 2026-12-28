"""A single shared memory. State is a value, never a persistent model buffer."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from v20.common import BUDGET
from v20.world import unit
from v228.model import HistoryNet

from .attention import DYNAMIC, POLICIES, Reader, encode_recent, sparse_read
from .history import Past, batch_past

MODES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")


ALL_MODES = MODES + DYNAMIC + ("g0",)
SUITES = {
    "memory": MODES,
    "attention": DYNAMIC,
    "g0early": ("g0",),
    "geometry": ("d4", "g0"),
    "combined": MODES + DYNAMIC[1:] + ("g0",),  # D0 and M5 are identical.
}


class State(NamedTuple):
    hidden: torch.Tensor
    slots: torch.Tensor
    count: torch.Tensor


def scan(bank, values, logits, valid):
    """Exactly unroll M <- (1-w)*M + w*value without a Python loop over seconds."""
    keep = F.logsigmoid(-logits) * valid[:, :, None]
    # Sum log retentions strictly AFTER each write. FP32, no division by tiny products.
    after = F.pad(keep[:, 1:].flip(1).cumsum(1).flip(1), (0, 0, 0, 1))
    coefficients = logits.sigmoid() * valid[:, :, None] * after.exp()
    updated = (
        bank * keep.sum(1).exp()[:, :, None] + coefficients.transpose(1, 2) @ values
    )
    return updated


class SharedMemory(nn.Module):
    def __init__(self, level, w, d=256, k=32):
        super().__init__()
        self.level, self.d, self.k = level, d, k
        self.reduce = nn.Linear(w + 3, d)
        self.query = nn.Linear(w, d, bias=False)
        self.project = nn.Linear(d, w, bias=False)
        self.gate = nn.Linear(2 * d, 1)
        nn.init.constant_(self.gate.bias, -1.5)
        if level >= 2:
            self.gru = nn.GRU(d, d, batch_first=True)
        if level >= 3:
            self.write = nn.Linear(d + 3, k)
            with torch.no_grad():
                self.write.bias.copy_(
                    torch.linspace(-1, -5, k, device=self.write.bias.device)
                )
            self.identity = nn.Parameter(torch.randn(k, d) * 0.1)
            self.attend = nn.MultiheadAttention(d, 4, batch_first=True)
        if level >= 4:
            self.forecast = nn.Linear(d, w)
            self.signal = nn.Linear(2, k, bias=False)

    def empty(self, ref):
        b = ref.size(0)
        return State(
            ref.new_zeros((b, self.d)),
            ref.new_zeros((b, self.k, self.d)),
            torch.zeros(b, dtype=torch.long, device=ref.device),
        )

    def advance(self, joint, mask, state=None):
        """Right-padded one-second observations; each lane belongs to one video."""
        state = self.empty(joint) if state is None else state
        live = mask.any(-1)
        n = live.sum(1)
        zero = joint.new_zeros(())
        if not joint.size(1):
            return state, zero, zero
        feats = F.silu(self.reduce(torch.cat([joint, mask.float()], -1)))
        count = state.count + n
        if self.level == 1:
            mean = (
                state.hidden * state.count[:, None] + (feats * live[:, :, None]).sum(1)
            ) / count.clamp_min(1)[:, None]
            return State(mean, state.slots, count), zero, zero
        h, _ = self.gru(feats, state.hidden.unsqueeze(0).contiguous())
        b = torch.arange(len(h), device=h.device)
        hidden = torch.where((n > 0)[:, None], h[b, (n - 1).clamp_min(0)], state.hidden)
        if self.level == 2:
            return State(hidden, state.slots, count), zero, zero
        logits = self.write(torch.cat([h, mask.float()], -1))
        prediction_loss = zero
        if self.level >= 4:
            # Predict s from the state at s-1. The error is only available AFTER s arrives.
            prev = torch.cat([state.hidden[:, None], h[:, :-1]], 1)
            ready = live & (
                (state.count[:, None] + torch.arange(h.size(1), device=h.device)) > 0
            )
            residual = unit(self.forecast(prev)) - joint.detach()
            error = residual.square().mean(-1)
            prediction_loss = (error * ready).sum() / ready.sum().clamp_min(1)
            surprise = (
                torch.stack([error.detach().clamp(0, 4), ready.float()], -1)
                * ready[:, :, None]
            )
            logits = logits + self.signal(surprise)
        slots = scan(state.slots, h, logits, live)
        rate = (logits.sigmoid() * live[:, :, None]).sum() / (
            n.sum() * self.k
        ).clamp_min(1)
        return State(hidden, slots, count), prediction_loss, rate

    def read(self, current, state, route=None):
        q = self.query(current[:, -1:])
        valid = getattr(state, "used", None)
        if self.level >= 3:
            values = unit(state.slots)
            if (
                route is not None
                and route["recall"] is not None
                and not route["full_slots"]
            ):
                retrieved, weights, n, width = sparse_read(
                    self, q, values, route["recall"], valid
                )
                route.update(slot_count=n, padded_slots=width)
            else:
                pad = None if valid is None else ~valid
                if pad is not None:
                    pad[:, 0] &= valid.any(1)
                retrieved, weights = self.attend(
                    q,
                    values + self.identity,
                    values,
                    need_weights=True,
                    key_padding_mask=pad,
                )
        else:
            retrieved = state.hidden[:, None]
            weights = q.new_ones((len(q), 1, 1))
        active = ((state.count > 0) if valid is None else valid.any(1))[:, None, None]
        gate_logit = self.gate(torch.cat([q, retrieved], -1))
        if route is not None and route["recall"] is not None:
            gate_logit = gate_logit + (route["recall"][:, None, None] - 0.5)
        gate = 0.5 * gate_logit.sigmoid() * active
        delta = unit(self.project(retrieved)) * gate
        result = torch.cat([current[:, :-1], current[:, -1:] + delta], 1)
        return result, {
            "read": (weights[:, 0] * active[:, 0]).detach(),
            "gate": gate.flatten().detach(),
            "slots": state.slots.detach(),
            "length": state.count.detach(),
        }


class World(HistoryNet):
    def __init__(self, mode, front="all", anchor=None, *, small=False):
        if mode not in ALL_MODES:
            raise ValueError("unknown memory experiment")
        super().__init__(front, anchor, small=small)
        self.mode = mode
        self.level = MODES.index(mode) if mode in MODES else 5
        # Load the same H4 anchor before pruning. Slicing consumes no randomness.
        self.reader_mode = "d4" if mode == "g0" else mode
        self.dynamic = self.reader_mode in DYNAMIC[1:]
        if mode == "g0":
            self.predictor.explicit_interactions = False
            self.predictor.private_horizon = None
            self.subsets = nn.Parameter(self.subsets[:, :3].detach().clone())
        self._decision = None
        self._policy = "auto"
        self._pending = None
        if self.level:
            # Keep the old random stream (including dropout) identical across arms.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(22809)
                self.predictor.long_term = SharedMemory(
                    self.level, self.position.size(-1), 32 if small else 256
                )
        if self.dynamic:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(22810)
                self.predictor.reader = Reader(
                    self.reader_mode, self.position.size(-1), self.predictor.long_term.d
                )
        if self.counts()["trainable"] > BUDGET:
            raise ValueError("trainable budget exceeded")

    def advance(self, past, state=None, drop=None):
        if not self.level:
            raise ValueError("m0 has no persistent state")
        mask = past.live.clone()
        if drop is not None:
            mask[:, :, drop] = False
        # Use precisely the EMA coordinates of the shared target, never a future y.
        with torch.autocast(past.video.device.type, enabled=False):
            joint = (
                self.observed((*past[:3], mask), True)
                if mask.shape[1]
                else past.video.new_zeros((len(mask), 0, self.position.size(-1)))
            )
            return self.predictor.long_term.advance(joint.float(), mask, state)

    def encode(self, x, drop=None):
        if not self.dynamic or self._policy == "identity":
            return super().encode(x, drop)
        state = (
            self._pending[0]
            if self._pending is not None
            else self.predictor.long_term.empty(x[0])
        )
        result, self._decision = encode_recent(self, x, drop, state, self._policy)
        return result

    def temporal_memory(self, h):
        if self._pending is not None:
            state, stats = self._pending
            with torch.autocast(h.device.type, enabled=False):
                h, details = self.predictor.long_term.read(
                    h.float(), state, self._decision
                )
            stats.update(details)
        return super().temporal_memory(h)

    def forward(
        self, x, drop=None, ablate=None, one_pass=False, *, state=None, policy="auto"
    ):
        if policy != "auto":
            if not self.dynamic or self.training or torch.is_grad_enabled():
                raise ValueError("attention interventions require dynamic evaluation")
            if isinstance(policy, tuple):
                if (
                    len(policy) != 3
                    or policy[0] not in range(3)
                    or type(policy[1]) is not bool
                    or not torch.is_tensor(policy[2])
                    or policy[2].shape != (len(x[0]),)
                    or policy[2].device != x[0].device
                ):
                    raise ValueError("invalid modality intervention")
            elif policy not in POLICIES:
                raise ValueError("invalid routing policy")
        if ablate == "memory" and (self.training or torch.is_grad_enabled()):
            raise ValueError("evaluation only")
        past = None
        if isinstance(x[-1], Past):
            past = x[-1]
            x = x[:-1]
        if state is not None and (
            past is not None or self.training or drop is not None or not self.level
        ):
            raise ValueError(
                "external state is for one continuous unmasked evaluation stream"
            )
        if self._pending is not None:
            raise RuntimeError("overlapping forwards")
        stats = {}
        if self.level and ablate != "memory":
            if state is None:
                if past is None:
                    raise ValueError("missing archive")
                state, loss, rate = self.advance(past, drop=drop)
                stats.update(error_loss=loss, write=rate.detach())
            self._pending = (state, stats)
        self._policy = policy
        try:
            out = super().forward(
                x, drop, None if ablate == "memory" else ablate, one_pass
            )
            out["memory"] = stats
            if self._decision is not None:
                out["attention"] = self._decision
            return out
        finally:
            self._pending = self._decision = None
            self._policy = "auto"


class Stream:
    """One chronological session. The short front end still sees exactly [t-4,t)."""

    def __init__(self, net, data):
        if not net.level:
            raise ValueError("stream requires memory")
        self.net = net
        self.data = data
        self.reset()

    def reset(self):
        self.key = None
        self.end = 0
        self.state = None
        self.gap_resets = 0

    @torch.no_grad()
    def predict(self, i):
        if self.net.training:
            raise ValueError("evaluation only")
        archive = self.data.archive
        k, _, end = archive.bounds(i, 0)
        dev = self.net.position.device
        if self.key is not None and (k != self.key or end <= self.end):
            raise ValueError(
                "reset before a different video or a non-increasing timestamp"
            )
        # A missing (unregistered) AV block invalidates everything before that gap.
        # Never skip over it with a stale GRU. A registered but damaged block raises.
        start = archive.start(k, end, end - self.end)
        gap = start > self.end
        state = None if gap else self.state
        # No overlap with the last four seconds; no repeated writes on sliding windows.
        for a in range(start, end, 32):
            block = batch_past([archive.interval(k, a, min(end, a + 32))], dev)
            state, _, _ = self.net.advance(block, state)
        if state is None:
            state = self.net.predictor.long_term.empty(self.net.position)
        result = self.net(self.data.recent(i, dev), state=state)
        self.gap_resets += int(gap)
        self.key, self.end, self.state = k, end, state
        return result

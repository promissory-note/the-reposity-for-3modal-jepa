"""Only observed history is passed to the predictor. No target-conditioned feedback."""

from copy import deepcopy
from dataclasses import replace
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from v20.common import BUDGET
from v20.world import Plan, unit, pair, average
from v22.model import ForecastCore
from v22.predictors import TransformerForecast, _persistence

CAP = dict(
    heads=16,
    ff=2688,
    enc_layers=2,
    dec_layers=4,
    private_layers=6,
    private_per_modality=True,
    dropout=0.1,
)


class Structured(TransformerForecast):
    def __init__(self, w, kw, cfg):
        super().__init__(w=w, **kw)
        self.cfg = cfg
        self.explicit_interactions = True
        del self.norm
        self.temporal = nn.ModuleList(
            [self.encoder, deepcopy(self.encoder), deepcopy(self.encoder)]
        )
        del self.encoder
        self.bank = nn.Parameter(torch.randn(1, cfg["slots"], w) * 0.02)
        self.mix = nn.MultiheadAttention(w, kw["heads"], batch_first=True)
        if cfg["liquid"]:
            # Diagonal continuous-time leaky cell. State reset for every window.
            self.speed = nn.Parameter(torch.zeros(w))
            self.slope = nn.Parameter(torch.zeros(w))
            self.gate = nn.Parameter(torch.tensor(0.05))

    def block(self, fn, *args):
        if self.training and args[0].is_cuda and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, h, z, mask, ablate=None, one_pass=False):
        if ablate == "predictor":
            return _persistence(h, z, mask)
        b, t, w = h.shape
        mem = []
        for i, encoder in enumerate(self.temporal):
            live = mask[:, :, i]
            safe = live.clone()
            safe[:, 0] |= ~live.any(1)
            x = (
                z[i].float() * live.unsqueeze(-1)
                + self.hist_time
                + self.mod_emb.weight[i]
            )
            y = self.block(
                lambda a, m, enc=encoder: enc(a, src_key_padding_mask=~m), x, safe
            )
            mem.append(y * live.unsqueeze(-1))
        keys = torch.cat(mem, 1)
        valid = mask.transpose(1, 2).reshape(b, -1).clone()
        valid[:, 0] |= ~valid.any(1)
        fusion = self.mix(
            self.bank.expand(b, -1, -1),
            keys,
            keys,
            key_padding_mask=~valid,
            need_weights=False,
        )[0]
        if ablate == "bank":
            fusion = torch.zeros_like(fusion)
        free = torch.zeros((b, self.bank.size(1)), dtype=torch.bool, device=h.device)
        bank_mask = torch.cat([~valid, free], 1)
        memory = torch.cat([keys, fusion], 1)
        past = h[:, -1:]
        if self.cfg["liquid"]:
            state = torch.zeros_like(past)
            for x in h.split(1, dim=1):
                alpha = -torch.expm1(
                    -0.25 * torch.nn.functional.softplus(self.speed + self.slope * x)
                )
                state = state + alpha * (x - state)
            past = past + self.gate.tanh() * state
        base = self.future_query + self.future_time + past
        if getattr(self, "query_context", None) is not None:
            base = self.query_context(base)
        causal = (
            torch.ones(
                self.future, self.future, dtype=torch.bool, device=h.device
            ).triu(1)
            if self.cfg["causal"]
            else None
        )

        def decode(block, query, memory, pad):
            return self.block(
                lambda x, y, m: block(x, y, tgt_mask=causal, memory_key_padding_mask=m),
                query,
                memory,
                pad,
            )

        q = unit(
            base + self.query_scale * decode(self.decoder, base, memory, bank_mask)
        )
        if self.cfg["refine"] and not one_pass:
            # One tied residual correction. No access to y.
            q = unit(
                q + 0.5 * self.query_scale * decode(self.decoder, q, memory, bank_mask)
            )

        local = []
        if self.explicit_interactions:
            gain = 1 + 0.25 * self.private_horizon.tanh().repeat(1, w // 64)
        for i, block in enumerate(self.private_decoders):
            u = unit(average(z[i], mask[:, :, i]))[:, None].expand_as(q)
            if self.explicit_interactions:
                v = unit(q + u + 0.35 * gain * unit(pair(q, u, 2)))
            else:
                v = unit(q + u)
            pad = torch.cat([~mask[:, :, i], free], 1)
            d = decode(
                block, v + self.private_emb[i], torch.cat([mem[i], fusion], 1), pad
            )
            local.append(unit(v + self.private_scale * d))
        return q, local


class Lab(ForecastCore):
    def __init__(self, cfg, small=False):
        if cfg["white"] and cfg["unlock"] != "none":
            raise ValueError("frozen whitening statistics require frozen streams")
        if cfg["white"] and not cfg["structured"]:
            raise ValueError("whiten only predictor input")
        plan = Plan()
        kw = CAP.copy()
        if cfg["structured"]:
            kw.update(ff=2624, private_layers=5)
        if small:
            kw.update(
                heads=4,
                ff=128,
                private_layers=1,
                enc_layers=1,
                dec_layers=1,
                dropout=0.0,
            )
        super().__init__("demo" if small else "full", plan, predictor_kwargs=kw)
        # V20 depth refers to discarded stacks. Only loops controls one-pass evaluation.
        if cfg["refine"]:
            self.plan = replace(plan, depth=4, loops=2)
        self.cfg = cfg
        width = self.position.size(-1)
        if cfg["structured"]:
            del self.predictor
            self.predictor = Structured(width, kw, cfg)
        if cfg["white"]:
            self.register_buffer("mu", torch.zeros(3, width // 32, 32))
            self.register_buffer("matrix", torch.zeros(3, width // 32, 32, 32))
        self.requires_grad_(False)
        self.predictor.requires_grad_(True)
        self.out.requires_grad_(True)
        if cfg["unlock"] in ("fusion", "all"):
            for mod in (self.adapters, self.fusion, self.edge, self.status):
                mod.requires_grad_(True)
            self.position.requires_grad_(True)
            self.subsets.requires_grad_(True)
            if cfg["unlock"] == "all":
                self.streams.requires_grad_(True)
        self.ema.requires_grad_(False)
        if self.counts()["trainable"] > BUDGET:
            raise ValueError("parameter budget exceeded")

    def counts(self):
        return dict(
            total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            predictor=sum(p.numel() for p in self.predictor.parameters()),
        )

    def encode(self, x, drop=None):
        s, z, base, mask = super().encode(x, drop)
        # Leave fusion, EMA and the copy baseline in their original coordinates.
        if self.cfg["white"]:
            original = z
            z = list(original)
            for i in [2] if self.cfg["white"] == "text" else range(3):
                d = z[i].float().unflatten(-1, (-1, 32)) - self.mu[i]
                with torch.autocast(d.device.type, enabled=False):
                    y = torch.einsum("btgd,gde->btge", d, self.matrix[i])
                z[i] = unit(y.flatten(-2)) * mask[:, :, i, None]
            self.raw_context = [
                average(a, mask[:, :, j]).detach() for j, a in enumerate(original)
            ]
        return s, z, base, mask

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        if self.cfg["white"]:
            result["transformed"] = result["context"]
            result["context"] = self.raw_context
        return result


def initialize(net, state):
    missing, extra = net.load_state_dict(state, strict=False)
    if any(
        not k.startswith("predictor.") and k not in ("mu", "matrix") for k in missing
    ) or any(not k.startswith(("private.", "shared.")) for k in extra):
        raise ValueError((missing, extra))


@torch.no_grad()
def calibrate(net, data, device, cap=1024):
    """Shrinkage ZCA on fit history only. Whiten predictor inputs, never targets."""
    import random

    net.eval()
    ids = [i for group in data.pools["fit"].values() for i in group]
    random.Random(41).shuffle(ids)
    ids = ids[:cap]
    n = [0] * 3
    sums = torch.zeros_like(net.mu, dtype=torch.float64, device="cpu")
    gram = torch.zeros_like(net.matrix, dtype=torch.float64, device="cpu")
    for j in range(0, len(ids), 4):
        x, _ = data.batch(ids[j : j + 4], device)
        _, z, _, mask = super(Lab, net).encode(x)
        for i, a in enumerate(z):
            d = a[mask[:, :, i]].cpu().double().unflatten(-1, (-1, 32))
            n[i] += len(d)
            sums[i] += d.sum(0)
            gram[i] += torch.einsum("ngd,nge->gde", d, d)
    for i in [2] if net.cfg["white"] == "text" else range(3):
        if n[i] < 64:
            raise ValueError("insufficient fit features")
        m = sums[i] / n[i]
        cov = gram[i] / n[i] - m.unsqueeze(-1) * m.unsqueeze(-2)
        scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-5)
        vals, u = torch.linalg.eigh(
            0.9 * cov + 0.1 * scale[:, None, None] * torch.eye(32)
        )
        net.mu[i].copy_(m)
        net.matrix[i].copy_(
            (u * vals.clamp_min(1e-4).pow(-net.cfg["alpha"] / 2).unsqueeze(-2))
            @ u.transpose(-2, -1)
        )
    return n

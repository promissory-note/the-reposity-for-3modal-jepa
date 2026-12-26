"""V22 JEPA latent forecasters: causal Transformer and CTM-style iterative predictors.

Both modules consume only the observed 4-second tri-modal history produced by the
frozen V21 JEPA core and predict future unified/private latent states. No future
frame, waveform or caption is read by either predictor.
"""

from __future__ import annotations

import torch
from torch import nn

from v20.common import FUTURE_BINS, HISTORY_BINS, MODES
from v20.world import average, pair, unit


def _persistence(h, z, mask):
    """Copy/persistence baseline used when the predictor branch is ablated."""
    B, T, w = h.shape
    q = unit(h[:, -1:]).expand(-1, T, -1).clone()
    local = []
    for i in range(3):
        ok = mask[:, :, i]
        mean = (z[i] * ok[..., None]).sum(1) / ok.sum(1).clamp_min(1)[:, None]
        local.append(unit(mean)[:, None].expand(-1, T, -1).clone())
    return unit(q), [unit(v) for v in local]


class TransformerForecast(nn.Module):
    """Causal Transformer over tri-modal history tokens with future latent queries."""

    def __init__(
        self,
        w: int = 1024,
        heads: int = 8,
        ff: int = 2048,
        enc_layers: int = 2,
        dec_layers: int = 2,
        dropout: float = 0.1,
        private_per_modality: bool = False,
        private_layers: int = 1,
    ):
        super().__init__()
        if w % heads:
            raise ValueError("width must be divisible by heads")
        self.w = int(w)
        self.time = HISTORY_BINS
        self.future = FUTURE_BINS
        self.private_per_modality = bool(private_per_modality)
        self.mod_emb = nn.Embedding(4, w)  # 3 modalities + fused
        self.hist_time = nn.Parameter(torch.randn(1, self.time, w) * 0.02)
        self.future_query = nn.Parameter(torch.randn(1, self.future, w) * 0.02)
        self.future_time = nn.Parameter(torch.randn(1, self.future, w) * 0.02)
        layer = dict(
            d_model=w,
            nhead=heads,
            dim_feedforward=ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**layer), num_layers=enc_layers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**layer), num_layers=dec_layers
        )
        self.private_emb = nn.Parameter(torch.randn(3, w) * 0.02)
        self.query_scale = nn.Parameter(torch.full((), 0.1))
        self.private_scale = nn.Parameter(torch.full((), 0.1))
        self.norm = nn.LayerNorm(w)
        if self.private_per_modality:
            self.private_decoders = nn.ModuleList(
                nn.TransformerDecoder(
                    nn.TransformerDecoderLayer(**layer), num_layers=int(private_layers)
                )
                for _ in range(3)
            )
            self.private_horizon = nn.Parameter(torch.zeros(FUTURE_BINS, 64))
        else:
            self.private_decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(**layer), num_layers=1
            )

    def _tokens(self, h, z, mask):
        B, T, w = h.shape
        tokens = []
        valid = []
        for m in range(3):
            tokens.append(z[m].float() + self.mod_emb.weight[m] + self.hist_time)
            valid.append(mask[:, :, m])
        tokens.append(h.float() + self.mod_emb.weight[3] + self.hist_time)
        valid.append(mask.any(-1))
        # [B, 4, T, w] -> [B, 4*T, w]
        tok = torch.stack(tokens, dim=1).reshape(B, 4 * T, w)
        val = torch.stack(valid, dim=1).reshape(B, 4 * T)
        return tok, val

    def forward(self, h, z, mask, ablate=None, one_pass=False):
        if ablate == "predictor":
            return _persistence(h, z, mask)
        B, T, w = h.shape
        tok, val = self._tokens(h, z, mask)
        memory = self.encoder(tok, src_key_padding_mask=~val)
        base_q = self.future_query + self.future_time + h[:, -1:]
        if one_pass:
            # Diagnostic: skip transformer residuals, keep query/time persistence.
            q = unit(base_q)
        else:
            dec = self.decoder(base_q, memory, memory_key_padding_mask=~val)
            q = unit(base_q + self.query_scale * dec)
        local = []
        if one_pass:
            for i in range(3):
                local.append(q)
        elif self.private_per_modality:
            gate = 1 + 0.25 * self.private_horizon.tanh().repeat(
                1, max(1, w // 64)
            )
            for i in range(3):
                u = unit(average(z[i], mask[:, :, i]))[:, None].expand_as(q)
                p = unit(pair(q, u, 2))
                v = unit(q + u + 0.35 * gate * p)
                pq = v + self.private_emb[i]
                dp = self.private_decoders[i](
                    pq, memory, memory_key_padding_mask=~val
                )
                local.append(unit(v + self.private_scale * dp))
        else:
            for i in range(3):
                pq = q + self.private_emb[i]
                dp = self.private_decoder(pq, memory, memory_key_padding_mask=~val)
                local.append(unit(q + self.private_scale * dp))
        return q, local


class CTMForecast(nn.Module):
    """Continuous-Thought-Machine-style recurrent latent forecaster.

    A persistent thought state advances over the history tokens with several
    internal attention ticks per future bin; each completed bin is appended to a
    causal memory so later bins can condition on earlier predictions only.
    """

    def __init__(
        self,
        w: int = 1024,
        heads: int = 8,
        dropout: float = 0.1,
        thought_steps: int = 2,
        hidden: int | None = None,
    ):
        super().__init__()
        if w % heads:
            raise ValueError("width must be divisible by heads")
        hidden = int(hidden or max(256, w // 2))
        self.w = int(w)
        self.thought_steps = int(thought_steps)
        self.mod_emb = nn.Embedding(4, w)
        self.hist_time = nn.Parameter(torch.randn(1, HISTORY_BINS, w) * 0.02)
        self.future_query = nn.Parameter(torch.randn(1, FUTURE_BINS, w) * 0.02)
        self.future_time = nn.Parameter(torch.randn(1, FUTURE_BINS, w) * 0.02)
        self.attn = nn.MultiheadAttention(
            w, heads, dropout=dropout, batch_first=True
        )
        self.cell = nn.Sequential(
            nn.LayerNorm(3 * w),
            nn.Linear(3 * w, hidden),
            nn.GELU(),
            nn.Linear(hidden, w),
        )
        self.private_mlp = nn.Sequential(
            nn.LayerNorm(w),
            nn.Linear(w, hidden),
            nn.GELU(),
            nn.Linear(hidden, w),
        )
        self.private_emb = nn.Parameter(torch.randn(3, w) * 0.02)
        self.alpha = nn.Parameter(torch.full((), 0.1))
        self.private_scale = nn.Parameter(torch.full((), 0.1))
        self.norm = nn.LayerNorm(w)

    def _tokens(self, h, z, mask):
        B, T, w = h.shape
        tokens = []
        valid = []
        for m in range(3):
            tokens.append(z[m].float() + self.mod_emb.weight[m] + self.hist_time)
            valid.append(mask[:, :, m])
        tokens.append(h.float() + self.mod_emb.weight[3] + self.hist_time)
        valid.append(mask.any(-1))
        tok = torch.stack(tokens, dim=1).reshape(B, 4 * T, w)
        val = torch.stack(valid, dim=1).reshape(B, 4 * T)
        return tok, val

    def forward(self, h, z, mask, ablate=None, one_pass=False):
        if ablate == "predictor":
            return _persistence(h, z, mask)
        B, T, w = h.shape
        memory, mem_valid = self._tokens(h, z, mask)
        state = h[:, -1]
        ticks = 1 if one_pass else self.thought_steps
        out = []
        for t in range(FUTURE_BINS):
            base = self.future_query[:, t] + self.future_time[:, t] + state
            cur = base
            for _ in range(ticks):
                ctx, _ = self.attn(
                    cur.unsqueeze(1), memory, memory,
                    key_padding_mask=~mem_valid, need_weights=False,
                )
                step = self.cell(torch.cat([cur, base, ctx.squeeze(1)], -1))
                cur = cur + self.alpha * step
            q = unit(self.norm(cur))
            out.append(q)
            # Future predictions become part of the causal memory for later bins.
            memory = torch.cat([memory, q.unsqueeze(1)], dim=1)
            mem_valid = torch.cat(
                [mem_valid, torch.ones((B, 1), dtype=torch.bool, device=mem_valid.device)], dim=1
            )
            state = q
        q_seq = torch.stack(out, dim=1)
        local = []
        for i in range(3):
            delta = self.private_mlp(q_seq + self.private_emb[i])
            local.append(unit(q_seq + self.private_scale * delta))
        return q_seq, local

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v20.world import Plan
from v22.model import ForecastCore
from v22.predictors import CTMForecast, TransformerForecast


def sample(w=128, B=2, T=16):
    h = torch.randn(B, T, w)
    z = [torch.randn(B, T, w) for _ in range(3)]
    mask = torch.ones(B, T, 3, dtype=torch.bool)
    mask[:, :4, 1] = False
    return h, z, mask


def test_forecaster_shapes_and_ablation():
    for cls in (TransformerForecast, CTMForecast):
        net = cls(w=128, heads=4, dropout=0.0) if cls is TransformerForecast else cls(w=128, heads=4, dropout=0.0, thought_steps=2)
        h, z, mask = sample()
        q, local = net(h, z, mask)
        assert q.shape == (2, 16, 128)
        assert len(local) == 3 and all(v.shape == q.shape for v in local)
        assert torch.allclose(q.norm(dim=-1), torch.full_like(q.norm(dim=-1), 128 ** 0.5), atol=1e-4)
        qb, lb = net(h, z, mask, ablate="predictor")
        assert qb.shape == q.shape and len(lb) == 3
        # masked modality must yield a finite zero local stream
        mask2 = mask.clone()
        mask2[:, :, 2] = False
        q2, l2 = net(h, z, mask2)
        assert torch.isfinite(q2).all()
        assert all(torch.isfinite(v).all() for v in l2)
        loss = q.square().mean() + sum(v.square().mean() for v in local)
        loss.backward()
        grads = sum(1 for p in net.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        assert grads > 5


def test_one_pass_and_causal_future_memory():
    net = CTMForecast(w=128, heads=4, dropout=0.0, thought_steps=3)
    h, z, mask = sample()
    q_full, _ = net(h, z, mask)
    q_once, _ = net(h, z, mask, one_pass=True)
    assert not torch.allclose(q_full, q_once)
    net.eval()
    with torch.no_grad():
        q_a, _ = net(h, z, mask)
        h2 = h.clone()
        z2 = [t.clone() for t in z]
        # changing history must affect future; no future tensors are even inputs
        h2[:, -1] += 0.1
        q_b, _ = net(h2, z2, mask)
        assert not torch.allclose(q_a, q_b)
        # future bin outputs are causal w.r.t. future bins: perturb future_query/times only
        net.future_query.data[:, 5] += 0.1
        q_c, _ = net(h, z, mask)
        assert not torch.allclose(q_a[:, 5], q_c[:, 5])
        assert torch.allclose(q_a[:, :5], q_c[:, :5], atol=1e-5)


def test_forecast_core_meta_counts_under_budget():
    for method in ("transformer", "ctm"):
        with torch.device("meta"):
            net = ForecastCore("full", Plan(), method=method)
        total = sum(p.numel() for p in net.parameters())
        predictor = sum(p.numel() for p in net.predictor.parameters())
        assert 200_000_000 < total < 560_344_252
        assert predictor > 5_000_000
        assert not any(k.startswith("shared.") or k.startswith("private.") for k in net.state_dict())

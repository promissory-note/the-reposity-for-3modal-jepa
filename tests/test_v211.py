import torch
import pytest
from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel
from v21.vision import DualVisual, ensure
from v21.model import size
from v20.common import BUDGET
from v20.world import domain


def test_dual():
    torch.set_num_threads(2)
    model = DualVisual(
        DINOv3ConvNextModel(DINOv3ConvNextConfig()),
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
        1 / 255,
    )
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    x = torch.randint(256, (2, 3, 144, 256), dtype=torch.uint8)
    y = model(x)
    assert y.shape == (2, 3072) and y.isfinite().all()
    assert torch.equal(y, model(x))
    pooled = torch.randn(2, 768)
    deep = torch.randn(2, 768, 4, 8)
    mid = torch.randn(2, 384, 9, 16)

    def cells(d, m):
        return model.pack(pooled, d, m)[:, 768:].reshape(2, 4, 8, 72)

    a = cells(deep, mid)
    b = cells(deep.flip(-1), mid)
    torch.testing.assert_close(a[..., :48].flip(2), b[..., :48])
    torch.testing.assert_close(a[..., 48:], b[..., 48:])
    c = cells(deep, mid.flip(-1))
    assert not torch.equal(a[..., 48:], c[..., 48:])
    torch.testing.assert_close(a[..., :48], c[..., :48])
    assert size("full")["online"] == BUDGET and len(list(domain())) == 240


def test_refuse_fake(tmp_path):
    (tmp_path / "dinov3").mkdir()
    (tmp_path / "dinov3/model.safetensors").write_bytes(b"fake")
    with pytest.raises(ValueError):
        ensure(tmp_path, False)

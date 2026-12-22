import pytest
import torch
from torchvision.models import convnext_tiny

from v20.common import BUDGET, dump
from v20.world import domain
from v21.assets import FILES, verify
from v21.cache import Data
from v21.model import size
from v21.vision import SPEC, DualVisual, vision


def test_dual():
    torch.set_num_threads(2)
    model = DualVisual(convnext_tiny(weights=None))
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    x = torch.randint(256, (2, 3, 144, 256), dtype=torch.uint8)
    model.train()
    assert not model.training and not model.to_mid.training
    y = model(x)
    assert not y.requires_grad
    assert y[:, :768].abs().sum() > 0
    assert all(
        not torch.equal(v[0], v[1])
        for v in y[:, 768:].view(2, 32, 72).split((48, 24), -1)
    )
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


def test_no_meta_or_fallback(tmp_path):
    assert SPEC["profile"] == "A"
    assert "download.pytorch.org" in FILES["vision.pt"][0]
    assert all("dinov3" not in url for url, _ in FILES.values())
    (tmp_path / "vision.pt").write_bytes(b"not-a-model")
    with pytest.raises(ValueError, match="ConvNeXt"):
        vision(tmp_path, "cpu")
    (tmp_path / "dinov3").mkdir()
    with pytest.raises(ValueError, match="Configuration B"):
        verify(tmp_path, True)


@pytest.mark.parametrize(
    "version", ["v21-raw-stft32-qwen3-event-1", "v211-dinov3-dual-stft32-qwen3-event-1"]
)
def test_cache_isolation(tmp_path, version):
    dump(tmp_path / "index.json", {"version": version})
    with pytest.raises(ValueError, match="cache mismatch"):
        Data(tmp_path)


def test_single_forward_and_global_equivalence():
    net = convnext_tiny(weights=None).eval()
    visual = DualVisual(net)
    frames = torch.randint(256, (2, 3, 144, 256), dtype=torch.uint8)
    runs = []
    hook = net.features[5].register_forward_hook(
        lambda layer, x, y: runs.append(y.shape)
    )
    try:
        z = visual(frames)
    finally:
        hook.remove()
    assert runs == [(2, 384, 9, 16)]
    with torch.no_grad():
        norm = (frames.float() / 255 - visual.mean) / visual.std
        pooled = net.classifier[:-1](net.avgpool(net.features(norm)))
        torch.testing.assert_close(
            z[:, :768], torch.nn.functional.normalize(pooled, dim=-1) * 768**0.5
        )
    with pytest.raises(ValueError, match="RGB"):
        visual(frames.float())


def test_fixed_projection():
    from v21.vision import projection

    torch.manual_seed(1)
    x = projection(384, 24)
    torch.manual_seed(42)
    assert torch.equal(x, projection(384, 24))

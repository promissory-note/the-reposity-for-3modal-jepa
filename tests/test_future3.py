import torch
from test_v228m import Timeline

from future3 import Futures, kernel_loss, predict, signature
from future3.study import study
from v20.common import load, read
from v228m.history import Archive, Windows
from v228m.model import World


def test_signature():
    x = torch.randn(2, 16, 32)
    rotation = torch.linalg.qr(torch.randn(32, 32)).Q
    torch.testing.assert_close(signature(x), signature(x @ rotation))
    assert signature(x).shape == (2, 6)
    assert not torch.allclose(signature(x), signature(x.flip(1)))


def test_score_prefers_known_law():
    paths = torch.eye(3).reshape(1, 3, 1, 3).expand(3, -1, -1, -1)
    truth = torch.tensor([0.65, 0.25, 0.10])

    def risk(p):
        return truth @ kernel_loss(paths, p.expand(3, -1), paths[0])

    assert risk(truth) < risk(torch.ones(3) / 3) < risk(torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(
        risk(truth),
        truth @ kernel_loss(paths.flip(1), truth.flip(0).expand(3, -1), paths[0]),
    )


def test_g0_paths_and_search(tmp_path):
    raw = Timeline(tmp_path / "cache")
    data = Windows(raw, Archive(raw), 64)
    g0 = World("g0", "skip", small=True).eval().requires_grad_(False)
    x, _ = data.batch([0, 1], "cpu")
    original = g0(x)["latent"]
    result = study(g0, data, torch.device("cpu"), 3, 43, tmp_path)
    head = Futures(g0.position.size(-1)).eval()
    head.load_state_dict(load(tmp_path / "three_rel.pt"))
    out, z, p = predict(g0, head, x)
    torch.testing.assert_close(out["latent"], original, rtol=0, atol=0)
    assert z.shape == (2, 3, 16, original.size(-1))
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    assert (p > 0).all()
    assert set(result["macro"]) == {"one", "three_plain", "three_rel", "g0"}
    assert result["search_n"] == len(read(tmp_path / "search.json"))
    assert all(
        raw.rows[r["index"]]["fold"] == "search" for r in read(tmp_path / "search.json")
    )
    assert all(t.grad is None for t in g0.parameters())


def test_full_width_and_no_target_gradients():
    from future3.study import change

    head = Futures()
    assert sum(p.numel() for p in head.parameters()) == 50003
    h, q, y = [torch.randn(2, 16, 1024, requires_grad=True) for _ in range(3)]
    paths, p = head(h, q)
    assert paths.shape == (2, 3, 16, 1024)
    assert change(paths).shape == (2, 3)
    kernel_loss(paths, p, y).mean().backward()
    assert all(t.grad is None for t in (h, q, y))
    for layer in (head.gate, head.coeff, head.basis):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0

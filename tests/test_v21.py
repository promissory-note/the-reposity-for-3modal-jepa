"""No downloads. The actual pinned models are separately exercised by v21.assets."""

import json
from types import SimpleNamespace

import pytest
import torch

from v20.common import BUDGET, seed
from v20.world import Plan, domain
from v21.assets import physical, verify
from v21.cache import DIMS, Data
from v21.language import Speaker
from v21.model import Core, bridge, objective, size
from v21.scoring import composite
from v21.speak import pairs
from v21.train import fit


@pytest.fixture(autouse=True)
def seeded():
    torch.set_num_threads(1)
    seed(123)


def example(n=2, bins=16):
    return (
        *[torch.randn(n, bins, d) for d in DIMS],
        torch.ones(n, bins, 3, dtype=torch.bool),
    )


def test_budget():
    assert size("full")["online"] == BUDGET
    assert size("full", Plan(depth=4))["online"] < BUDGET
    assert len(list(domain())) == 240
    assert size("pilot")["output"] == sum(
        p.numel() for p in bridge("pilot").parameters()
    )


def test_asset_guard(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify(tmp_path)
    (tmp_path / "vision.pt").write_bytes(b"other")
    with pytest.raises(ValueError):
        verify(tmp_path, True)


def test_audio_boundary():
    a = torch.randn(2, 16000)
    y = physical(a)
    assert y.shape == (2, 4, 32)
    a[0, 4000:] = 100
    assert torch.equal(physical(a)[:, 0], y[:, 0])
    assert not torch.equal(physical(a)[0, 1:], y[0, 1:])
    assert torch.isfinite(physical(torch.zeros_like(a))).all()


@pytest.mark.parametrize("stage", ["input", "warm", "world"])
def test_gradients(stage):
    net = Core("demo").stage(stage)
    x, y = example(), example(bins=4)
    loss, _ = objective(net, x, y, 1, stage)
    loss.backward()
    assert all(p.grad is None for p in net.ema.parameters())
    assert (net.input_head[1].weight.grad is not None) == (stage != "world")
    assert (net.out[0].weight.grad is not None) == (stage != "input")
    assert all(
        torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
    )
    if stage == "world":
        assert net.adapters.layers[1][0].gain.grad.abs().item() > 0


def test_causal_teacher_and_raw():
    net = Core("demo", Plan(depth=4, loops=2)).eval()
    x, y = example(), example(bins=4)
    with torch.no_grad():
        a = net(x)
        teacher = net.observed(y)
        y[2].mul_(-1)
        assert torch.equal(teacher, net.observed(y))
        assert torch.equal(a["latent"], net(x)["latent"])
        assert a["world_state"].shape == (2, 16, 64)
        assert a["latent"].shape == (2, 4, 64)
        assert torch.allclose(a["first"], net(x, one_pass=True)["latent"])
        assert not torch.equal(a["first"], a["latent"])
        before = net(x, drop=2)
        x[2].zero_()
        assert torch.equal(before["latent"], net(x, drop=2)["latent"])
        assert net.residuals(a, y)["features"][1].shape == (2, 4, 800)


class Tokenizer:
    eos_token_id = 1

    def apply_chat_template(self, *args, **kwargs):
        return [2, 3]

    def encode(self, *args, **kwargs):
        return [4, 5]


class TinyLM(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(10, 1024)
        self.out = torch.nn.Linear(1024, 10)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, logits_to_keep, use_cache):
        assert not use_cache
        self.last = inputs_embeds.detach()
        return SimpleNamespace(
            logits=self.out(inputs_embeds.cumsum(1)[:, -logits_to_keep:])
        )


def test_output_teacher_forcing():
    sp = Speaker(bridge("demo"), Tokenizer(), TinyLM())
    z = torch.randn(1, 4, 64)
    sp.ce(z, "demo").backward()
    assert sp.head[1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in sp.lm.parameters())
    assert torch.equal(sp.lm.last[:, 4:6], sp.task)
    assert torch.equal(sp.lm.last[:, 6:], sp.emb(torch.tensor([[4, 5]])))
    sp.ce(z, "demo", blank=True)
    assert not sp.lm.last[:, :4].any()


class Fixture:
    key = "demo"
    rows = [dict(past_ids=[0]) for _ in range(2)]
    pairs = [(0, 1)]

    def __init__(self):
        self.x, self.y = example(), example(bins=4)

    def batch(self, *args):
        return self.x, self.y

    def schedule(self, *args):
        for _ in range(args[1]):
            yield (0, 1)


def test_teacher_table():
    net = Core("demo").eval()
    d = Fixture()
    r = pairs(net, d, [0, 1], "cpu")
    d.y[2].zero_()
    r2 = pairs(net, d, [0, 1], "cpu")
    for i in r:
        for k in ("teacher", "pred"):
            assert torch.equal(r[i][k], r2[i][k])


def test_resume(tmp_path):
    a = SimpleNamespace(
        key="test",
        seed=42,
        out=tmp_path,
        profile="demo",
        device=torch.device("cpu"),
        preflight=False,
        save_every=1,
        lr=0.00006,
    )
    d = Fixture()
    normal = fit(a, d, "one", "warm", 2, assess=False)

    def fail(*args):
        yield (0, 1)
        raise InterruptedError

    d.schedule = fail
    with pytest.raises(InterruptedError):
        fit(a, d, "two", "warm", 2, assess=False)
    del d.schedule
    r = fit(a, d, "two", "warm", 2, assess=False)
    assert r["stream"] == normal["stream"]
    two = torch.load(tmp_path / "two/model.pt", weights_only=True)
    for k, v in torch.load(tmp_path / "one/model.pt", weights_only=True).items():
        assert torch.equal(v, two[k])
    assert len((tmp_path / "two/steps.jsonl").read_text().splitlines()) == 2


def test_no_cache_reuse(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps({"version": "v20"}))
    with pytest.raises(ValueError):
        Data(tmp_path)


def test_weights():
    assert composite({"input_score": 0, "score": 1}, {"output_score": 0}, 0) == 0.65
    with pytest.raises(ValueError):
        composite({}, {}, 2)


def test_prefix_margin():
    from v21.speak import paired_loss

    good = torch.tensor(1.0, requires_grad=True)
    invalid = torch.tensor(0.9, requires_grad=True)
    loss = paired_loss(good, invalid)
    loss.backward()
    assert invalid.grad < 0 and good.grad > 1
    assert paired_loss(good, torch.tensor(2.0)) == good

import torch
import pytest
from lab22.config import NAMES, config
from lab22.model import Lab, calibrate, initialize
from lab22.loss import objective, geometry
from lab22.diagnostics import gradients, diagnose
from lab22.run import make_opt, train, counts
from lab22.search import propose, select
from v20.world import Plan
from v21.model import Core
from v21.assets import DIMS
from v22.objective import grouped_loss


class Fake:
    key = "fake"
    rows = [dict(video_id=str(i // 4) + "_0", past_ids=[0]) for i in range(12)]
    pools = {"fit": {"a": list(range(8))}}

    def schedule(self, seed, n):
        for i in range(n):
            yield (i % 4, i % 4 + 4)

    def evaluation(self, fold, cap):
        return list(range(8, 12))

    def time(self, i):
        return i * 6

    def batch(self, ids, dev):
        g = torch.Generator().manual_seed(sum(ids) + 8)

        def side():
            mask = torch.ones(len(ids), 16, 3, dtype=torch.bool)
            return (*(torch.randn(len(ids), 16, d, generator=g) for d in DIMS), mask)

        return side(), side()


@pytest.mark.parametrize("name", NAMES)
def test_grad(name):
    cfg = config(name)
    net = Lab(cfg, small=True)
    initialize(net, Core("demo", Plan()).state_dict())
    data = Fake()
    if cfg["white"]:
        calibrate(net, data, "cpu")
    x, y = data.batch([1, 2], "cpu")
    x[3][0, :, 2] = False
    total, terms, _ = objective(net, x, y, 1, torch.randn(9, 64), False)
    assert torch.isfinite(total)
    total.backward()
    g = gradients(net)
    assert g["predictor"] > 0 and g["out"] > 0
    assert terms["spread"].requires_grad == (cfg["unlock"] != "none")
    assert ("streams" in g) == (cfg["unlock"] == "all")
    assert ("fusion" in g) == (cfg["unlock"] != "none")
    assert all(p.grad is None for p in net.ema.parameters())
    net.eval()
    with torch.no_grad():
        result = net(x)
        other = net(x, one_pass=True)
        if cfg["refine"]:
            assert not torch.allclose(result["latent"], other["latent"])
        if cfg["causal"]:
            net.predictor.future_query[:, 7] += 1
            after = net(x)
            for a, b in zip(result["pred"], after["pred"]):
                torch.testing.assert_close(a[:, :7], b[:, :7], atol=1e-5, rtol=1e-5)


def test_control_loss():
    net = Lab(config("v22.1"), small=True).eval()
    x, y = Fake().batch([0, 1], "cpu")
    torch.testing.assert_close(
        grouped_loss(net, x, y, 1)[0], objective(net, x, y, 1, None, False)[0]
    )


def test_train(tmp_path):
    net = Lab(config("v22.6"), small=True)
    dev = torch.device("cpu")
    old = next(net.ema.parameters()).clone()
    train(net, Fake(), dev, make_opt(net, 0.0001, dev), 2, 42, 0.0001, 2, tmp_path)
    assert not torch.equal(old, next(net.ema.parameters()))
    m = diagnose(net, Fake(), "search", 512, dev)
    assert "5.future" in m["spectra"] and "bank_mse_gain" in m
    with pytest.raises(ValueError):
        select([dict(name="v22.1", search=dict(fold="guard"))])


def test_variance_gradient():
    q = (0.01 * torch.randn(2, 16, 64)).requires_grad_()
    var, cov, h = geometry(q, torch.randn(10, 64) * 0.01)
    (var + cov).backward()
    assert not h.requires_grad and q.grad.norm() > 0


def test_meta():
    c = counts()
    assert c["v22.1"]["trainable"] == 330557218
    assert 550000000 < c["v22.6"]["trainable"] <= 560344252


def test_small_qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from lab22.bridge import Bridge, attach, history, Speaker

    cfg = dict(hidden=64, heads=4, tokens=4, mlp=96, lora=4, layers=1)
    head = Bridge(cfg)
    lm = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=96,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=32,
            tie_word_embeddings=True,
        )
    )

    class Tok:
        eos_token_id = 1

        def apply_chat_template(self, *args, **kw):
            return [2, 3]

        def encode(self, *args, **kw):
            return [5, 6]

    sp = Speaker(head, Tok(), lm)
    attach(lm, cfg)
    z = torch.randn(1, 35, 64)
    loss = sp.ce(z, "test")
    loss.backward()
    assert head.gate.grad.abs() > 0
    assert lm.model.layers[-1].self_attn.v_proj.up.weight.grad.abs().sum() > 0
    assert lm.get_input_embeddings().weight.grad is None
    assert not torch.equal(sp.prefix(z), sp.prefix(history(z)))
    assert torch.isfinite(sp.ce(z, "test", blank=True))


def test_search_surrogate():
    from lab22.search import select

    rows = []
    for _ in range(9):
        k = propose(rows, 42)
        assert k not in [r["name"] for r in rows]
        metric = dict(mse=0.2, delta=0.6, pair=0.6)
        m = dict(
            fold="search",
            target="fixed",
            score=0.5 + 0.01 * len(rows),
            audio=metric,
            video=metric,
            effect={},
            gain={},
            text=0.55,
            drops=dict(audio=0.001, video=0.002, text=0.003),
            ranks=dict(audio=5, video=6, text=7),
        )
        rows.append(dict(name=k, search=m, contract=1, stream=2, peak=4))
    assert select(rows) == rows[-1]["name"]
    rows[1]["stream"] = None
    with pytest.raises(ValueError):
        select(rows)


def test_white_targets_and_copy():
    base = Lab(config("v22.2"), small=True).eval()
    other = Lab(config("v22.4"), small=True)
    other.load_state_dict(base.state_dict(), strict=False)
    data = Fake()
    calibrate(other, data, "cpu")
    x, y = data.batch([1, 2], "cpu")
    with torch.no_grad():
        a, b = base(x), other(x)
        for k in ("base", "context"):
            for u, v in zip(a[k], b[k]):
                torch.testing.assert_close(u, v)
        torch.testing.assert_close(base.observed(y), other.observed(y))
        assert not torch.equal(b["transformed"][0], a["context"][0])


def test_screen_and_archive(tmp_path, monkeypatch):
    from lab22 import run
    from v20.common import save, sha, dump, read
    from dataclasses import asdict
    from types import SimpleNamespace
    import zipfile

    anchor = tmp_path / "model.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    dump(
        tmp_path / "result.json",
        dict(sha=sha(anchor), profile="full", cache="fake", plan=asdict(Plan())),
    )
    monkeypatch.setattr(run, "Lab", lambda cfg: Lab(cfg, small=True))
    monkeypatch.setattr(run, "Data", lambda p: Fake())
    monkeypatch.setattr(run, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(run, "room", lambda p, n: None)
    out = tmp_path / "screen"
    a = SimpleNamespace(
        cache=tmp_path / "cache",
        out=out,
        anchor=anchor,
        mode="screen",
        steps=2,
        lr=6e-5,
        seed=43,
        cap=512,
        trials=2,
        accum=1,
    )
    run.run(a)
    summary = read(out / "summary.json")
    verify_rows = summary["rows"]
    assert len(verify_rows) == 2
    assert len(set(r["stream"] for r in verify_rows)) == 1
    assert "guard" not in summary
    with zipfile.ZipFile(tmp_path / "screen-metrics.zip") as z:
        assert "REPORT.md" in z.namelist()
        assert all(not p.endswith(".pt") for p in z.namelist())
    with pytest.raises(FileExistsError):
        run.run(a)


def test_action_and_retrieval():
    from lab22.bridge import action_probe, retrieve
    from types import SimpleNamespace

    data = SimpleNamespace(rows=[dict(id=str(i)) for i in range(4)])
    labels = {str(i): dict(verb=i % 2, noun=i % 2, action=i % 2) for i in range(4)}
    z = {i: torch.eye(2)[i % 2] for i in range(4)}
    rows = {i: z[i].repeat(1, 35, 1) for i in range(4)}
    scores = action_probe(rows, data, [0, 1], [2, 3], labels, "cpu")
    assert scores["action"]["predicted"] == 1
    assert retrieve(rows, z, [0, 1], [2, 3], "cpu")["history"] == 1

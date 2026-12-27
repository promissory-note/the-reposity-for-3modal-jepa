"""CPU-only synthetic tests use the genuine score, training and JEPA model wrappers."""

import zipfile
from types import SimpleNamespace

import pytest
import torch
from test_v227 import Fixture
from torch import nn

from v20.common import BUDGET, MODES, dump, read, save, seed, sha
from v20.world import Plan
from v21.model import Core
from v227.model import Experiment
from v228 import cache, features, probes, run
from v228.evaluation import mismatch, replace_text, score
from v228.model import HistoryNet, TokenPool


def test_budget():
    counts = run.counts()
    assert counts["control"]["trainable"] == 554853631
    assert counts["all"]["trainable"] == 556302739
    assert max(v["trainable"] for v in counts.values()) <= BUDGET


def test_vision_channels():
    net = SimpleNamespace(
        mean=torch.zeros(3, 1, 1),
        std=torch.ones(3, 1, 1),
        to_mid=nn.Sequential(
            nn.Conv2d(3, 192, 8, 8),
            nn.Identity(),
            nn.Identity(),
            nn.Identity(),
            nn.Conv2d(192, 384, 2, 2),
        ),
        to_deep=nn.Conv2d(384, 768, 2, 2),
    )
    with torch.no_grad():
        result = features.visual(net)(
            torch.randint(256, (3, 3, 144, 256), dtype=torch.uint8)
        )
    assert result.shape == (3, features.WIDTHS[0])
    for stage in result.reshape(3, 32, -1).split(features.CHANNELS, 2):
        assert not torch.equal(stage[0], stage[1])


def test_acoustic():
    x = torch.zeros(2, 16000)
    x[0, 20] = 0.95
    x[1, 3600] = 0.95
    y = features.acoustic(x)
    assert y.shape == (2, 4, 96) and torch.isfinite(y).all()
    assert y[:, 1:].abs().max() == 0
    assert not torch.equal(y[0, 0, -16:], y[1, 0, -16:])


def test_padding_and_all_mask():
    states = [torch.randn(2, 22, 1024) for _ in range(5)]
    live = torch.ones(2, 22, dtype=torch.bool)
    live[1, :20] = False
    vec = features.tokenize_states(states, live)
    for s in states:
        s[1, :20] = 100.0
    assert torch.equal(features.tokenize_states(states, live), vec)
    pool = TokenPool(64)
    z = pool(vec)
    assert pool(0 * vec).abs().max() == 0
    torch.testing.assert_close(pool(vec * 2), z)
    z.square().mean().backward()
    for p in (pool.query.weight, pool.layer_logits, pool.position):
        assert p.grad.norm() > 0


class Demo(Fixture):
    def __init__(self, root):
        super().__init__()
        self.root = root
        self.events = {}
        captions = {}
        for i, row in enumerate(self.rows):
            k = row["video_id"]
            t = self.time(i)
            row.update(
                id=k + "_" + str(t), past_ids=[i % 4 * 2], onset_ids=[i % 4 * 2 + 1]
            )
            self.events.setdefault(k, []).extend([[t - 2, t - 1], [t + 1, t + 2]])
            captions.setdefault(k, []).extend(
                [
                    "cut onion" if i % 2 else "wash spoon",
                    "pour milk" if i % 2 else "open jar",
                ]
            )
        dump(root / "captions.json", captions)
        self.caption_sha = sha(root / "captions.json")

    def time(self, i):
        return i % 4 * 9 + 5

    def sample(self, i, history_only=False):
        x, y = super().sample(i)
        x[3][:, 2] = False
        x[3][11, 2] = True
        x[2][~x[3][:, 2]] = 0
        return x if history_only else (x, y)


@pytest.fixture()
def data(tmp_path):
    return Demo(tmp_path / "cache")


def build_fake(data, root, blocks, monkeypatch):
    media = root.parent / "video"
    media.touch()
    files = {
        k: {"file": str(media), "bytes": 0, "mtime_ns": media.stat().st_mtime_ns}
        for k in data.events
    }

    def encoding(fn, m, d, start, end, batch):
        gen = torch.Generator().manual_seed(start)
        if m == "text":
            return features.tokenize_states(
                [torch.randn(end - start, 4, 1024, generator=gen) for _ in range(3)],
                torch.ones(end - start, 4, dtype=torch.bool),
            )
        return torch.randn(
            end - start, 4, features.WIDTHS[MODES.index(m)], generator=gen
        )

    monkeypatch.setattr(cache, "validate_inputs", lambda *args: files)
    monkeypatch.setattr(cache, "encode", encoding)
    monkeypatch.setattr(cache, "video_encoder", lambda *a: None)
    monkeypatch.setattr(cache, "caption_encoder", lambda *a: None)
    cache.build(
        data,
        blocks,
        root.parent / "audit",
        root.parent / "assets",
        root,
        torch.device("cpu"),
    )


@pytest.fixture()
def side(data, tmp_path, monkeypatch):
    blocks = cache.plan(data, range(16))
    root = tmp_path / "side"
    build_fake(data, root, blocks, monkeypatch)
    return cache.SideData(data, blocks, root, MODES)


def test_cache_intervals_and_hashes(data, side):
    subset = cache.plan(data, [0])
    assert subset["text", "P0_01", 0] == [0]
    assert subset["video", "P0_01", 0] == [1, 2, 3, 4]
    assert subset["audio", "P0_01", 0] == [1, 2, 3, 4]
    x, y = side.batch([0, 1], "cpu")
    base, gold = data.batch([0, 1], "cpu")
    assert all(torch.equal(a, b) for a, b in zip(x[:4], base, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(y, gold, strict=True))
    assert torch.equal(x[6].abs().sum(-1) > 0, x[3][:, :, 2])
    with pytest.raises(ValueError):
        cache.SideData(data, subset, side.root, MODES)
    view = cache.SideData(data, side.blocks, side.root, MODES)
    (side.root / "audio/P0_01/00000000.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupted"):
        view.batch([0], "cpu")
    data.rows[0]["fold"] = "guard"
    with pytest.raises(ValueError):
        cache.plan(data, [0])


def test_causal_carry_and_coincident(data):
    row = data.rows[0]
    row.update(past_ids=[], carry_id=0)
    assert list(cache.completed(data, 0)) == [(0, 15)]
    row["carry_id"] = 1
    with pytest.raises(ValueError):
        cache.plan(data, [0])
    row.update(past_ids=[0, 1], carry_id=None)
    with pytest.raises(ValueError):
        cache.plan(data, [0])
    data.events[row["video_id"]][1] = [3.2, 4]
    assert list(cache.completed(data, 0)) == [(0, 11), (1, 11)]


@torch.no_grad()
def test_no_input_leak(side):
    x, _ = side.batch([0, 1], "cpu")
    seed(55)
    net = HistoryNet("all", small=True).eval()
    seed(55)
    plain = Experiment("v22.6", "control", small=True).eval()
    seed(55)
    control = HistoryNet("control", small=True).eval()
    assert torch.equal(control(x[:4])["latent"], plain(x[:4])["latent"])
    out = net(x)
    assert all(
        torch.equal(a, b)
        for a, b in zip(out["base"], plain(x[:4])["base"], strict=True)
    )
    for m in range(3):
        changed = list(x)
        changed[m] = torch.randn_like(x[m])
        changed[m + 4] = torch.zeros_like(x[m + 4])
        a, b = net(x, drop=m), net(changed, drop=m)
        assert torch.equal(a["latent"], b["latent"])
        assert not a["base"][m].any()
        assert not torch.equal(out["latent"], net(changed)["latent"])
    changed = list(x)
    changed[6] = x[6].clone()
    changed[6][~x[3][:, :, 2]] = 3
    assert torch.equal(net(changed)["latent"], out["latent"])
    with pytest.raises(ValueError):
        net(x[:4])


def test_score_and_mismatch(side, data):
    net = HistoryNet("all", small=True).eval()
    m = score(net, side, torch.device("cpu"), 512)
    assert m["wrong_history_mse"] is not None
    assert (
        m["target"]
        == score(HistoryNet("control", small=True), data, torch.device("cpu"), 512)[
            "target"
        ]
    )
    z = mismatch(net, side, torch.device("cpu"), 512)
    assert len(z["permutation_means"]) == 3
    x, _ = side.batch([0, 1], "cpu")
    changed = replace_text(x, [{m: x[m][i, 11:12] for m in (2, 6)} for i in (1, 0)])
    assert torch.equal(changed[6][0, 11], x[6][1, 11]) and changed[3] is x[3]


def test_probes_no_label_leak(data, tmp_path):
    groups = probes.split(data, 8, 512)
    assert not probes.people(data, groups[0]) & probes.people(data, groups[1])
    a = probes.classification(["x", "x", "y", "y", "novel", "novel"], 4)
    assert a[1] == 2 and a[0][-1] == -1
    x = torch.eye(2).repeat(6, 1)
    y = x.argmax(1)
    assert probes.ridge(x, 8, y, 2, ["a", "a", "b", "b"])["accuracy"] == 1
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "id,noun\n"
        + "".join(r["id"] + "," + str(i % 2) + "\n" for i, r in enumerate(data.rows))
    )
    annotations = probes.labels(data, labels)
    assert probes.targets(data, 0, *annotations)["noun"] == "0"
    net = HistoryNet("control", small=True)
    r = probes.probe(net, data, groups, torch.device("cpu"), annotations)
    assert "video/history" in r["noun"]["stages"]
    assert "joint/forecast" in r["future_first_word"]["stages"]
    assert "audio/raw" in r["level"]["stages"]
    assert not any(p.grad is not None for p in net.parameters())
    data.rows[8]["video_id"] = data.rows[0]["video_id"]
    with pytest.raises(ValueError):
        probes.split(data, 8, 512)


def test_study(side, data, monkeypatch, tmp_path):
    dev = torch.device("cpu")
    anchor = tmp_path / "anchor/model.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    for k, v in {
        "preflight": lambda p: data,
        "device": lambda: dev,
        "verify_anchor": lambda p: None,
        "HistoryNet": lambda *a: HistoryNet(*a, small=True),
    }.items():
        monkeypatch.setattr(run, k, v)
    a = SimpleNamespace(
        mode="study",
        cache=data.root,
        anchor=anchor,
        steps=24,
        fit=8,
        side=side.root,
        audit=None,
        assets=None,
        world=None,
        labels=None,
        events=[],
        keep=False,
        out=tmp_path / "study",
    )
    run.run(a)
    info = read(a.out / "summary.json")
    assert len(info["rows"]) == 6
    assert len({r["stream"] for r in info["rows"]}) == 1
    assert info["rows"][-1]["active"] == ["audio", "skip", "text", "video"]
    assert {"audio/extra", "audio/shortcut"} <= set(
        info["rows"][-1]["probes"]["level"]["stages"]
    )
    assert all(call == "search" for call in data.calls)
    assert "逐层线性探针" in (a.out / "REPORT.md").read_text()
    with zipfile.ZipFile(tmp_path / "study-metrics.zip") as z:
        assert z.testzip() is None
        assert all(not f.endswith(".pt") and "caption" not in f for f in z.namelist())
    with pytest.raises(ValueError):
        run.run(a)
    info["rows"][1]["stream"] = "changed"
    with pytest.raises(ValueError):
        run.gate(info["rows"])


def test_real_frontend_apis(monkeypatch):
    from torchvision.models import convnext_tiny
    from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM

    from v21 import assets
    from v21.vision import DualVisual

    with torch.no_grad():
        model = DualVisual(convnext_tiny(weights=None))
        pixels = torch.randint(256, (2, 3, 144, 256), dtype=torch.uint8)
        assert features.visual(model)(pixels).shape == (2, 43008)
        lm = Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=1024,
                num_hidden_layers=2,
                intermediate_size=128,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=128,
                vocab_size=64,
                tie_word_embeddings=True,
            )
        ).eval()

        def tok(lines, **kwargs):
            return BatchEncoding(
                {
                    "input_ids": torch.tensor([[0, 1, 2], [1, 2, 3]]),
                    "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
                }
            )

        monkeypatch.setattr(assets, "qwen", lambda *args: (tok, lm))
        text = features.caption_encoder(None, "cpu")(["a", "b"])
        assert torch.isfinite(text).all()
        assert text.view(2, 2, 12, 1025)[:, :, :, -1].sum((1, 2)).tolist() == [4, 6]


def test_epic_labels(data, tmp_path):
    path = tmp_path / "examples.csv"
    path.write_text(
        "video_id,start_timestamp,stop_timestamp,narration,verb_class,noun_class,class\n"
        "P0_01,00:00:03,00:00:04,wash spoon,5,7,\n"
        "P0_01,6,7,open jar,8,3,\n"
        "P0_01,12,13,,,,cut onion\n"
    )
    _cap, table = probes.labels(data, events=[path])
    assert table["P0_01_5"]["noun"] == "7"
    assert table["P0_01_5"]["future_action"] == ("8", "3")
    assert table["P0_01_14"]["sound"] == "cut onion"
    assert "sound" not in table["P0_01_5"]


def test_unmodified_checkpoint(data, monkeypatch, tmp_path):
    from lab22.diagnostics import diagnose

    dev = torch.device("cpu")
    net = Experiment("v22.1", "control", small=True).eval()
    original = diagnose(net, data, "search", 512, dev)
    assert score(net, data, dev, 512) == original
    monkeypatch.setattr(run, "preflight", lambda p: data)
    monkeypatch.setattr(run, "verify_probe", lambda *args: (net, "demo"))
    monkeypatch.setattr(run, "device", lambda: dev)
    a = SimpleNamespace(
        mode="probe",
        cache=data.root,
        steps=24,
        fit=8,
        side=None,
        anchor=tmp_path / "old/model.pt",
        audit=None,
        assets=None,
        world=None,
        labels=None,
        events=[],
        keep=False,
        out=tmp_path / "probe",
    )
    run.run(a)
    assert (
        read(a.out / "summary.json")["rows"][0]["search"]["score"] == original["score"]
    )


@torch.no_grad()
def test_decoded_vision_audio(synthetic_media):
    from torchvision.models import convnext_tiny

    from v20.cache import encode
    from v21.vision import DualVisual

    # Read actual video/audio containers, sample 30 frames and aggregate four bins.
    readout = features.visual(DualVisual(convnext_tiny(weights=None)))
    video = encode(readout, "video", {"file": synthetic_media["video"]}, 1, 2, 8)
    audio = encode(
        features.acoustic,
        "audio",
        {"file": synthetic_media["audio"], "hz": 44100},
        1,
        2,
        8,
    )
    assert video.shape == (1, 4, 43008) and torch.isfinite(video).all()
    assert audio.shape == (1, 4, 96) and torch.isfinite(audio).all()
    assert audio.abs().max() > 0 and not torch.equal(video[:, 0], video[:, 3])

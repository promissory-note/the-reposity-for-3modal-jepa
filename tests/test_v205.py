import dataclasses
import json
import subprocess
import zipfile
from types import SimpleNamespace

import pytest
import torch

from scripts.v20_audit import probe, windows
from v20 import assets, cache, hades, metrics, train, world
from v20.common import BUDGET, DIMS, FOLDS, MODES, dump, load, read, seed, sha
from v20.data import Data, Demo
from v20.world import Plan, create


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_frozen():
    module = assets.frozen(
        torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.8)), "cpu"
    )
    assert not module.training and not any(p.requires_grad for p in module.parameters())


def test_full_meta_budget_and_graph():
    n = create("full", DIMS, Plan(), True)
    assert world.count(n) == BUDGET
    assert not any(p.requires_grad for p in n.ema.parameters())
    assert world.count(create("full", DIMS, Plan(depth=4), True)) < BUDGET
    assert len(list(world.domain())) == 240
    with pytest.raises(ValueError):
        create("demo", (2, 3, 4), Plan(loops=2), True)
    for p in world.domain():
        for r in (p.bond, p.prediction_bond):
            g = world.geometry(r)
            assert g["weight"] == 9 and g["site"] == 64 and g["common"] > 1


@pytest.mark.parametrize(
    "arg",
    [
        dict(bond=1),
        dict(bond=8),
        dict(prediction_bond=0),
        dict(loops=0),
        dict(depth=2),
        dict(mask=100),
        dict(emphasis=-1),
        dict(loops=True),
    ],
)
def test_reject(arg):
    with pytest.raises(ValueError):
        Plan(**arg)


@pytest.mark.parametrize("r", [2, 4])
def test_contractions(r):
    a, b, c = torch.randn(3, 2, 128)
    blocks = [world.blocks(x, r) for x in (a, b, c)]
    result = torch.einsum("...ij,...jk,...ki->...", *blocks) / r**1.5
    torch.testing.assert_close(result.flatten(-2), world.tri(a, b, c, r))
    torch.testing.assert_close(
        world.pair(a, b, r), torch.matmul(*blocks[:2]).reshape_as(a) / r**0.5
    )


def test_gradient_and_target_isolation():
    d = Demo()
    seed(3)
    net = create("demo", d.dims, Plan())
    x, y = d.batch((1, 2), "cpu")
    with pytest.raises(ValueError):
        net(x, ablate="pairs")
    total, _ = world.loss(net, x, y, 1)
    total.backward()
    assert all(
        w.grad is not None and torch.isfinite(w.grad).all()
        for w in net.parameters()
        if w.requires_grad
    )
    assert net.subsets.grad.abs().sum() > 0 and net.horizon.grad.abs().sum() > 0
    assert all(w.grad is None for w in net.ema.parameters())
    with torch.no_grad():
        net.eval()
        normal = net(x)
        for part in ("pairs", "triple", "predictor"):
            assert not torch.equal(net(x, ablate=part)["pred"][0], normal["pred"][0])
        for v in y[:3]:
            v.zero_()
        assert torch.equal(normal["latent"], net(x)["latent"])
        before = net(x, drop=1)["pred"][0]
        x[1].add_(100)
        assert torch.equal(before, net(x, drop=1)["pred"][0])


def test_real_decoder_cache_pipeline(tmp_path):
    # Real media decode with small, deterministic encoder doubles. No checkpoint downloads.
    rows = []
    files = []
    audit = tmp_path / "audit"
    audit.mkdir()
    for i, fold in enumerate(FOLDS):
        k = f"P0{i}_01"
        path = tmp_path / (k + ".mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=256x144:rate=30",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={400 + i}:sample_rate=48000",
                "-t",
                "11",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                str(path),
            ],
            check=True,
        )
        info, status = probe(path)
        assert status == "ok"
        events = [
            [1, 3, "visual_caption", "cup"],
            [4, 5, "audio_event_caption", "tap"],
            [7, 8, "visual_caption", "knife"],
            [9, 10, "audio_event_caption", "cut"],
        ]
        info.update(
            person=k.split("_")[0],
            video_id=k,
            file=str(path),
            fold=fold,
            status="ready",
            sha256=sha(path),
            verified=True,
            events=events,
            bytes=path.stat().st_size,
            mtime_ns=path.stat().st_mtime_ns,
        )
        files.append(info)
        rows.extend(windows(k, info, events, 5))
    dump(audit / "V20_DATA_INVENTORY.json", dict(summary=dict(deep=True), files=files))

    def write():
        (audit / "windows.jsonl").write_text("\n".join(map(json.dumps, rows)))

    write()
    calls = []

    def factory(m, root, device):
        calls.append(m)
        if m == "text":
            return lambda l: torch.tensor([len(w) for w in l])[:, None].expand(-1, 1024)
        if m == "video":
            return lambda x: x.float().mean((1, 2, 3))[:, None].expand(-1, 3072)

        def wave(x):
            assert x.shape[1] == 16000
            return (
                x.reshape(len(x), 4, -1).abs().mean(-1, keepdim=True).expand(-1, 4, 768)
            )

        return wave

    root = tmp_path / "cache"

    def run():
        cache.build(audit, root, None, torch.device("cpu"), 4, factory, dict(test=True))

    run()
    run()
    assert calls == list(MODES)
    with pytest.raises(ValueError):
        Data(root)
    d = Data(root, allow_fixture=True)
    x, y = d.batch(d.pairs[0], "cpu")
    assert x[0].shape == (2, 16, 3072) and y[1].shape == (2, 4, 768)
    assert x[3][0, :, 2].sum() == 1 and x[2][0, 11, 0] == len("visual_caption cup")
    assert y[2][0, 0, 0] == len("audio_event_caption tap")
    past = d.sample(0, history_only=True)
    assert all(torch.equal(v, w[0]) for v, w in zip(past, x, strict=True))
    pilot = create("pilot", DIMS, Plan())
    l, _ = world.loss(pilot, x, y, 1)
    assert torch.isfinite(l)
    l.backward()
    shard = root / cache.shard("video", "P00_01", 0)
    shard.write_bytes(b"broken")
    with pytest.raises(ValueError):
        Data(root, allow_fixture=True).sample(0)
    run()
    assert calls[-1] == "video" and len(calls) == 4
    rows[0]["past_ids"] = [1]
    write()
    with pytest.raises(ValueError, match="causal"):
        cache.checked(audit)
    rows[0]["past_ids"] = [0]
    write()
    files[1]["sha256"] = files[0]["sha256"]
    dump(audit / "V20_DATA_INVENTORY.json", dict(summary=dict(deep=True), files=files))
    with pytest.raises(ValueError, match="duplicate"):
        cache.checked(audit)


def test_restore(tmp_path):
    d = Demo()

    def args(root):
        root.mkdir()
        return SimpleNamespace(
            identity="test",
            out=root,
            profile="demo",
            seed=8,
            lr=0.0001,
            save_every=2,
            cap=6,
        )

    cpu = torch.device("cpu")
    a = args(tmp_path / "a")
    b = args(tmp_path / "b")
    with pytest.raises(InterruptedError):
        train.fit(a, d, cpu, "anchor", Plan(), 5, True, interrupt=3)
    with (a.out / "anchor/steps.jsonl").open("a") as f:
        f.write('{"partial":')
    r = train.fit(a, d, cpu, "anchor", Plan(), 5, True)
    t = train.fit(b, d, cpu, "anchor", Plan(), 5, True)
    assert r["stream"] == t["stream"]
    assert (a.out / "anchor/steps.jsonl").read_bytes() == (
        b.out / "anchor/steps.jsonl"
    ).read_bytes()
    m, n = [load(z.out / "anchor/model.pt")["state"] for z in (a, b)]
    assert all(torch.equal(m[k], n[k]) for k in m)
    with pytest.raises(ValueError):
        train.restore(a.out / "anchor/model.pt", cpu, "wrong", d.key)


def test_static_scene():
    keys = ["v"] * 2
    ts = [1, 8]
    past = torch.tensor([[1.0], [10.0]])
    y = torch.tensor([[1.2], [10.2]])
    assert metrics.paired(keys, ts, past, y)["v"] == 1
    assert metrics.paired(keys, ts, past - past, y - past)["v"] == 0.5


def test_search_boundaries():
    d = Demo()
    m = metrics.assess(create("demo", d.dims, Plan()), d, "search", 6, "cpu")
    records = [
        dict(
            plan=dataclasses.asdict(p),
            metrics=dict(m, score=0.2 + i * 0.01),
            stream="sample",
            seconds_per_step=0.2,
            peak_gib=0.5,
        )
        for i, p in enumerate(hades.INITIAL)
    ]
    p, s = hades.propose(records, 7)
    assert p not in hades.INITIAL and s["method"] == "ensemble"
    assert set(s["mean"]) == set(hades.OBJECTIVES)
    records[-1]["metrics"]["fold"] = "guard"
    with pytest.raises(ValueError):
        hades.propose(records, 7)
    with pytest.raises(ValueError):
        metrics.veto(m, dict(m, target="wrong"))
    bad = dict(m, score=0.99, effect=dict(m["effect"], triple=0))
    assert "triple_bypass_or_harm" in metrics.veto(bad, m)


def test_run_bundle(tmp_path):
    out = tmp_path / "demo"
    args = SimpleNamespace(
        out=out,
        profile="demo",
        cache=None,
        steps=2,
        seed=42,
        device="cpu",
        save_every=1,
        cap=6,
        trials=2,
        probe_steps=1,
        lr=6.0e-5,
        resume=False,
    )
    train.run(args)
    assert not read(out / "summary.json")["release"]
    assert not read(out / "summary.json")["worth_repeating"]
    with zipfile.ZipFile(out / "metrics.zip") as z:
        assert z.testzip() is None and "reviews.json" in z.namelist()
        assert all(not f.endswith(".pt") for f in z.namelist())
    args.resume = True
    train.run(args)
    args.lr = 0.0003
    with pytest.raises(SystemExit):
        train.run(args)


def test_forecast_shapes_and_grad_block():
    from v20.forecast import forecast

    d = Demo()
    x, _ = d.batch([1], "cpu")
    net = create("demo", d.dims, Plan())
    with pytest.raises(ValueError):
        forecast(net, x)
    result = forecast(net.eval(), x)
    assert not result["shared"].requires_grad
    assert all(
        result["features"][k].shape == (1, 4, d.dims[i]) for i, k in enumerate(MODES)
    )


def test_probe_never_evaluates(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("no held out metrics during GPU probe")

    monkeypatch.setattr(train, "assess", unexpected)
    args = SimpleNamespace(
        out=tmp_path,
        profile="demo",
        cache=None,
        steps=2,
        seed=2,
        device="cpu",
        save_every=1,
        cap=6,
        trials=0,
        probe_steps=1,
        lr=0.0001,
        resume=False,
        preflight=True,
    )
    train.run(args)
    assert not list(tmp_path.rglob("*.pt"))
    assert "metrics" not in read(tmp_path / "preflight/result.json")



def test_encoder_preflight(tmp_path, monkeypatch):
    from scripts import v205_check_encoders as probe

    monkeypatch.setattr(probe, "verify", lambda root: {"locked": True})
    seen = []

    def factory(mode, root, device):
        def call(x):
            assert not torch.is_grad_enabled()
            assert len(x) == 2
            seen.append(mode)
            n = DIMS[MODES.index(mode)]
            z = torch.ones((2, 4, n) if mode == "audio" else (2, n))
            z[1] *= 2
            return z

        return call

    report = probe.check(tmp_path, torch.device("cpu"), factory)
    assert seen == list(MODES)
    assert report["encoders"]["audio"]["shape"] == [2, 4, 768]
    for val in (float("nan"), 1.0, 1e6):
        with pytest.raises(ValueError, match="video"):
            probe.check(
                tmp_path, torch.device("cpu"),
                lambda *args: lambda x: torch.full((2, 3072), val),
            )

import gzip
from types import SimpleNamespace

import pytest
import torch
from tav_jepa.models import JepaCore
from test_v17 import toy
from v16_crema_probe import compact
from v17_reader import BASE, predict, train
from v171_control import PRIOR, STAGES, Controller, configure, initialize, update
from v171_events import combine, loo
from v171_local import HASHES, discover, validate
from v171_pair import PAIRS, compare
from v171_readout import ANCHOR_SHA, ablate, mix, pack, passes, replay


def test_updates_use_supported_modalities_and_stay_near_prior():
    ref = {"audio": (3.0, 1.0, 0.1, 0.1), "video": (3.0, 1.0, 0.1, 0.1)}
    stats = dict(ref, audio=(2.0, 55.0, 0.1, -0.2))
    weights = PRIOR.copy()
    for i in range(100):
        weights = update(weights, stats, ref)
    assert weights["text"] == 0.2 and weights["audio"] < 0.2 and weights["video"] > 0.6
    assert all(0.88 <= weights[k] / p <= 1.12 for k, p in PRIOR.items())
    assert sum(weights.values()) == pytest.approx(1.0)
    assert update(weights, {}, ref) == weights
    with pytest.raises(ValueError):
        update(weights, dict(stats, video=(1, 1, 1, float("nan"))), ref)
    with pytest.raises(ValueError):
        Controller({}).collect(SimpleNamespace(training=False), None, None, None, None)


def test_feedback_waits_for_distinct_examples():
    ctl = Controller({"stage": "adaptive", "period": 4, "max_fraction": 0.12})
    net = SimpleNamespace()
    for i in range(8):
        ctl.pending = (
            i % 2,
            {m: (torch.randn(9), 1.0) for m in PRIOR},
            dict.fromkeys(PRIOR, 0.5),
        )
        ctl.finish(net, {"grad_shared_" + m: 1.0 for m in PRIOR})
    assert ctl.weights == PRIOR and not ctl.trace[-1]["stats"]


@pytest.mark.parametrize("stage", [*STAGES, "matched"])
def test_inheritance_and_independent_settings(stage):
    cfg = compact(True)
    configure(cfg, stage)
    assert cfg["model"]["unified_fusion_weights"] == PRIOR
    assert cfg["loss"]["modality_weights"] == dict.fromkeys(PRIOR, 1.0)
    assert (cfg["v17"]["ranking"] > 0) == (stage == "matched")
    net = JepaCore(cfg)
    with torch.no_grad():
        net.fusion.control.fill_(0.3)
        w = net.tensor_reader.output.weight
        w.fill_(0.1)
    initialize(net)
    assert (net.fusion.control[:6] == 0.3).all()
    assert bool(net.fusion.control[6].any()) == (not cfg["v16"]["memory"])
    assert bool(net.fusion.control[7].any()) == (not cfg["v16"]["iterations"])
    assert w.reshape(-1, 8)[:, :4].eq(0.1).all()
    assert bool(w.reshape(-1, 8)[:, 4:].any()) == (stage != "tensor")


def test_only_one_route_changes_and_no_future_input(tmp_path):
    d = toy()
    anchor = train(d, BASE, 42, epochs=1)
    p = (0, 1, 0, 1, 1)
    model = train(d, p, 45, epochs=1)
    path = tmp_path / "test.pt"
    torch.save(
        {
            "source": "x",
            "anchor": ANCHOR_SHA,
            "experts": {1: {"plan": p, "members": [pack(model)]}},
            "routes": {
                "sentence": (1, 0.75),
                "audio": (None, 0.0),
                "video": (None, 0.0),
            },
        },
        path,
    )
    changed = {k: v for k, v in d.items() if k not in ("label", "future")}
    a, b = replay(path, anchor, d, "x")
    c, e = replay(path, anchor, changed, "x")
    assert (
        torch.equal(a, c)
        and torch.equal(b, e)
        and torch.equal(b, predict(*anchor, BASE, d)[1])
    )
    with pytest.raises(ValueError):
        replay(path, anchor, d, "y")
    assert not ablate(d, 1)["valid"][:, :, 1].any() and d["valid"].all()
    assert torch.equal(
        mix((a, b), {0: (c, e + 1)}, {"audio": (0, 1.0)})[1][:, :, 16:], e[:, :, 16:]
    )


def test_guard_requires_actor_majority():
    a = {"accuracy": 0.5, "correct": 24, "sentence_people": [6] * 4}
    b = {"accuracy": 0.625, "correct": 30, "sentence_people": [12, 6, 6, 6]}
    assert not passes(b, a, "sentence")
    assert passes(dict(b, sentence_people=[8, 8, 8, 6]), a, "sentence")


def test_residual_is_leave_one_out_and_skips_missing_events():
    torch.manual_seed(3)
    x = torch.randn(9, 5)
    y = torch.randn(9, 2, 6)
    y[0, 0] = 0
    k = x @ x.T
    coef, error = loo({"semantic": y}, k, 0.3)
    assert not coef[0, 0].any() and not error[0, 0].any()
    for j in (0, 1):
        ok = y[:, j].norm(dim=-1) > 0
        ok[3] = False
        omitted = k[3, ok] @ torch.linalg.solve(
            k[ok][:, ok] + 0.3 * torch.eye(int(ok.sum())), y[ok, j]
        )
        torch.testing.assert_close(error[3, j], y[3, j] - omitted, atol=2e-5, rtol=2e-5)
    pred = combine(y, {"a": error}, {"visual": ("a", 0.3), "sound": (None, 0)})
    torch.testing.assert_close(pred[:, 1], torch.nn.functional.normalize(y[:, 1]))


def test_cache_rejects_drift_and_wrong_source(tmp_path):
    path = tmp_path / "test.gz"
    with pytest.raises(ValueError):
        discover(tmp_path, HASHES["C"])
    d = {k: torch.zeros(1) for k in ("obs", "past", "available", "ok", "present")}
    caches = {}
    for key in ("A", "B"):
        path = tmp_path / (key + ".gz")
        caches[key] = {"crema": path}
        with gzip.open(path, "wb") as f:
            torch.save(
                {
                    "records": [("a",)],
                    "data": d,
                    "meta": {"source": key, "mode": "crema"},
                },
                f,
            )
        d["obs"] += 1
    with pytest.raises(ValueError, match="source"):
        validate(caches, {"A": "B"})
    with pytest.raises(ValueError, match="incomparable"):
        validate(caches, {"A": "A", "B": "B"})


def test_different_sample_order_rejected():
    assert PAIRS["matched"] == "adaptive"
    a = dict.fromkeys(
        [
            "manifest",
            "teacher_sha",
            "tokenizer",
            "seed",
            "steps",
            "replays",
            "samples_sha",
        ],
        0,
    )
    with pytest.raises(ValueError, match="samples_sha"):
        compare(a, dict(a, samples_sha=1))


def test_aggregate_rejects_reused_actors():
    from v171_review import GROUPS, summarize

    rows = {}
    for k, actors in GROUPS.items():
        rows[k] = {"world": "fixed", "route_sha": "abc", "actors": list(actors)}
        for key in ("v17", "v171", "no_jepa"):
            rows[k][key] = {"correct": 13, "n": 12 * len(actors)}
        for key in ("paired", "against_muted"):
            rows[k][key] = {"correct_change": [0] * len(actors)}
    result = summarize(rows)
    assert (
        result["n"] == 528 and result["paired"]["sign_p"] == 1 and not result["release"]
    )
    rows["legacy"]["actors"][0] = 1032
    with pytest.raises(ValueError, match="actors"):
        summarize(rows)

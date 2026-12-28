import json

import pytest
import torch
from test_v228m import Timeline

from v20.common import read, seed
from v20.world import unit
from v227.objectives import Queue
from v228m.guidance import MAX_WEIGHT, training_score
from v228m.history import Archive, Windows
from v228m.model import World
from v228m.train import fit, objective


def examples(n=2):
    seed(7)
    labels = [unit(torch.randn(n, 4, d)).requires_grad_() for d in (5, 7, 9)]
    base = [unit(torch.randn(n, 1, d)).requires_grad_() for d in (5, 7)]
    y = (*labels, torch.ones(n, 4, 3, dtype=torch.bool))
    pred = [t.detach().clone().requires_grad_() for t in labels]
    return {
        "pred": pred,
        "base": base,
        "present": torch.ones(n, 3, dtype=torch.bool),
    }, y


def test_good_copy_swap_and_mask():
    out, y = examples()
    good, terms = training_score(out, y)
    assert good > 0.95 and terms["text_n"] == 2
    out["pred"][:2] = [b.expand(-1, 4, -1) for b in out["base"]]
    _, t = training_score(out, y)
    assert t["copy"] <= 0.5
    out["pred"] = [t.detach().flip(0) for t in y[:3]]
    bad, t = training_score(out, y)
    assert bad < good and t["text"] < 0.1
    y[3][0, :, 2] = False
    out["present"][:, :2] = False
    neutral, t = training_score(out, y)
    assert neutral == 0.5 and all(t[k + "_n"] == 0 for k in ("text", "copy", "delta"))


def test_packed_pairs_and_no_target_or_anchor_gradient():
    out, y = examples(4)
    out["pred"] = [torch.randn_like(t, requires_grad=True) for t in y[:3]]
    score, _ = training_score(out, y)
    sub = []
    for i in (0, 2):
        half = {k: [v[i : i + 2] for v in out[k]] for k in ("pred", "base")}
        half["present"] = out["present"][i : i + 2]
        sub.append(training_score(half, tuple(v[i : i + 2] for v in y))[0])
    torch.testing.assert_close(score, torch.stack(sub).mean())
    (-score).backward()
    assert all(v.grad is None for v in (*y[:3], *out["base"]))
    assert all(v.grad.norm() > 0 and v.grad.isfinite().all() for v in out["pred"])


def test_ambiguous_text_and_still_video():
    out, y = examples()
    with torch.no_grad():
        y[2][1].copy_(y[2][0])
        for i in range(2):
            y[i].copy_(out["base"][i].expand_as(y[i]))
            out["pred"][i].copy_(y[i])
    score, terms = training_score(out, y)
    score.backward()
    assert score == 0.5 and terms["delta_n"] == terms["text_n"] == 0
    assert all(v.grad.abs().max() == 0 for v in out["pred"])


def make_data(tmp_path):
    raw = Timeline(tmp_path / "cache")
    return Windows(raw, Archive(raw), 64)


def test_guide_changes_bp_without_perturbing_control(tmp_path):
    data = make_data(tmp_path)
    x, y = data.batch([0, 1], "cpu")
    seed(43)
    net = World("g0", "skip", small=True)
    net.ema.eval()

    def grads(weight):
        seed(11)
        net.zero_grad(set_to_none=True)
        loss, t = objective(net, x, y, 2, Queue(), guide=weight)
        loss.backward()
        return (
            loss.detach(),
            t,
            {
                k: p.grad.clone()
                for k, p in net.named_parameters()
                if p.grad is not None
            },
        )

    original, _, expected = grads(None)
    control, _, actual = grads(0)
    guided, terms, changed = grads(MAX_WEIGHT)
    assert torch.equal(original, control)
    assert actual.keys() == expected.keys() == changed.keys()
    assert all(torch.equal(expected[k], actual[k]) for k in expected)
    assert all(v.isfinite().all() for v in changed.values())
    assert any(
        not torch.equal(changed[k], expected[k])
        for k in expected
        if k.startswith("predictor.")
    )
    torch.testing.assert_close(
        guided, control + MAX_WEIGHT * (0.5 - terms["fit_score"])
    )


@pytest.mark.parametrize("pair", [(0, 4), (8, 9), (0, 0)])
def test_wrong_fold_video_and_time_are_rejected(tmp_path, pair):
    data = make_data(tmp_path)
    net = World("g0", "skip", small=True)
    with pytest.raises(ValueError, match="fit windows"):
        fit(
            net, data, torch.device("cpu"), tmp_path, [pair], 43, None, guide=MAX_WEIGHT
        )


def test_score_study_runs_matched_frozen_protocol(tmp_path, monkeypatch):
    import zipfile

    from v20.common import save
    from v20.world import Plan
    from v21.model import Core
    from v228m import run, score_study

    data = make_data(tmp_path)
    anchor = tmp_path / "anchor.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    out = tmp_path / "ab"
    monkeypatch.setattr(score_study, "CHECKS", (16,))

    def small(*args):
        return World(*args, small=True)

    monkeypatch.setattr(score_study, "World", small)
    monkeypatch.setattr(run, "World", small)
    cpu = torch.device("cpu")
    comparison = score_study.experiment(out, data, data, anchor, cpu, 24, 43)
    assert set(data.calls) == {"search"}
    a, b = read(out / "summary.json")["rows"]
    assert a["stream"] == b["stream"] and a["sha"] != b["sha"]
    assert a["steps"] == b["steps"] == 24
    assert (
        comparison["difference"]["score"] == b["search"]["score"] - a["search"]["score"]
    )
    assert a["training"]["eligible"] == b["training"]["eligible"]
    for r in (a, b):
        assert [x["step"] for x in r["curve"]] == [16, 24]
        folder = out / r["arm"]
        run.restore(folder, cpu, r["contract"])
        rows = [
            json.loads(x) for x in (folder / "steps.jsonl").read_text().splitlines()
        ]
        assert rows[-1]["guide_weight"] == pytest.approx(r["guide_max"])
        for x in rows:
            assert x["loss"] == pytest.approx(
                x["original_loss"] + x["guide_weight"] * (0.5 - x["fit_score"]),
                abs=1e-6,
            )
    with zipfile.ZipFile(tmp_path / "ab-metrics.zip") as z:
        assert "REPORT.md" in z.namelist()
        assert not any(n.endswith(".pt") for n in z.namelist())
    with pytest.raises(ValueError, match="unmatched stream"):
        score_study.compare(a, dict(b, stream="different"))


def test_one_score_step_moves_toward_real_futures():
    out, y = examples(4)
    # Controlled signal test: take one ascent step on the proxy alone, without
    # the normal JEPA objective. The copy comparator stays fixed throughout.
    out["pred"] = [torch.zeros_like(t, requires_grad=True) for t in y[:3]]
    before, old = training_score(out, y)
    grads = torch.autograd.grad(before, out["pred"])
    out["pred"] = [p.detach() + g for p, g in zip(out["pred"], grads, strict=True)]
    after, new = training_score(out, y)
    assert before <= 0.500001
    assert after > before
    assert all(new[k] > old[k] for k in ("copy", "delta", "text"))


@pytest.mark.parametrize("use_copy", [True, False])
def test_trivial_outputs_never_win_on_packed_pairs(use_copy):
    out, y = examples(64)
    for i in (0, 1):
        b = out["base"][i].detach().expand_as(y[i])
        out["pred"][i] = b if use_copy else torch.zeros_like(b)
    out["pred"][2] = torch.zeros_like(y[2])
    score, parts = training_score(out, y)
    assert score <= 0.500001 and parts["delta"] <= 0.500001
    assert parts["copy"] <= 0.500001 and parts["text"] <= 0.500001

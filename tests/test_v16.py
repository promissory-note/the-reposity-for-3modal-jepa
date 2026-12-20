import json
import torch
import pytest
from test_v15 import make_bundles
from tav_jepa.models import JepaCore
from tav_jepa.models.v16 import inherit, stream_step
from tav_jepa.models.v16_episodes import episode, bank, forecast, recall
from tav_jepa.training.v16 import schedule, Bank, Replay
from tav_jepa.training.v16_score import PROXY, RELEASE, score, gate, split_train
from tav_jepa.training.v16_search import initial, apply
from tav_jepa.experiment import loaders
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from v16_check import config
from v16_crema_probe import compact
from v16_evolve import race
from v16_release import compare
from v16_onsets import replace_train_targets
from v16_budget import BUDGET


def batch():
    return make_bundles(load_text_tokenizer(config()), "cpu")


def test_budget_v14_v16():
    with torch.device("meta"):
        for active in (True, False):
            m = JepaCore(config(active))
            assert (m.online_parameter_count(), m.target_parameter_count()) == BUDGET


@torch.no_grad()
def test_strict_v14_migration_and_future_blind():
    base = JepaCore(compact(False)).eval()
    net = JepaCore(compact(True)).eval()
    inherit(net, base.state_dict())
    b = batch()
    a = base(b["context"]).predictions.unified
    pred = net(**b).predictions.unified
    assert torch.equal(a, pred)
    net.fusion.control.uniform_(-0.3, 0.3)
    a = net(b["context"]).predictions.unified
    b["future"]["video"]["frames"].normal_()
    assert torch.equal(a, net(**b).predictions.unified)
    assert not torch.equal(a, pred)
    copy = JepaCore(compact(True)).eval()
    inherit(copy, net.state_dict())
    assert torch.equal(a, copy(b["context"]).predictions.unified)


def test_gradients_and_queue():
    net = JepaCore(compact(True)).train()
    memory = Bank(8)
    for i in range(6):
        out = net(**batch())
        g, r = memory.loss(out, str(i))
    assert r > 0 and g > 0
    (out.loss["total"] + 0.1 * r + 0.1 * g).backward()
    assert net.fusion.control.grad.isfinite().all()
    assert net.fusion.control.grad.norm() > 0
    assert all(
        p.output_head.weight.grad.norm() > 0 for p in net.private_predictors.values()
    )
    memory.loss(out, "5")
    assert len(memory.rows) == 6 and all(
        not z.requires_grad for row in memory.rows.values() for z in row.values()
    )


def test_schedule():
    x = batch()["context"]
    y = schedule(x, 7, 8, 43, 1.0)
    assert torch.equal(x["text"]["attention_mask"], y["text"]["attention_mask"])
    assert (y["video"]["frames"].sum((-3, -2, -1)) == 0).sum() == 12
    assert x is schedule(x, 4, 8, 43, 1.0)


@torch.no_grad()
def test_episodes_and_stream_reset():
    net = JepaCore(compact(True)).eval()
    net.checkpoint_hash = "abc"
    b = batch()
    c = b["context"]
    mem = bank([episode(net, c, b["future"])])
    gains = dict.fromkeys(("audio", "video", "latent"), 0.0)
    assert torch.equal(
        forecast(net, c, mem, gains)["latent"], net(c).predictions.unified
    )
    with pytest.raises(ValueError):
        recall(net, c, {"world_sha": "wrong"})
    _, state = stream_step(net, c, source="a", start=0, end=4)
    for who, t in [("a", 3), ("b", 4)]:
        with pytest.raises(ValueError):
            stream_step(net, c, state, source=who, start=t, end=t + 4)
    stream_step(net, c, state, source="a", start=4, end=8)


def test_replay_and_splits():
    a, b = loaders("data/real/stage26_trainval.jsonl", config())
    tr, se, ids = split_train(a, b, "search", 42)
    assert len(ids["fit"]) == 13 and len(ids["guard"]) == len(ids["search"]) == 3
    assert not set(ids["fit"]) & (set(ids["search"]) | set(ids["guard"]))
    replay = Replay(tr.dataset, 0.1, 42)
    with pytest.raises(ValueError):
        replay.record(se.dataset.records[0].sample_id, 1.0)
    with pytest.raises(ValueError):
        split_train(a, b, "validation", 42)


def test_selection(tmp_path):
    baseline = dict.fromkeys(PROXY, 0.5)
    assert not gate(dict(baseline, rank=1.0, audio=0.47), baseline)["accepted"]
    with pytest.raises(ValueError):
        score(dict(baseline, video=float("nan")))
    seen = []

    def trial(name, recipe, fold, seed):
        if fold == "guard":
            assert (tmp_path / "selection.json").is_file()
        seen.append(fold)
        return dict(
            baseline,
            future=(
                0.4
                if name == "guard_candidate"
                else 0.5
                if name.endswith("00")
                else 0.55
            ),
        )

    decision = race(trial, tmp_path, 7, 42)
    assert not decision["accepted"] and seen == ["search"] * 8 + ["guard"] * 2
    assert json.loads((tmp_path / "recipe.json").read_text()) == initial(config())
    assert "surrogate" in (tmp_path / "trial_05.json").read_text()
    with pytest.raises(ValueError):
        apply(config(), dict(initial(config()), iterations=7))


def test_release_score():
    a = dict(
        split="release_guard",
        metrics=dict.fromkeys(RELEASE, 0.4),
        online_parameters=BUDGET[0],
        world_sha="a" * 64,
        evaluation_sha="e" * 64,
    )
    b = dict(a, world_sha="b" * 64, metrics=dict(a["metrics"], future=0.6))
    assert compare(a, b)["selected_sha"] == b["world_sha"]
    b["metrics"]["retention"] = 0.35
    assert compare(a, b)["selected_sha"] == a["world_sha"]
    del b["metrics"]["language"]
    with pytest.raises(ValueError):
        compare(a, b)


def test_targets_stay_auxiliary():
    def labels(split):
        return dict(
            split=split,
            future=torch.ones(4, 3),
            future_ok=torch.zeros(4, dtype=torch.bool),
        )

    pack = {"labels": {"a": labels("train"), "b": labels("validation")}}
    raw = {
        k: dict(split=v["split"], onsets=[(0, "open", 1, False)])
        for k, v in pack["labels"].items()
    }
    count = replace_train_targets(pack, raw, {"open": torch.ones(3)})
    assert count["after_windows"] == 1 and "onset" not in pack["labels"]["b"]
    assert not pack["labels"]["a"]["future_ok"].any()

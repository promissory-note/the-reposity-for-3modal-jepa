from types import SimpleNamespace

import pytest
import torch
from v16_check import config
from v17_events import history, vectors
from v17_pair import compare
from v17_reader import (
    BASE,
    START,
    Reader,
    beats,
    delta_state,
    features,
    measure,
    predict,
    propose,
    train,
)
from v17_world import MatchedBank, configure, rank_term


def toy():
    torch.manual_seed(7)
    return dict(
        raw=torch.randn(12, 18),
        traj=torch.randn(12, 8, 2, 88),
        valid=torch.ones(12, 8, 2, dtype=torch.bool),
        copy=torch.randn(12, 4, 28),
        future=torch.randn(12, 4, 28),
        logits=torch.randn(12, 6),
        label=torch.arange(6).repeat(2),
    )


def test_zero_initial_correction():
    d = toy()
    logits, p = Reader(18)(d["raw"], d["logits"], d["copy"], torch.ones(28))
    assert torch.equal(p, d["copy"]) and torch.equal(logits, d["logits"])


@pytest.mark.parametrize("plan", [BASE, (1, 1, 1, 1, 1)])
def test_no_future_or_label_leakage(plan):
    d = toy()
    model, s = train(d, plan, 42, epochs=2)
    first = predict(model, s, plan, d)
    changed = {**d, "future": d["future"] * 0 + 500, "label": 5 - d["label"]}
    second = predict(model, s, plan, changed)
    assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))


def test_masked_features_and_clip_reset():
    d = toy()
    d["valid"][:, :, 1] = False
    before = features(d, (1, 1, 1, 1, 1))
    d["traj"][:, :, 1] += 999
    assert torch.equal(before, features(d, (1, 1, 1, 1, 1)))
    assert not delta_state(d["traj"], d["valid"])[:, 1].any()


def test_pairwise_ties():
    d = toy()
    result = measure(d["logits"], torch.zeros_like(d["copy"]), d, torch.zeros(4, 28))
    assert result["audio_top1"] == 0 and result["audio_pair"] == 0.5


def test_margin_grad():
    x = torch.ones(3, requires_grad=True)
    loss, count = rank_term(
        x, torch.zeros(3), torch.stack([torch.zeros(3), torch.ones(3)])
    )
    loss.backward()
    assert count == 1 and x.grad.min() > 0


def test_grouping_excludes_near_other_and_replayed_rows():
    rows = [
        SimpleNamespace(sample_id=str(i), source_id=a, video_path=b, future_start=t)
        for i, (a, b, t) in enumerate(
            [("a", "x", 0), ("b", "x", 0), ("a", "y", 0), ("a", "x", 4), ("a", "x", 5)]
        )
    ]
    bank = MatchedBank(rows)
    for i, n in [(0, 0), (0, 0), (1, 0), (2, 0), (3, 0), (4, 2)]:
        p = {m: torch.ones(2) * i for m in ["audio", "video"]}
        assert bank.update(str(i), p, p)[1] == n
    with pytest.raises(KeyError):
        bank.update("held", p, p)


def test_text_observation_boundary():
    r = dict(
        text="One Two", text_type="audio", extra=dict(original_start=1, original_stop=2)
    )
    row = dict(
        context_start=0, context_end=3, future_start=3, context_text_segments=[r]
    )
    assert "one two" in history(row)
    r["extra"]["available_at"] = 4
    assert not history(row)
    row["context_end"] = 4
    with pytest.raises(ValueError):
        history(row)


def test_trimodal_atg():
    d = dict(
        x=torch.randn(3, 8, 3, 80),
        available=torch.ones(3, 8, 3, dtype=torch.bool),
        words=torch.randn(3, 15),
    )
    a = vectors(d)["atg"]
    assert torch.isfinite(a).all() and a.size(1) == 448
    for i in range(3):
        masked = d["available"].clone()
        masked[:, :, i] = False
        assert not torch.equal(a, vectors({**d, "available": masked})["atg"])


def test_plan_is_bounded_and_novel():
    trials = [dict(plan=p, mean_score=0.51) for p in START]
    for _ in range(3):
        p = propose(trials)
        assert p not in [t["plan"] for t in trials] and (not p[0] or p[2] * p[3])
        trials.append(dict(plan=p, mean_score=0.51))


def test_controller_settings_match():
    a, b = config(), config()
    configure(a, "anchor")
    configure(b, "rank")
    assert a.pop("v17")["ranking"] == 0 and b.pop("v17")["ranking"] > 0
    assert a == b
    assert (
        a["model"]["unified_fusion_weights"]["video"] == 0.6
        and a["loss"]["modality_weights"]["video"] == 5
    )


def test_inconsistent_run_rejected():
    x = dict(
        manifest=1,
        teacher_sha=2,
        tokenizer=3,
        seed=4,
        steps=5,
        replays=6,
        samples_sha=7,
        parent_sha=8,
        online_parameters=9,
        target_parameters=10,
        compact_demo=False,
        v17="anchor",
        before={"targets_sha": "a"},
        fixed={"targets_sha": "a"},
    )
    for mistake in (
        {"samples_sha": 0},
        {"fixed": {"targets_sha": "b"}},
        {"parent_sha": 0},
    ):
        with pytest.raises(ValueError):
            compare(x, {**x, "v17": "rank", **mistake})


def test_aggregate_cannot_buy_a_modality_drop():
    baseline = dict(
        score=0.55,
        correct=27,
        audio_pair=0.7,
        video_pair=0.8,
        audio_mse=0.02,
        video_mse=0.01,
        actor_mean=[0.6] * 4,
    )
    alt = dict(baseline, score=0.6, correct=32, actor_mean=[0.7] * 4)
    assert beats(alt, baseline)
    assert not beats(dict(alt, audio_pair=0.67), baseline)


def test_trimodal_end_to_end(tmp_path):
    import gzip
    import json
    from v17_events import run
    from tav_jepa.training.checkpoint import file_sha256

    rows = []
    manifest = tmp_path / "manifest"
    cache = tmp_path / "cache.gz"
    labels = tmp_path / "labels.pt"
    with manifest.open("w") as f:
        for i in range(8):
            actor = str(i)
            for j in range(3):
                key = f"{i}_{j}"
                split = "train" if i < 6 else "validation"
                rows.append((key, actor, 0, split))
                t = 6 * j + 4
                e = dict(
                    extra=dict(original_start=t - 2, original_stop=t - 1),
                    text=str(j),
                    text_type="visual_caption",
                )
                targets = [
                    dict(
                        text_type="future_" + k + "_caption",
                        extra=dict(original_start=t, original_stop=t + 0.4),
                        text=str(j),
                    )
                    for k in ("audio_event", "visual")
                ]
                print(
                    json.dumps(
                        dict(
                            sample_id=key,
                            split=split,
                            context_start=t - 4,
                            context_end=t,
                            future_start=t,
                            future_end=t + 1,
                            extra=dict(participant_id=actor, video_id=actor),
                            context_text_segments=[e],
                            future_text_segments=targets,
                        )
                    ),
                    file=f,
                )
    digest = file_sha256(manifest)
    torch.save(
        dict(manifest=digest, table={str(i): torch.randn(96) for i in range(3)}), labels
    )
    with gzip.open(cache, "wb") as f:
        torch.save(
            dict(
                meta=dict(manifest=digest, mode="media", source="synthetic"),
                records=rows,
                proto=None,
                data=dict(
                    available=torch.ones(len(rows), 8, 3, dtype=torch.bool),
                    x=torch.randn(len(rows), 8, 3, 80),
                ),
            ),
            f,
        )
    run(cache, manifest, labels, tmp_path / "result")
    r = json.loads((tmp_path / "result/report.json").read_text())
    assert not r["release"] and r["held_all_three"] == 6
    assert set(r["removed"]) == {"audio", "video", "text_latent", "text_all"}
    assert "words+jepa+memory+atg" in r["validation"]

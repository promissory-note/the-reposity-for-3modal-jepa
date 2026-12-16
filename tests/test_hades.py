"""V3 regressions on generated media. Does not need the LFS checkpoint."""

import json
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from tav_jepa.config import load_config
from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.forecast import forecast, load_world
from tav_jepa.models import JepaCore
from tav_jepa.training import prepare_batch
from tav_jepa.training.meta_search import (
    SCREEN,
    controller,
    interaction,
    suggest,
    vector,
)
from tav_jepa.training.teacher import build, load_cache, training_labels, whitener


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    directory = tmp_path_factory.mktemp("v3")
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/hades_v3.yaml",
        "configs/cpu_smoke.yaml",
    )
    cfg["hades"]["teacher_dim"] = 32
    cfg["model"]["time_memory"] = "dual"
    cfg["loss"]["cross"] = 0.05
    cfg["runtime"]["gradient_checkpointing"] = True
    manifest = demo_files(directory / "source")
    train, _ = loaders(manifest, cfg)
    tok = load_text_tokenizer(cfg)
    b = prepare_batch(next(iter(train)), tok, "cpu", cfg)
    return cfg, b, manifest, tok


def test_forecast_is_causal_and_memory_bypasses_private(setup, tmp_path):
    cfg, b, _, _ = setup
    net = JepaCore(cfg).eval()
    with torch.no_grad():
        net.memory_gain.fill_(0.3)
        pred = forecast(net, b["context"])
        assert pred["semantic"].shape == (2, 4, 32)
        with_labels = net(b["context"], b["future"]).predictions
        torch.testing.assert_close(with_labels.unified, pred["predictions"].unified)
        net.reader.intervention = "zero"
        bypass = net(b["context"]).predictions
        torch.testing.assert_close(with_labels.private["text"], bypass.private["text"])
        assert not torch.allclose(with_labels.unified, bypass.unified)
        net.reader.intervention = "normal"
        p = tmp_path / "test.pt"
        torch.save({"config": cfg, "model": net.state_dict()}, p)
        torch.testing.assert_close(
            forecast(load_world(p), b["context"])["semantic"], pred["semantic"]
        )


def test_padding_and_masks(setup):
    cfg, b, _, _ = setup
    net = JepaCore(cfg).eval()
    data = deepcopy(b["context"])
    data["text"]["attention_mask"].fill_(False)
    data["text"]["input_ids"].fill_(4)
    pred = net(data).predictions.unified
    del data["text"]
    torch.testing.assert_close(
        pred, net(data).predictions.unified, atol=1.0e-5, rtol=1.0e-5
    )
    for v in data.values():
        v["attention_mask"].fill_(False)
    empty = net(data)
    assert not empty.context.joint_mask.any()
    assert torch.isfinite(empty.predictions.unified).all()


def test_backward_nonempty_and_checkpointed_queue(setup):
    cfg, b, _, _ = setup
    net = JepaCore(cfg)
    for _ in range(5):
        out = net(b["context"], b["future"])
    assert net.window_queue.count.tolist() == [10] * 3
    assert out.loss["window_reg"].requires_grad
    loss = out.loss["total"]
    loss.backward()
    assert net.reader.gate[0].weight.grad.abs().sum() > 0
    assert net.memory_gain.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.target_encoder.parameters())
    before = net.window_queue.history.clone()
    net.eval()(b["context"], b["future"])
    assert torch.equal(before, net.window_queue.history)


def test_teacher_statistics_and_gradients(setup, tmp_path):
    cfg, b, manifest, tok = setup
    net = JepaCore(cfg)
    path = tmp_path / "base.pt"
    torch.save({"config": cfg, "model": net.state_dict()}, path)
    a = build(manifest, "verified", teacher=path)
    lines = [json.loads(line) for line in manifest.read_text().splitlines()]
    for r in lines:
        for side in ["future", "context"]:
            if side == "future" or r["split"] == "validation":
                for event in r[side + "_text_segments"]:
                    event["text"] = "never used for fitting"
    other = tmp_path / "other.jsonl"
    other.write_text("".join(json.dumps(r) + "\n" for r in lines))
    changed = build(other, "verified", teacher=path)
    for key in ("transform", "mean", "prototypes"):
        torch.testing.assert_close(a[key], changed[key])
    dest = tmp_path / "labels.pt"
    torch.save(a, dest)
    with pytest.raises(ValueError):
        load_cache(dest, other, deepcopy(cfg), tok)
    with pytest.raises(ValueError):
        training_labels(a, ["s4_4"], "cpu")
    out = net(b["context"], b["future"])
    labels = training_labels(a, b["sample_id"], "cpu")
    losses = net.semantic.losses(out, labels)
    sum(losses.values()).backward()
    assert net.semantic.future.weight.grad.abs().sum() > 0
    assert net.projections["text"].shared_head[0].weight.grad.abs().sum() > 0
    labels["future_ok"].fill_(False)
    assert net.semantic.losses(out, labels)["semantic_future"].item() == 0


def test_regularized_low_rank():
    _, w = whitener(torch.ones(3, 32), 0.1)
    assert torch.isfinite(w).all()
    with pytest.raises(ValueError):
        whitener(torch.ones(1, 32), 0.1)


def test_meta_optimizer_observations_only():
    history = [(np.array([i, j]), float(i * j)) for i in range(2) for j in range(2)]
    assert interaction(history) == {(0, 1): 1.0}
    rows = [
        dict(split="validation", protocol="same", design=asdict(d), score=i / 10)
        for i, d in enumerate(SCREEN)
    ]
    net = controller()
    for enabled in [False, True]:
        d, op, x = suggest(net, rows, enabled=enabled)
        assert d not in SCREEN and len(x) == 14
        assert op.startswith("learned" if enabled else "rotate")
        assert np.array_equal(vector(d), vector(suggest(net, rows, enabled=enabled)[0]))
    rows[-1]["split"] = "test"
    with pytest.raises(ValueError):
        suggest(net, rows)


def test_frozen_adapter_round_trip(setup, tmp_path):
    from tav_jepa.training.adapters import attach, load_adapter, save_adapter

    cfg, b, _, _ = setup
    old = deepcopy(cfg)
    del old["hades"]
    old["model"]["time_memory"] = "off"
    base = tmp_path / "base.pt"
    torch.save({"config": old, "model": JepaCore(old).state_dict()}, base)
    net = JepaCore(cfg)
    attach(net, base)
    net.train()
    assert not net.encoders.training
    assert not any(p.requires_grad for p in net.encoders.parameters())
    out = net(b["context"], b["future"])
    out.loss["total"].backward()
    assert net.reader.gain.grad.abs().sum() > 0
    delta = tmp_path / "adapter.pt"
    save_adapter(net, delta)
    restored = load_adapter(base, delta)
    torch.testing.assert_close(
        net.eval()(b["context"]).predictions.unified,
        restored(b["context"]).predictions.unified,
    )
    assert delta.stat().st_size < base.stat().st_size

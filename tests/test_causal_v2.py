from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tav_jepa.config import load_config
from tav_jepa.data.causal import eligible
from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.paired import group_summary, partners, training_center
from tav_jepa.evaluation.timing import audit
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore, select_future_text_latents
from tav_jepa.training import Trainer, prepare_batch
from tav_jepa.training.evolution import SPACE, config, proposals
from tav_jepa.training.shadow import schedule
from tav_jepa.training.solver import StepNet, solve


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/cpu_smoke.yaml",
    )
    cfg["loss"]["cross"] = 0.1
    train, val = loaders(demo_files(tmp_path_factory.mktemp("demo") / "inputs"), cfg)
    tokenizer = load_text_tokenizer(cfg)
    return cfg, train, val, tokenizer, next(iter(train))


def test_actual_manifest_counts(project_root):
    report = audit(
        project_root / "data/manifest/action/stage26_action_short_test.jsonl"
    )
    assert (report["windows"], report["text_crossing"], report["actions_crossing"]) == (
        372,
        259,
        250,
    )
    assert report["actions_verified"] == 0


def test_availability():
    event = {
        "start": 8.0,
        "end": 9.0,
        "extra": {"original_stop": 9.48, "verb_class": 2, "noun_class": 1},
    }
    assert not eligible(event, 5.0, 9.0, "completed", True)
    event["extra"]["original_stop"] = 9.0
    assert eligible(event, 5.0, 9.0, "completed", True)
    assert not eligible(event, 5.0, 9.0, "verified", True)
    event["extra"].update(action_available_at=9.0, available_at=9.01)
    assert eligible(event, 5.0, 9.0, "verified", True)
    assert not eligible(event, 5.0, 9.0)
    assert not eligible(event, 6.0, 11.0, "completed", True)


def test_preparation_filters_both_channels(setup):
    cfg, _, _, tok, batch = deepcopy(setup[0]), *setup[1:]
    cfg["model"]["context_action_condition"] = True
    b = deepcopy(batch)
    for i, segments in enumerate(b["context_text_segments"]):
        t = b["window"][i]["context_end"]
        for s in segments:
            s["extra"].update(
                original_stop=t + 0.2, noun_class=2, verb_class=1, action_available_at=t
            )
        b["audio_context_frame_times"][i, 0] = t
        b["audio_context_mel"][i, :, 0] = torch.nan
    inputs = prepare_batch(b, tok, "cpu", cfg)["context"]
    assert not inputs["text"]["attention_mask"].any()
    assert not inputs["actions"]["mask"].any()
    assert not inputs["audio"]["attention_mask"][:, 0].any()
    assert inputs["audio"]["mel"][:, :, 0].eq(0).all()


def test_initial_identity_and_post_training_ema(setup):
    cfg, _tr, val, tok, raw = setup
    b = prepare_batch(raw, tok, "cpu", cfg)
    torch.manual_seed(8)
    liquid = JepaCore(cfg).eval()
    baseline = deepcopy(cfg)
    baseline["model"]["time_memory"] = "off"
    torch.manual_seed(8)
    off = JepaCore(baseline).eval()
    with torch.no_grad():
        p = liquid(b["context"]).predictions.unified
        assert torch.equal(p, off(b["context"]).predictions.unified)
        assert (
            not liquid.encode_context(**b["context"])
            .latents["audio"]
            .shared.requires_grad
        )
    out = liquid.train()(b["context"], b["future"])
    assert {"cross_audio", "cross_text", "cross_video"} <= out.loss.keys()
    out.loss["total"].backward()
    assert liquid.memory_gain.grad.abs().sum() > 0
    assert all(p.grad is None for p in liquid.target_encoder.parameters())
    assert all(
        any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
        for module in liquid.encoders.values()
    )
    opt = torch.optim.AdamW(liquid.online_parameters())
    opt.step()
    liquid.ema_update()
    assert not liquid.target_encoder.training
    z = liquid.eval()(b["context"]).predictions
    assert select_future_text_latents(z)[0] is z.unified
    with pytest.raises(ValueError):
        training_center(liquid, val, tok, "cpu")


@pytest.mark.parametrize("ar", [False, True])
def test_predictor_never_reads_future(setup, ar):
    cfg, _, _, tok, raw = setup
    cfg = deepcopy(cfg)
    cfg["model"]["ar_rollout"] = ar
    cfg["loss"].update(cross=0.0, observation=0.0)
    m = JepaCore(cfg).train()
    b = prepare_batch(raw, tok, "cpu", cfg)
    pred = m(b["context"], b["future"], compute_loss=False).predictions.unified
    b["future"]["video"]["frames"].normal_()
    b["future"]["audio"]["mel"].normal_()
    b["future"]["text"]["input_ids"].zero_()
    other = m(b["context"], b["future"], compute_loss=False).predictions.unified
    assert torch.equal(pred, other)


def test_fixed_centers_survive_reload(setup):
    cfg, _, _, tok, raw = setup
    b = prepare_batch(raw, tok, "cpu", cfg)
    net = JepaCore(cfg)
    net(b["context"], b["future"])
    saved = net.criterion._unified_centered_mean.clone()
    other = JepaCore(cfg)
    other.load_state_dict(net.state_dict())
    other.eval()(b["context"], b["future"])
    assert torch.equal(saved, other.criterion._unified_centered_mean)


def test_audio_positions_reach_fusion(setup):
    cfg, _, _, tok, raw = setup
    audio = prepare_batch(raw, tok, "cpu", cfg)["context"]["audio"]
    pos = audio["positions"]
    pos.fill_(0.123)
    ctx = JepaCore(cfg).encode_context(audio=audio)
    assert torch.equal(ctx.latents["audio"].token_positions, pos)


def test_schedule_and_matching():
    records = [
        SimpleNamespace(context_end=t, future_end=t + 1.0)
        for t in (4.0, 4.25, 5.0, 9.0)
    ]
    assert list(schedule(records)) == [(0, []), (1, []), (2, [0]), (3, [1, 2])]
    rows = [{"t": r.context_end, "video": "v", "participant": "p"} for r in records]
    assert partners(rows) == [3, None, None, 0]
    s = group_summary([1.0, 1.0, 5.0, None], ["a", "a", "b", "c"])
    assert s["macro"] == 3 and s["n"] == 3
    assert group_summary([1.0], ["a"])["ci95"] is None


def test_solver_and_missing_step(setup):
    mem = JepaCore(setup[0]).memory
    x = torch.randn(4, 32)
    h = torch.randn_like(x)
    dt = torch.full((4, 1), 0.25)
    step = mem.update(x, h, dt)
    assert not torch.equal(step, mem.update(x, h, dt * 3))
    torch.testing.assert_close(solve(mem, x, h, dt, 1)[0], step)
    _, trace, _ = solve(mem, x, h, dt, 4, StepNet(), True)
    assert (trace[1:] <= trace[:-1]).all()


def test_evolution_rejects_test_and_insufficient_history():
    history = [
        dict(
            **config(key),
            round=i // 6,
            split="val",
            protocol="matched",
            mse=dict.fromkeys(("42", "43", "44"), float(i)),
        )
        for i, key in enumerate(SPACE[:36])
    ]
    assert not proposals(history[:3])["enabled"]
    with patch(
        "tav_jepa.training.evolution.predict",
        side_effect=lambda h, k: __import__("numpy").arange(len(k)),
    ):
        assert proposals(history)["queue"][-1]["origin"] == "random"
    history[0]["split"] = "test"
    with pytest.raises(ValueError):
        proposals(history)


def test_skipped_amp_step_does_not_update_ema(setup, tmp_path):
    cfg, tr, val, tok, _raw = setup
    m = JepaCore(cfg)
    trainer = Trainer(m, None, tr, val, tok, cfg, "cpu", tmp_path)
    trainer.scaler = Mock()
    trainer.scaler.get_scale.side_effect = [1024.0, 512.0]
    trainer._accumulated_micro_steps = 1
    with patch.object(m, "ema_update") as update:
        metrics = trainer._apply_optimizer_step({})
        assert (
            not update.called and metrics["step_skipped"] and trainer.global_step == 0
        )
    trainer.logger.close()


def test_prediction_only_native_lm(setup, tmp_path):
    from tav_jepa.forecast import forecast, load_world
    from tav_jepa.models import ConditionedNativeLM

    cfg, _, _, tok, raw = setup
    cfg = deepcopy(cfg)
    cfg["native_lm"] = {
        "d_model": 32,
        "num_heads": 4,
        "num_layers": 1,
        "dim_feedforward": 64,
        "max_seq": 32,
        "dropout": 0.0,
    }
    lm = ConditionedNativeLM(cfg).eval()
    p = tmp_path / "model.pt"
    torch.save({"config": cfg, "model": JepaCore(cfg).state_dict()}, p)
    world = load_world(p)
    batch = prepare_batch(raw, tok, "cpu", cfg)
    with pytest.raises(ValueError):
        forecast(world, batch)
    result = forecast(
        world,
        batch["context"],
        native_lm=lm,
        prompt_ids=torch.tensor([[2], [2]]),
        max_new_tokens=2,
    )
    assert result["predictions"].unified.shape == (2, 4, 32)
    assert torch.isfinite(result["tokens"]).all()


def test_held_out_input_has_no_gradient(setup):
    cfg, _, _, tok, raw = setup
    b = prepare_batch(raw, tok, "cpu", cfg)
    audio = b["context"]["audio"]["mel"].requires_grad_()
    video = b["context"]["video"]["frames"].requires_grad_()
    m = JepaCore(cfg)
    output = m(b["context"], b["future"])
    ga, gv = torch.autograd.grad(
        output.loss["cross_audio"], (audio, video), allow_unused=True
    )
    assert ga is None and gv.abs().sum() > 0


def test_unified_evaluator_baselines(setup):
    from tav_jepa.evaluation import evaluate_jepa

    cfg, _, val, tok, _ = setup
    stats = evaluate_jepa(JepaCore(cfg), val, tok, cfg, "cpu", max_batches=1)
    assert stats["predicted_unified_count"] == stats["persistence_unified_count"] == 8
    assert stats["random_unified"] > 0
    assert "shuffled_target_unified" in stats


def test_post_filter_eligibility_never_imputes_a_modality(setup):
    cfg, _, _, tok, raw = setup
    b = deepcopy(raw)
    full = prepare_batch(b, tok, "cpu", cfg)
    assert full["triple_modal_observed"].all()
    assert full["triple_modal_training_eligible"].all()
    # Keep old manifest flags True to reproduce a stale metadata bug.
    b["context_text_segments"][0] = []
    b["audio_future_valid"][1] = False
    filtered = prepare_batch(b, tok, "cpu", cfg)
    assert not filtered["triple_modal_observed"].any()
    assert not filtered["triple_modal_training_eligible"].any()
    assert filtered["video_audio_pretrain_eligible"].tolist() == [True, False]
    assert filtered["has_context"].all() and filtered["has_future"].all()
    av_only = prepare_batch(raw, tok, "cpu", cfg, modalities=["video", "audio"])
    assert not av_only["triple_modal_observed"].any()


def test_within_horizon_variation_ignores_slot_template_and_missing_bins():
    import numpy as np

    from tav_jepa.evaluation.variation import describe

    x = np.tile(np.eye(3), (3, 1, 1))
    mask = np.ones((3, 3), dtype=bool)
    mask[1:, 2] = False
    x[~mask] = np.nan
    summary = describe(x, mask)
    assert summary["per_horizon"] == [3, 3, 0]
    assert summary["within_horizon_fraction"] == 0
    assert summary["residual_effective_rank"] == 0
    assert describe(x[:1], mask[:1]) is None
    x[1, 0, 1] += 0.5
    assert describe(x, mask)["residual_effective_rank"] == pytest.approx(1)
    assert describe(np.ones_like(x), mask)["within_horizon_fraction"] is None


def test_time_memory_supports_bf16_autocast():
    from tav_jepa.models.dynamics import TimeMemory

    for mode in ("gate", "liquid"):
        memory = TimeMemory(16, mode)
        x = torch.randn(2, 4, 16)
        h = torch.zeros_like(x)
        dt = torch.zeros(2, 4, 1, dtype=torch.float32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = memory.update(x, h, dt)
        assert out.shape == h.shape
        assert torch.isfinite(out).all()


def test_video_cache_adapter_and_dataset_use(setup, tmp_path, monkeypatch):
    import json

    import numpy as np

    from tav_jepa.config import resolve_path
    from tav_jepa.data import dataset as dataset_module
    from tav_jepa.data.demo import demo_files
    from tav_jepa.data.video_cache import VideoWindowCache, cache_key

    cfg, _, _, _, _ = setup
    cfg = deepcopy(cfg)
    manifest = demo_files(tmp_path / "inputs")
    first = None
    for line in Path(manifest).read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "train":
            first = row
            break
    assert first is not None
    fps = float(cfg["data"]["video_fps"])
    width = int(cfg["data"]["video_width"])
    height = int(cfg["data"]["video_height"])
    video_path = resolve_path(first["video_path"])
    entries = {}
    for mode, start, end in (
        ("context", first["context_start"], first["context_end"]),
        ("future", first["future_start"], first["future_end"]),
    ):
        n = round((end - start) * fps)
        entries[
            cache_key(video_path, start, end, fps, width, height, mode)
        ] = {
            "frames": np.full((n, height, width, 3), 7, dtype=np.uint8),
            "timestamps": start + np.arange(n, dtype=np.float64) / fps,
            "requested_times": start + np.arange(n, dtype=np.float64) / fps,
            "width": width,
            "height": height,
            "fps": fps,
            "valid": True,
            "coverage": 1.0,
            "missing_indices": [],
            "reason": None,
            "source_width": 64,
            "source_height": 48,
            "display_width": 64,
            "display_height": 48,
            "rotation_degrees": 0,
            "content_bbox": None,
            "letterboxed": False,
            "letterbox_fill": 0,
        }
    cache_path = tmp_path / "video_cache.pt"
    torch.save({"format_version": 1, "cache": entries}, cache_path)
    cache = VideoWindowCache.load(cache_path)
    win = cache.lookup(video_path, first["context_start"], first["context_end"], fps, width, height, "context")
    assert win is not None and win.frames.shape == (round(4 * fps), height, width, 3)
    assert win.source_size == (64, 48)
    assert cache.lookup(video_path, first["context_start"], first["context_end"], fps, width, height, "future") is None

    def _forbidden(*args, **kwargs):
        raise AssertionError("cache hit should avoid raw video decoding")

    monkeypatch.setattr(dataset_module, "decode_video_window", _forbidden)
    cfg["data"].setdefault("processing", {})["video_cache"] = str(cache_path)
    ds = dataset_module.TavJepaDataset(manifest, cfg, split="train")
    assert ds.video_cache is not None
    sample = ds[0]
    assert sample["video_context_valid"] and sample["video_future_valid"]
    assert sample["video_context"].shape == (round(4 * fps), 3, height, width)


def test_experiment_unique_output_and_resume_resolution(tmp_path):
    from tav_jepa.experiment import _resolve_unique_out

    target = tmp_path / "run"
    out, resume = _resolve_unique_out(target, None)
    assert out == target and resume is None
    target.mkdir()
    out2, _ = _resolve_unique_out(target, None)
    assert out2 == tmp_path / "run_002"
    (target / "checkpoints").mkdir()
    torch.save({"format_version": 1}, target / "checkpoints" / "last.pt")
    out3, resume3 = _resolve_unique_out(target, "auto")
    assert out3 == target and resume3 == target / "checkpoints" / "last.pt"


def test_fit_steps_checkpoints_early_stop_and_resume(setup, tmp_path):
    cfg, tr, val, tok, _raw = setup
    trainer = Trainer(
        JepaCore(cfg), None, tr, val, tok, cfg, "cpu", tmp_path / "run", max_steps=2
    )
    summary = trainer.fit_steps(validation_every=1, early_stop_patience=2)
    assert summary["global_step"] == 2
    assert summary["validations"] >= 1
    assert Path(summary["checkpoints"]["best"]).is_file()
    assert Path(summary["checkpoints"]["last"]).is_file()
    assert (tmp_path / "run" / "diagnostics" / "validation_metrics.csv").is_file()

    resumed = Trainer(
        JepaCore(cfg), None, tr, val, tok, cfg, "cpu", tmp_path / "run2", max_steps=3
    )
    resumed.resume(summary["checkpoints"]["last"])
    assert resumed.global_step == 2
    summary2 = resumed.fit_steps(validation_every=1, early_stop_patience=2)
    assert summary2["global_step"] == 3
    assert Path(summary2["checkpoints"]["last"]).is_file()

    stopped = Trainer(
        JepaCore(cfg), None, tr, val, tok, cfg, "cpu", tmp_path / "run3", max_steps=10
    )
    stopped._validate = lambda epoch: {"loss_total": 1.0}
    summary3 = stopped.fit_steps(validation_every=1, early_stop_patience=1)
    assert summary3["early_stopped"] is True
    assert summary3["global_step"] == 2


def test_nonfinite_loss_is_skipped(setup, tmp_path):
    cfg, tr, val, tok, _raw = setup
    trainer = Trainer(
        JepaCore(cfg), None, tr, val, tok, cfg, "cpu", tmp_path / "run", max_steps=1
    )
    prepared = trainer._training_batch(next(iter(tr)))
    bad_loss = torch.tensor(float("nan"), requires_grad=True)
    trainer._compute_loss = Mock(return_value=(bad_loss, {"total": float("nan")}, None))
    metrics = trainer.train_step(prepared)
    assert metrics["loss_nonfinite"] == 1.0
    assert trainer.global_step == 0
    assert trainer.loss_nonfinite_micro_batches == 1
    assert trainer._accumulated_micro_steps == 0
    trainer.logger.close()


def test_real_report_evaluate_split_and_training_summary(setup, tmp_path):
    import json

    from tav_jepa.evaluation.real_report import evaluate_split, training_summary

    cfg, tr, val, tok, _raw = setup
    model = JepaCore(cfg).eval()
    folder = tmp_path / "eval"
    report = evaluate_split(model, tr, val, tok, "cpu", folder, split="validation")
    assert report["split"] == "validation"
    assert report["windows"] == len(val.dataset)
    for key in ("U", "C_train", "cosine", "mse"):
        assert report["metrics"][key]["macro"] is not None
    assert report["collapse"]["target"]["effective_rank"] >= 0
    assert len(report["horizons"]) == 4
    assert (folder / "rows.jsonl").is_file() and (folder / "latents.npz").is_file()
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"steps": 4, "train_seconds": 1.0, "best_validation_loss": 0.5, "early_stopped": False, "config": {"model": {"time_memory": "liquid"}, "loss": {"cross": 0.0}, "project": {"seed": 42}}}))
    summary = training_summary(metrics)
    assert summary["steps"] == 4
    assert summary["config_memory"] == "liquid"

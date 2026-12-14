from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tav_jepa.config import DATA_CONFIG_PATH, load_config, resolve_path
from tav_jepa.data.dataset import TavJepaDataset, make_dataloader
from tav_jepa.data.manifest import ManifestError
from tav_jepa.data.text_tokenizer import TextTokenizer
from tav_jepa.evaluation import (
    persistence_predictions,
    prediction_error_summary,
    random_predictions,
    shuffled_targets,
)
from tav_jepa.models import (
    EventTextDecoder,
    JepaContext,
    JepaCore,
    JepaPredictions,
    JepaTargets,
    ModalityProjection,
)
from tav_jepa.training import (
    Trainer,
    build_optimizer,
    build_scheduler,
    build_train_validation_loaders,
    load_checkpoint,
    prepare_batch,
    save_checkpoint,
)
from tav_jepa.training.data import source_holdout_indices


@pytest.fixture(scope="module")
def stage5_config():
    return load_config(DATA_CONFIG_PATH)


@pytest.fixture(scope="module")
def synthetic_manifest(stage5_config):
    path = resolve_path(stage5_config["paths"]["stage1_manifest"])
    if not path.is_file():
        pytest.skip("synthetic Stage 1 manifest is not available")
    return path


@pytest.fixture(scope="module")
def stage5_tokenizer(stage5_config):
    path = resolve_path(stage5_config["paths"]["tokenizer_model"])
    if not path.is_file():
        pytest.skip("Stage 2 smoke tokenizer is not available")
    return TextTokenizer(path)


@pytest.fixture(scope="module")
def synthetic_prepared(stage5_config, stage5_tokenizer, synthetic_manifest, device):
    dataset = TavJepaDataset(
        synthetic_manifest,
        config=stage5_config,
        split="train",
        max_samples=2,
    )
    loader = make_dataloader(dataset, batch_size=2, shuffle=False)
    raw = next(iter(loader))
    return prepare_batch(raw, stage5_tokenizer, device, stage5_config)


def test_prepare_batch_shapes_and_contract(synthetic_prepared):
    context = synthetic_prepared["context"]
    future = synthetic_prepared["future"]
    assert context["text"]["input_ids"].shape[1] == 96
    assert context["audio"]["mel"].shape[1:] == (80, 200)
    assert future["audio"]["mel"].shape[1:] == (80, 50)
    assert context["video"]["frames"].shape[1:] == (16, 3, 160, 160)
    assert future["video"]["frames"].shape[1:] == (4, 3, 160, 160)
    assert context["audio"]["attention_mask"].shape == (2, 200)
    assert future["audio"]["attention_mask"].shape == (2, 50)
    assert context["audio"]["positions"].shape == (2, 25)
    assert future["audio"]["positions"].shape == (2, 7)
    assert context["video"]["attention_mask"].shape == (2, 16)
    assert future["video"]["attention_mask"].shape == (2, 4)
    for modality in ("text", "audio", "video"):
        mask = context[modality]["attention_mask"]
        assert mask.dtype == torch.bool
        for key in ("positions", "time_values"):
            if key in context[modality]:
                positions = context[modality][key]
                assert torch.isfinite(positions).all()
                assert positions.min() >= 0.0
                assert positions.max() <= 1.0
    assert synthetic_prepared["training_eligible"].all()
    caption = synthetic_prepared["caption"]
    assert caption["input_ids"].shape[1] == 32
    assert caption["labels"].shape == caption["input_ids"].shape
    assert caption["valid"].all()
    assert caption["label_mask"].any()


def test_source_holdout_is_source_disjoint():
    records = [
        SimpleNamespace(source_id=f"source_{index // 3}") for index in range(30)
    ]
    train_indices, validation_indices = source_holdout_indices(
        records, 0.3, seed=7
    )
    train_sources = {records[index].source_id for index in train_indices}
    validation_sources = {
        records[index].source_id for index in validation_indices
    }
    assert train_indices and validation_indices
    assert not (train_sources & validation_sources)
    assert len(train_indices) + len(validation_indices) == len(records)


def test_build_loaders_rejects_unapproved_training(
    tmp_path, stage5_config, synthetic_manifest
):
    source = json.loads(synthetic_manifest.read_text(encoding="utf-8").splitlines()[0])
    source["training_license_status"] = "unreviewed"
    manifest = tmp_path / "unapproved.jsonl"
    manifest.write_text(json.dumps(source) + "\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        build_train_validation_loaders(
            manifest, stage5_config, batch_size=1
        )


def test_scheduler_warmup_and_decay():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = build_scheduler(optimizer, total_steps=10, warmup_ratio=0.3)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(9):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates[1] > rates[0]
    assert rates[-1] < rates[3]
    assert rates[-1] >= 0.0
    assert all(value <= 1.0 for value in rates)


def test_checkpoint_roundtrip_and_rng(stage5_config, tmp_path):
    model = JepaCore(stage5_config)
    decoder = EventTextDecoder.from_config(stage5_config)
    optimizer = build_optimizer(model.online_parameters(), stage5_config)
    scheduler = build_scheduler(optimizer, total_steps=4, warmup_ratio=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    path = tmp_path / "checkpoint.pt"
    name, expected = next(
        (name, parameter.detach().clone())
        for name, parameter in model.named_parameters()
    )
    save_checkpoint(
        path,
        model,
        decoder,
        optimizer,
        scheduler,
        scaler,
        epoch=3,
        global_step=17,
        config=stage5_config,
        tokenizer_path=None,
        manifest_path=None,
        metrics={"loss_total": 1.25},
        best_validation_loss=1.25,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["epoch"] == 3
    assert state["global_step"] == 17
    assert state["metrics"]["loss_total"] == pytest.approx(1.25)
    assert state["tokenizer_bytes"] is None
    assert state["rng_state"]["torch"].numel() > 0
    assert state["decoder"] is not None
    with torch.no_grad():
        dict(model.named_parameters())[name].add_(1.0)
    restored = load_checkpoint(
        path,
        model,
        decoder,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )
    assert restored["global_step"] == 17
    assert torch.equal(dict(model.named_parameters())[name], expected)


def test_trainer_fit_amp_validation_and_resume(
    stage5_config,
    stage5_tokenizer,
    synthetic_manifest,
    tmp_path,
    device,
):
    dataset = TavJepaDataset(
        synthetic_manifest,
        config=stage5_config,
        split="train",
        max_samples=2,
    )
    loader = make_dataloader(dataset, batch_size=2, shuffle=False)
    model = JepaCore(stage5_config).to(device)
    trainer = Trainer(
        model,
        decoder=None,
        train_loader=loader,
        validation_loader=loader,
        tokenizer=stage5_tokenizer,
        config=stage5_config,
        device=device,
        output_dir=tmp_path / "run1",
        tokenizer_path=resolve_path(stage5_config["paths"]["tokenizer_model"]),
        manifest_path=synthetic_manifest,
        max_steps=1,
        epochs=2,
        freeze_jepa=False,
        caption_weight=0.0,
        use_amp=device.type == "cuda",
    )
    summary = trainer.fit()
    assert summary["global_step"] == 1
    last_checkpoint = Path(summary["checkpoints"]["last"])
    assert last_checkpoint.is_file()
    assert (tmp_path / "run1" / "diagnostics" / "train_metrics.csv").is_file()
    assert (tmp_path / "run1" / "diagnostics" / "validation_metrics.csv").is_file()
    assert summary["training_curves"] is not None
    assert Path(summary["training_curves"]).is_file()
    assert summary["best_validation_loss"] < float("inf")
    assert "diagnostics_mean_std" in summary["last_validation"]
    assert "predicted_shared" in summary["last_validation"]
    assert "persistence_total" in summary["last_validation"]
    assert "random_total" in summary["last_validation"]
    assert "shuffled_target_total" in summary["last_validation"]
    checkpoint = torch.load(
        last_checkpoint, map_location="cpu", weights_only=False
    )
    assert checkpoint["manifest_sha256"]
    assert checkpoint["tokenizer_bytes"]
    model2 = JepaCore(stage5_config).to(device)
    trainer2 = Trainer(
        model2,
        decoder=None,
        train_loader=loader,
        validation_loader=loader,
        tokenizer=stage5_tokenizer,
        config=stage5_config,
        device=device,
        output_dir=tmp_path / "run2",
        tokenizer_path=resolve_path(stage5_config["paths"]["tokenizer_model"]),
        manifest_path=synthetic_manifest,
        max_steps=2,
        epochs=2,
        freeze_jepa=False,
        caption_weight=0.0,
        use_amp=device.type == "cuda",
    )
    trainer2.resume(last_checkpoint)
    assert trainer2.global_step == 1
    summary2 = trainer2.fit()
    assert summary2["global_step"] == 2


def test_trainer_decoder_training_with_frozen_jepa(
    stage5_config,
    stage5_tokenizer,
    synthetic_manifest,
    synthetic_prepared,
    tmp_path,
    device,
):
    decoder_config = deepcopy(stage5_config)
    decoder_config["training"]["gradient_accumulation_steps"] = 1
    decoder = EventTextDecoder.from_config(stage5_config).to(device)
    model = JepaCore(stage5_config).to(device)
    snapshot = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }
    decoder_snapshot = {
        name: parameter.detach().clone()
        for name, parameter in decoder.named_parameters()
    }
    trainer = Trainer(
        model,
        decoder=decoder,
        train_loader=[],
        validation_loader=[],
        tokenizer=stage5_tokenizer,
        config=decoder_config,
        device=device,
        output_dir=tmp_path / "decoder_run",
        manifest_path=synthetic_manifest,
        max_steps=1,
        epochs=1,
        freeze_jepa=True,
        caption_weight=1.0,
        caption_source="predicted",
        use_amp=device.type == "cuda",
    )
    metrics = trainer.train_step(synthetic_prepared)
    assert "caption" in metrics
    assert torch.isfinite(torch.tensor(metrics["caption"]))
    assert trainer.global_step == 1
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, snapshot[name]), name
    assert any(
        not torch.equal(parameter, decoder_snapshot[name])
        for name, parameter in decoder.named_parameters()
    )


def test_evaluation_baselines_and_metrics():
    torch.manual_seed(0)
    shared = {"text": torch.randn(2, 4, 8)}
    private = {"text": torch.randn(2, 4, 4)}
    mask = {"text": torch.ones(2, 4, dtype=torch.bool)}
    targets = JepaTargets(
        shared=shared,
        private=private,
        mask=mask,
        positions=torch.tensor([0.125, 0.375, 0.625, 0.875]),
    )
    perfect = JepaPredictions(
        shared={key: value.clone() for key, value in shared.items()},
        private={key: value.clone() for key, value in private.items()},
        mask={"text": mask["text"].clone()},
        positions=targets.positions,
    )
    perfect_metrics = prediction_error_summary(perfect, targets, "perfect")
    assert perfect_metrics["perfect_total"] == pytest.approx(0.0, abs=1e-6)
    random_metrics = prediction_error_summary(
        random_predictions(targets), targets, "random"
    )
    shuffled_metrics = prediction_error_summary(
        shuffled_targets(targets), targets, "shuffled"
    )
    assert random_metrics["random_total"] > 0
    assert torch.isfinite(
        torch.tensor(
            [
                random_metrics["random_total"],
                shuffled_metrics["shuffled_total"],
            ]
        )
    ).all()
    latent = ModalityProjection(
        d_model=8, d_shared=8, d_private=4
    )
    output = latent(
        type(
            "Output",
            (),
            {
                "hidden_states": torch.randn(2, 4, 8),
                "token_mask": mask["text"].clone(),
                "token_positions": torch.rand(2, 4),
                "modality": "text",
            },
        )()
    )
    context = JepaContext(
        latents={"text": output},
        joint=torch.randn(2, 3, 8),
        joint_mask=torch.ones(2, 3, dtype=torch.bool),
    )
    baseline = persistence_predictions(context, targets)
    assert baseline.shared["text"].shape == targets.shared["text"].shape
    assert torch.isfinite(baseline.shared["text"]).all()

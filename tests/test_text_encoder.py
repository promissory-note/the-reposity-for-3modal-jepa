from __future__ import annotations

import pytest
import torch

from tav_jepa.config import resolve_path
from tav_jepa.data.manifest import load_manifest
from tav_jepa.data.subtitle_parser import TextSegment
from tav_jepa.models import TextEncoder


def make_text_batch(tokenizer, device, max_length=96):
    context = TextSegment(
        start=0.5,
        end=1.5,
        text="the robot moves forward in the pool",
        text_type="speech_transcript",
        language="en",
    )
    future = TextSegment(
        start=3.2,
        end=3.8,
        text="( crows cawing )",
        text_type="future_audio_event_caption",
        language="en",
    )
    batch = tokenizer.encode_batch(
        [[context], [future]],
        windows=[(0.0, 4.0), (3.0, 4.0)],
        max_length=max_length,
    )
    return batch.to(device)


def test_text_encoder_shapes(data_config, device, small_text_tokenizer):
    model = TextEncoder.from_config(data_config).to(device).eval()
    batch = make_text_batch(small_text_tokenizer, device)
    with torch.no_grad():
        output = model(
            batch.input_ids,
            batch.attention_mask,
            batch.type_ids,
            batch.language_ids,
            batch.time_values,
        )
    assert output.modality == "text"
    assert output.hidden_states.shape == (2, 96, 128)
    assert output.token_mask.shape == (2, 96)
    assert output.token_positions.shape == (2, 96)
    assert output.token_mask.dtype == torch.bool
    assert torch.isfinite(output.hidden_states).all()


def test_text_encoder_variable_lengths(
    data_config, device, small_text_tokenizer
):
    model = TextEncoder.from_config(data_config).to(device).eval()
    for max_length in [16, 64]:
        batch = make_text_batch(
            small_text_tokenizer, device, max_length=max_length
        )
        with torch.no_grad():
            output = model(
                batch.input_ids,
                batch.attention_mask,
                batch.type_ids,
                batch.language_ids,
                batch.time_values,
            )
        assert output.hidden_states.shape == (2, max_length, 128)
        assert output.token_mask.shape == (2, max_length)


def test_text_encoder_padding_and_empty_sample(
    data_config, device, small_text_tokenizer
):
    model = TextEncoder.from_config(data_config).to(device).eval()
    batch = small_text_tokenizer.encode_batch(
        [
            [],
            [
                TextSegment(
                    start=0.0,
                    end=1.0,
                    text="the robot moves",
                    language="en",
                )
            ],
        ],
        windows=[(0.0, 4.0), (0.0, 4.0)],
        max_length=32,
    ).to(device)
    with torch.no_grad():
        output = model(
            batch.input_ids,
            batch.attention_mask,
            batch.type_ids,
            batch.language_ids,
            batch.time_values,
        )
    assert not output.token_mask[0].any()
    assert torch.all(output.hidden_states[0] == 0.0)
    assert output.token_mask[1].any()
    assert torch.isfinite(output.hidden_states).all()


def test_text_encoder_forward_backward_and_gradients(
    data_config, device, small_text_tokenizer
):
    model = TextEncoder.from_config(data_config).to(device).train()
    batch = make_text_batch(small_text_tokenizer, device)
    output = model(
        batch.input_ids,
        batch.attention_mask,
        batch.type_ids,
        batch.language_ids,
        batch.time_values,
    )
    loss = output.hidden_states[batch.attention_mask].pow(2).mean()
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert trainable
    for parameter in trainable:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert any(parameter.grad.abs().max() > 0 for parameter in trainable)
    assert torch.isfinite(loss)


def test_text_encoder_optimizer_step(
    data_config, device, small_text_tokenizer
):
    model = TextEncoder.from_config(data_config).to(device).train()
    batch = make_text_batch(small_text_tokenizer, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    output = model(
        batch.input_ids,
        batch.attention_mask,
        batch.type_ids,
        batch.language_ids,
        batch.time_values,
    )
    loss = output.hidden_states[batch.attention_mask].pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    update_parameter = max(
        (parameter for parameter in model.parameters() if parameter.grad is not None),
        key=lambda parameter: parameter.grad.abs().max().item(),
    )
    before = update_parameter.detach().clone()
    assert update_parameter.grad.abs().max() > 0
    optimizer.step()
    assert not torch.equal(before, update_parameter.detach())


def test_text_encoder_nan_inf(
    data_config, device, small_text_tokenizer
):
    model = TextEncoder.from_config(data_config).to(device).train()
    batch = make_text_batch(small_text_tokenizer, device)
    output = model(
        batch.input_ids,
        batch.attention_mask,
        batch.type_ids,
        batch.language_ids,
        batch.time_values,
    )
    assert torch.isfinite(output.hidden_states).all()
    loss = output.hidden_states[batch.attention_mask].pow(2).mean()
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_text_encoder_invalid_inputs(
    data_config, device, small_text_tokenizer
):
    model = TextEncoder.from_config(data_config).to(device).eval()
    batch = make_text_batch(small_text_tokenizer, device)
    with pytest.raises(ValueError):
        model(batch.input_ids[0])
    with pytest.raises(ValueError):
        model(
            torch.zeros((1, 97), dtype=torch.long, device=device),
            torch.ones((1, 97), dtype=torch.bool, device=device),
        )


def test_text_encoder_gpu_memory(
    data_config, device, small_text_tokenizer
):
    if device.type != "cuda":
        pytest.skip("CUDA is not available")
    model = TextEncoder.from_config(data_config).to(device).train()
    batch = make_text_batch(small_text_tokenizer, device)
    torch.cuda.reset_peak_memory_stats()
    output = model(
        batch.input_ids,
        batch.attention_mask,
        batch.type_ids,
        batch.language_ids,
        batch.time_values,
    )
    loss = output.hidden_states[batch.attention_mask].pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert peak > 0
    assert peak < 2 * 1024**3


def test_text_encoder_stage1_manifest_integration(
    data_config, device, small_text_tokenizer
):
    manifest_path = resolve_path(data_config["paths"]["stage1_manifest"])
    if not manifest_path.is_file():
        pytest.skip("Stage 1 synthetic manifest is not present")
    record = load_manifest(manifest_path)[0]
    batch = small_text_tokenizer.encode_batch(
        [record.context_text_segments + record.future_text_segments],
        windows=[(record.context_start, record.future_end)],
        max_length=96,
    ).to(device)
    model = TextEncoder.from_config(data_config).to(device).eval()
    with torch.no_grad():
        output = model(
            batch.input_ids,
            batch.attention_mask,
            batch.type_ids,
            batch.language_ids,
            batch.time_values,
        )
    assert output.hidden_states.shape == (1, 96, 128)
    assert output.token_mask.any()
    assert torch.isfinite(output.hidden_states).all()

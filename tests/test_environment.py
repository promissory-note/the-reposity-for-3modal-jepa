import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_python_version():
    assert sys.version_info >= (3, 11)


def test_torch_installed():
    assert torch.__version__
    assert torch.backends.cuda.is_built()


def test_cuda_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    assert torch.cuda.device_count() >= 1


def test_gpu_properties():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    props = torch.cuda.get_device_properties(0)
    assert props.total_memory > 0
    assert props.major >= 8
    assert props.name


def test_gpu_forward_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    x = torch.randn(128, 128, device=device, requires_grad=True)
    w = torch.randn(128, 128, device=device, requires_grad=True)
    loss = (x @ w).relu().mean()
    loss.backward()
    assert x.grad is not None
    assert w.grad is not None
    assert torch.isfinite(x.grad).all().item()
    assert torch.isfinite(w.grad).all().item()


def test_gpu_optimizer_step():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    features = torch.randn(256, 32, device=device)
    target = features @ torch.randn(32, 1, device=device)
    weight = torch.randn(32, 1, device=device, requires_grad=True)
    bias = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.SGD([weight, bias], lr=0.05)
    initial_loss = None
    loss = None
    for step in range(50):
        loss = torch.nn.functional.mse_loss(features @ weight + bias, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_loss = float(loss.detach().cpu())
    assert initial_loss is not None
    assert loss is not None
    assert float(loss.detach().cpu()) < initial_loss


def test_bf16_support_and_matmul():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is not supported")
    device = torch.device("cuda:0")
    left = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
    right = torch.randn(128, 128, device=device, dtype=torch.bfloat16)
    product = left @ right
    assert product.dtype == torch.bfloat16
    assert torch.isfinite(product).all().item()


def test_torchaudio_import():
    torchaudio = pytest.importorskip("torchaudio")
    assert torchaudio.__version__


def test_disk_space():
    usage = shutil.disk_usage(PROJECT_ROOT)
    assert usage.free > 1 * 2**30


def test_check_environment_script():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    script = PROJECT_ROOT / "scripts" / "check_environment.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--json"],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["ok"] is True
    assert report["torch"]["cuda_available"] is True
    assert report["gpu_smoke_test"]["ok"] is True

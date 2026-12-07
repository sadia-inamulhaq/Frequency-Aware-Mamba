"""The parallel scan must agree with the sequential recurrence exactly enough
that no result in the paper depends on which path ran."""

from __future__ import annotations

import pytest
import torch

from src.layers.scan import (
    complex_mul,
    selective_scan,
    selective_scan_complex,
    selective_scan_complex_sequential,
    selective_scan_sequential,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _stable_real(shape, device, generator):
    # Decay factors in (0, 1): the regime an actual discretised SSM produces.
    return torch.rand(shape, device=device, generator=generator) * 0.98 + 0.01


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("length", [1, 2, 7, 16, 96, 100])
def test_real_scan_matches_sequential(device, length):
    gen = torch.Generator(device=device).manual_seed(0)
    shape = (3, length, 5)
    a = _stable_real(shape, device, gen)
    b = torch.randn(shape, device=device, generator=gen)

    torch.testing.assert_close(
        selective_scan(a, b), selective_scan_sequential(a, b), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk_size", [1, 3, 8, 16, 64])
def test_chunked_scan_matches_unchunked(device, chunk_size):
    gen = torch.Generator(device=device).manual_seed(1)
    shape = (2, 96, 4)
    a = _stable_real(shape, device, gen)
    b = torch.randn(shape, device=device, generator=gen)

    torch.testing.assert_close(
        selective_scan(a, b, chunk_size=chunk_size),
        selective_scan(a, b),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_real_scan_gradients_match_sequential(device):
    gen = torch.Generator(device=device).manual_seed(2)
    shape = (2, 32, 3)
    a0 = _stable_real(shape, device, gen)
    b0 = torch.randn(shape, device=device, generator=gen)

    grads = []
    for fn in (selective_scan, selective_scan_sequential):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        fn(a, b).square().sum().backward()
        grads.append((a.grad, b.grad))

    torch.testing.assert_close(grads[0][0], grads[1][0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(grads[0][1], grads[1][1], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("length", [1, 2, 9, 16, 96])
def test_complex_scan_matches_sequential(device, length):
    gen = torch.Generator(device=device).manual_seed(3)
    shape = (2, length, 4, 2)
    # Poles inside the unit circle, at assorted angles.
    radius = torch.rand(shape[:-1], device=device, generator=gen) * 0.9 + 0.05
    angle = torch.rand(shape[:-1], device=device, generator=gen) * 6.28
    a = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=-1)
    b = torch.randn(shape, device=device, generator=gen)

    torch.testing.assert_close(
        selective_scan_complex(a, b),
        selective_scan_complex_sequential(a, b),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk_size", [1, 5, 16])
def test_complex_chunked_matches_unchunked(device, chunk_size):
    gen = torch.Generator(device=device).manual_seed(4)
    shape = (2, 48, 3, 2)
    radius = torch.rand(shape[:-1], device=device, generator=gen) * 0.9 + 0.05
    angle = torch.rand(shape[:-1], device=device, generator=gen) * 6.28
    a = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=-1)
    b = torch.randn(shape, device=device, generator=gen)

    torch.testing.assert_close(
        selective_scan_complex(a, b, chunk_size=chunk_size),
        selective_scan_complex(a, b),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_complex_scan_gradients_match_sequential(device):
    gen = torch.Generator(device=device).manual_seed(5)
    shape = (2, 24, 3, 2)
    radius = torch.rand(shape[:-1], device=device, generator=gen) * 0.8 + 0.1
    angle = torch.rand(shape[:-1], device=device, generator=gen) * 6.28
    a0 = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=-1)
    b0 = torch.randn(shape, device=device, generator=gen)

    grads = []
    for fn in (selective_scan_complex, selective_scan_complex_sequential):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        fn(a, b).square().sum().backward()
        grads.append((a.grad, b.grad))

    torch.testing.assert_close(grads[0][0], grads[1][0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(grads[0][1], grads[1][1], rtol=1e-4, atol=1e-5)


def test_complex_mul_matches_torch_complex():
    gen = torch.Generator().manual_seed(6)
    x = torch.randn(4, 3, 2, generator=gen)
    y = torch.randn(4, 3, 2, generator=gen)

    got = complex_mul(x, y)
    want = torch.view_as_complex(x.contiguous()) * torch.view_as_complex(y.contiguous())
    torch.testing.assert_close(got, torch.view_as_real(want))


def test_pure_pytorch_only():
    """The repository must not acquire a compiled-kernel dependency."""
    import src.layers.scan as scan_module

    source = scan_module.__doc__ or ""
    assert "no CUDA extension" in source
    with pytest.raises(ImportError):
        __import__("mamba_ssm")

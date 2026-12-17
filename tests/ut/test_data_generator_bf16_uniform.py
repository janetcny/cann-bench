# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# See LICENSE in the root of the software repository for the full text of the license.

"""Byte and generator-state checks for the optional CPU BF16 sampler."""

import sys
from types import SimpleNamespace

import pytest
import torch

from kernel_eval.data import data_generator


@pytest.mark.parametrize("threads", [1, 4])
def test_native_bf16_uniform_preserves_bytes_and_generator_state(monkeypatch, threads):
    if torch.__version__.split("+", 1)[0] != "2.9.0":
        pytest.skip("The exact native sampler targets PyTorch 2.9.0")
    try:
        from cann_bench_utils import _C
    except (ImportError, OSError):
        pytest.skip("cann_bench_utils is unavailable")
    if not hasattr(_C, "sample_bf16_uniform_cpu"):
        pytest.skip("This cann_bench_utils build has no native sampler")

    monkeypatch.setattr(data_generator, "_LARGE_BF16_SAMPLE_SIZE", 1)
    shape = (33, 2049)  # uneven worker ranges, with many MT19937 block boundaries
    reference = torch.Generator(device="cpu").manual_seed(731)
    torch.rand(323, generator=reference)
    torch.randn(1, dtype=torch.float64, generator=reference)  # leaves a cached normal draw
    optimized = reference.clone_state()
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        expected = (torch.rand(shape, dtype=torch.float64, generator=reference) * 2 - 1).bfloat16()
        actual = data_generator.DataGenerator().generate_input_tensor(shape, "bfloat16", [-1, 1], optimized)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(optimized.get_state(), reference.get_state())
    finally:
        torch.set_num_threads(original_threads)


def test_large_bf16_uniform_falls_back_with_older_utils(monkeypatch):
    monkeypatch.setattr(data_generator, "_LARGE_BF16_SAMPLE_SIZE", 1)
    monkeypatch.setattr(torch, "__version__", "2.9.0+cpu")
    monkeypatch.setitem(sys.modules, "cann_bench_utils", SimpleNamespace(_C=SimpleNamespace()))
    generator = torch.Generator(device="cpu").manual_seed(1)
    reference = generator.clone_state()
    expected = (torch.rand((5, 7), dtype=torch.float64, generator=reference) * 2 - 1).bfloat16()
    actual = data_generator.DataGenerator().generate_input_tensor((5, 7), "bfloat16", [-1, 1], generator)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(generator.get_state(), reference.get_state())

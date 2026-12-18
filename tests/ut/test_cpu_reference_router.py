import json

import pytest
import torch

from kernel_eval.base.models import CaseSpec
from kernel_eval.data.data_generator import DataGenerator
from kernel_eval.eval import cpu_reference


def thread_probe(x):
    return torch.get_num_threads()


@pytest.mark.parametrize("changed", ["none", "shape", "seed", "role", "runtime", "budget"])
def test_reference_router_requires_matching_qualification(tmp_path, monkeypatch, changed):
    runtime = {"arch": "test"}
    monkeypatch.setattr(cpu_reference, "runtime_identity", lambda: runtime)
    monkeypatch.setattr(cpu_reference, "cpu_budget", lambda: 4)
    monkeypatch.setattr(cpu_reference, "_math_libraries", lambda: [])
    case = CaseSpec(case_id="probe_1", rel_path="probe", case_num=1, input_shapes=[[2]], dtypes=["float32"])
    params = {"x": torch.zeros(2)}
    key = cpu_reference.fixture_key(thread_probe, case, "golden", params, 0, "uniform")
    manifest = tmp_path / "qualified.json"
    manifest.write_text(json.dumps({
        "version": 1, "verified": True, "runtime": runtime, "routes": {key: "stock_four"},
    }))

    if changed == "runtime":
        monkeypatch.setattr(cpu_reference, "runtime_identity", lambda: {"arch": "different"})
    router = cpu_reference.CPUReferenceRouter(manifest, cpu_slots=2 if changed == "budget" else 1)
    role = "same_precision" if changed == "role" else "golden"
    seed = 1 if changed == "seed" else 0
    if changed == "shape":
        params["x"] = torch.zeros(3)

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        actual = router.bind(thread_probe, case, role, seed, "uniform")(**params)
        assert actual == (4 if changed == "none" else 1)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous)


def test_conv3d_channels_keep_output_order():
    def reference(x, grad, filter_size, groups):
        return torch.nn.grad.conv3d_weight(x, filter_size, grad, groups=groups)

    inputs = {
        "x": torch.arange(48, dtype=torch.float64).reshape(1, 2, 2, 3, 4),
        "grad": torch.arange(25 * 24, dtype=torch.float64).reshape(1, 25, 2, 3, 4),
        "filter_size": (25, 2, 1, 1, 1),
        "groups": 1,
    }
    with cpu_reference.math_threads(1):
        expected = reference(**inputs)
        actual, fast, fallback = cpu_reference.conv3d_output_channels(reference, inputs)
    assert (fast, fallback) == (0, 0)
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("manifest_core, expected", [(None, "TSV110"), ("ARMV8SVE", "ARMV8SVE")])
def test_router_passes_qualified_arm_core_to_backend(tmp_path, monkeypatch, manifest_core, expected):
    runtime = {"arch": "test"}
    monkeypatch.setattr(cpu_reference, "runtime_identity", lambda: runtime)
    monkeypatch.setattr(cpu_reference, "cpu_budget", lambda: 4)
    monkeypatch.setattr(cpu_reference, "_math_libraries", lambda: [])
    manifest = tmp_path / "qualified.json"
    config = {"version": 1, "verified": True, "runtime": runtime, "routes": {}, "arm_library_sha256": "digest"}
    if manifest_core is not None:
        config["arm_blas_core"] = manifest_core
    manifest.write_text(json.dumps(config))

    def initialize(path, digest, *, core):
        assert (path, digest, core) == ("backend.so", "digest", expected)
        return object()

    monkeypatch.setattr(cpu_reference, "ArmBf16", initialize)
    assert cpu_reference.CPUReferenceRouter(manifest, "backend.so").arm is not None


def test_probability_fixture_preserves_seeded_soft_label_recipe():
    shape = [2, 7, 3]
    generator = torch.Generator().manual_seed(281)
    expected = torch.rand(shape, dtype=torch.float64, generator=generator)
    expected = (expected / expected.sum(dim=1, keepdim=True)).to(torch.bfloat16)
    actual = DataGenerator().generate_input_tensor(
        shape, "bfloat16", ["probability", -2], generator=torch.Generator().manual_seed(281)
    )
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_reference_router_rejects_unqualified_lstm_pair(tmp_path):
    manifest = tmp_path / "routes.json"
    manifest.write_text(json.dumps({
        "version": 1, "verified": False, "runtime": {}, "routes": {},
        "lstm_pairs": {"golden": {"same_precision": "native", "threads": [2, 2]}},
    }))
    with pytest.raises(ValueError, match="require a verified manifest"):
        cpu_reference.CPUReferenceRouter(manifest)


def test_reference_router_rejects_oversubscribed_lstm_pair(tmp_path):
    manifest = tmp_path / "routes.json"
    manifest.write_text(json.dumps({
        "version": 1, "verified": True, "runtime": {}, "routes": {},
        "lstm_pairs": {"golden": {"same_precision": "native", "threads": [2, 3]}},
    }))
    with pytest.raises(ValueError, match="Unsupported paired LSTM reference routes"):
        cpu_reference.CPUReferenceRouter(manifest)

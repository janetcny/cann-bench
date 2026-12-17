#!/usr/bin/env python3
"""Compare raw CPU reference bytes in fresh baseline and routed workers.

Run with PYTHONPATH=src and TORCH_DEVICE_BACKEND_AUTOLOAD=0 for CPU-only
qualification. The baseline and routed runs take separate output files.
"""

import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from kernel_eval.config import Config
from kernel_eval.data.tensor_cache import case_seed
from kernel_eval.eval.cpu_reference import file_digest, fixture_key, math_threads, runtime_identity
from kernel_eval.eval.evaluator import Evaluator
from kernel_eval.utils.tensor_utils import tensors_to_cpu


CONV3D = "level3/conv_3d_backprop_filter"
ARM_CASES = {3, 5, 6, 9, 13, 15, 18}


def signature(value):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous().reshape(-1)
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "sha256": sha256(memoryview(tensor.view(torch.uint8).numpy())).hexdigest()}
    if isinstance(value, (tuple, list)):
        return [signature(item) for item in value]
    if isinstance(value, dict):
        return {name: signature(item) for name, item in value.items()}
    return value


def conv3d_route(case, role, arm_library):
    if role == "same_precision":
        if arm_library and case.case_num in ARM_CASES:
            return "arm_conv3d_output_channels"
        if case.case_num in (5, 15):
            return "conv3d_output_channels"
    return "stock_four"


class RouteLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.route = None

    def emit(self, record):
        if record.msg.startswith("CPU reference %s %s route="):
            self.route = record.args[2]


def results(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["case"], row["role"])
            if key in rows:
                raise ValueError(f"Duplicate case and reference role: {key}")
            rows[key] = row
    return rows


def compare(args):
    baseline = results(args.baseline)
    candidate = results(args.output)
    if not baseline or baseline.keys() != candidate.keys():
        raise RuntimeError("Runs did not cover the same case/reference pairs")
    manifest = json.loads(args.manifest.read_text())
    for key, original in baseline.items():
        routed = candidate[key]
        for field in ("key", "input", "output"):
            if original[field] != routed[field]:
                raise RuntimeError(f"{key}: {field} differs from baseline")
        if manifest["routes"].get(routed["key"], "stock_one") != routed["route"]:
            raise RuntimeError(f"{key}: route differs from qualification manifest")
    if args.verified_manifest:
        manifest["verified"] = True
        args.verified_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Byte exact: {len(baseline)} CPU references in {len(baseline) // 2} cases")


def run(args):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tmp = TemporaryDirectory()
    config = Config(tasks_root=str(args.tasks_root), device_type="cpu", enable_profiler=False)
    config.cpu_reference_routes = ""
    config.cpu_reference_arm_library = ""
    qualification = {"version": 1, "runtime": runtime_identity(), "routes": {}}
    route_plan = json.loads(args.route_plan.read_text()) if args.route_plan else None
    if args.arm_library:
        qualification["arm_library_sha256"] = file_digest(args.arm_library)
    if args.mode == "candidate":
        manifest = Path(tmp.name) / "proposed-routes.json"
        manifest.write_text(json.dumps(qualification))
        config.cpu_reference_routes = str(manifest)
        config.cpu_reference_arm_library = str(args.arm_library or "")
    evaluator = Evaluator(config)
    route_log = RouteLog()
    logger = logging.getLogger("kernel_eval.eval.cpu_reference")
    logger.addHandler(route_log)
    try:
        router = evaluator._cpu_reference_router
        if router is not None and (not router.runtime_matches or router.thread_budget != 4
                                   or (args.arm_library and router.arm is None)):
            raise RuntimeError("Candidate qualification requires four CPU slots and the requested ARM library")
        cases = evaluator.case_loader._load_operator_cases(args.tasks_root / args.task)
        cases = [case for case in cases if not args.case or case.case_num in args.case]
        if not cases or (args.case and {case.case_num for case in cases} != set(args.case)):
            raise ValueError("Requested cases are absent from the selected fixture")
        with args.output.open("w", buffering=1) as stream:
            for case in cases:
                with math_threads(1):
                    inputs = evaluator.data_generator.generate_input_tensors_from_case(
                        case.input_shapes, case.dtypes, case.value_ranges, seed=case_seed(case, 0)
                    )
                    golden = evaluator.golden_loader.get_golden_function(case.rel_path)
                    inputs, prepared, hook = evaluator._prepare_case_call(case, golden, inputs)
                for role in ("golden", "same_precision"):
                    if role == "golden":
                        func = evaluator._oracle_reference_func(case.rel_path, golden)
                        reference_inputs = evaluator._apply_golden_precision(inputs)
                    else:
                        func = evaluator._bench_reference_func(case.rel_path, golden)
                        reference_inputs = tensors_to_cpu(inputs)
                    params = prepared if hook else evaluator.param_builder.build_call_params(
                        func, case, reference_inputs,
                    )
                    bound = evaluator.op_runner._update_params(params, reference_inputs)
                    key = fixture_key(func, case, role, bound, 0, "uniform")
                    route = "stock_one"
                    if router is not None and route_plan is not None:
                        route = route_plan[case.get_case_id_str()][role]
                    elif router is not None:
                        route = conv3d_route(case, role, args.arm_library)
                    if router is not None and route != "stock_one":
                        router.routes[key] = route
                    input_signature = signature(bound)
                    route_log.route = None
                    with math_threads(1):
                        value = evaluator._run_reference(func, params, case, reference_inputs, role)
                    if not value.success:
                        raise RuntimeError(f"{case.get_case_id_str()} {role}: {value.error}\n{value.traceback}")
                    if router is not None and route_log.route != route:
                        raise RuntimeError(f"{case.get_case_id_str()} {role}: expected {route}, used {route_log.route}")
                    row = dict(case=case.get_case_id_str(), role=role, key=key, route=route,
                               input=input_signature, output=signature(value.outputs))
                    stream.write(json.dumps(row) + "\n")
                    print(f"{row['case']} {role} {route}", flush=True)
                    del reference_inputs, params, bound, value
        if router is not None:
            qualification["routes"] = router.routes
            args.manifest.write_text(json.dumps(qualification, indent=2) + "\n")
    finally:
        logger.removeHandler(route_log)
        evaluator.shutdown()
        tmp.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "candidate", "compare"))
    parser.add_argument("--tasks-root", type=Path, default=Path("tasks").resolve())
    parser.add_argument("--task", default=CONV3D)
    parser.add_argument("--case", type=int, action="append")
    parser.add_argument("--arm-library", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--verified-manifest", type=Path)
    parser.add_argument("--route-plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "compare":
        if not args.baseline or not args.manifest:
            parser.error("compare requires --baseline and --manifest")
        compare(args)
    else:
        if args.mode == "candidate" and (not args.manifest or (args.task != CONV3D and not args.route_plan)):
            parser.error("candidate requires --manifest and a --route-plan for tasks beyond Conv3D")
        run(args)


if __name__ == "__main__":
    main()

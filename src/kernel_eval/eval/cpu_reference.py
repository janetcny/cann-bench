"""Dispatch CPU reference calls using routes qualified for an exact fixture."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
import ctypes
from functools import lru_cache, wraps
from hashlib import sha256
import inspect
import json
import logging
import multiprocessing
import os
from pathlib import Path
import platform
from threading import BrokenBarrierError, RLock
from time import monotonic_ns, perf_counter

import torch

from . import cpu_reference_splits as splits


_LOG = logging.getLogger(__name__)
_MATH_LOCK = RLock()
_CONV3D = "level3/conv_3d_backprop_filter"
_Q1_TSV110_SHA256 = "eeed4eeb5b5c2691b5ee0812a4e909adf8c0d936dc29aa72ea56d91614f3f623"
ARM_BF16_CORES = ("TSV110", "ARMV8SVE")
_SPLIT_TASKS = {
    "conv3d_output_channels": _CONV3D,
    "arm_conv3d_output_channels": _CONV3D,
    "conv2d_spatial_tiles": "level3/conv_2d",
    "conv2d_spatial_aligned": "level3/conv_2d",
    "conv2d_batches": "level3/conv_2d",
    "swiglu_rows": "level1/swi_glu",
    "softmax_slices": "level2/softmax",
    "softmax_lanes": "level2/softmax",
    "grouped_experts": "level3/grouped_matmul",
    "lstm_aligned": "level4/lstm",
    "sparse_segments": "level5/sparse_lightning_indexer_grad_kl_loss_enhance",
    "resize_rgb_padded": "level2/image_resize_normalize",
    "cross_entropy_ordered": "level2/cross_entropy_loss",
}
_SPLITS = {
    "conv2d_batches": splits.conv2d_batches,
    "swiglu_rows": splits.swiglu_rows,
    "softmax_slices": splits.softmax_slices,
    "softmax_lanes": splits.softmax_lanes,
    "grouped_experts": splits.grouped_experts,
    "resize_rgb_padded": splits.resize_rgb_padded,
    "cross_entropy_ordered": splits.cross_entropy_ordered,
}
_STOCK_THREADS = {"stock_two": 2, "stock_three": 3, "stock_four": 4}
_ROUTES = {*_STOCK_THREADS, *_SPLIT_TASKS}
_LSTM = "level4/lstm"
_pair_barrier = None


def _init_pair_worker(barrier):
    global _pair_barrier
    _pair_barrier = barrier
    torch.set_num_interop_threads(1)


@lru_cache(maxsize=4)
def _load_pair_reference(tasks_root, task, role):
    from ..benches.cann_loader import GoldenLoader

    loader = GoldenLoader(bench_root=tasks_root)
    select = loader.get_oracle_function if role == "golden" else loader.get_bench_function
    return select(task) or loader.get_golden_function(task)


def _run_pair_worker(tasks_root, task, role, params, threads):
    func = _load_pair_reference(tasks_root, task, role)
    with math_threads(threads), torch.no_grad():
        _pair_barrier.wait(timeout=60)
        start = monotonic_ns()
        outputs = func(**params)
        end = monotonic_ns()
    return outputs, start, end, os.getpid()


@lru_cache(maxsize=64)
def _file_digest(path, size, mtime_ns):
    digest = sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_digest(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _file_digest(path, stat.st_size, stat.st_mtime_ns)


def _math_libraries():
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return []
    files = set()
    for line in maps.read_text().splitlines():
        *_, file = line.split(maxsplit=5)
        name = Path(file).name
        if name == "libtorch_cpu.so" or ("openblas" in name and ".so" in name):
            files.add(Path(file))
    return sorted(files)


def runtime_identity():
    return {
        "arch": platform.machine(),
        "torch": str(torch.__version__),
        "cpu_model": _cpu_model(),
        "startup_threads": {var: os.getenv(var) for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "libraries": {p.name: file_digest(p) for p in _math_libraries()},
    }


def _cpu_model():
    path = Path("/proc/cpuinfo")
    if not path.exists():
        return platform.processor()
    keys = ("model name", "CPU implementer", "CPU architecture", "CPU variant", "CPU part", "CPU revision", "Features")
    return sorted({line.replace("\t", "") for line in path.read_text().splitlines() if line.startswith(keys)})


def _encode(value):
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    return value


def fixture_key(func, case, role, params, seed, input_dist):
    """Bind qualification to the function, input policy and full call layout."""
    identity = {
        "task": case.rel_path,
        "case": case.get_case_id_str(),
        "role": role,
        "reference": func.__name__,
        "source": file_digest(inspect.getsourcefile(func)),
        "fixture": _encode([case.input_shapes, case.dtypes, case.value_ranges, case.attrs]),
        "arguments": _encode(params),
        "seed": seed,
        "input_dist": input_dist,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def reference_signature(value):
    """Hash tensor payloads without dtype conversion, preserving output structure."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous().reshape(-1)
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": sha256(memoryview(tensor.view(torch.uint8).numpy())).hexdigest(),
        }
    if isinstance(value, (list, tuple)):
        return [reference_signature(item) for item in value]
    if isinstance(value, dict):
        return {name: reference_signature(item) for name, item in value.items()}
    return value


def write_reference_audit(path, case, role, phase, outputs, route):
    record = {
        "case": case.get_case_id_str(), "role": role, "phase": phase,
        "output": reference_signature(outputs), **route,
    }
    payload = (json.dumps(record, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def cpu_budget():
    online = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    available = min(4, online)
    unified = Path("/sys/fs/cgroup/cpu.max")
    if unified.is_file():
        quota, period = unified.read_text().split()
        if quota != "max":
            available = min(available, int(quota) // int(period))
    else:
        for group in ("cpu", "cpu,cpuacct"):
            path = Path("/sys/fs/cgroup") / group
            quota = path / "cpu.cfs_quota_us"
            period = path / "cpu.cfs_period_us"
            if quota.is_file() and period.is_file() and int(quota.read_text()) > 0:
                available = min(available, int(quota.read_text()) // int(period.read_text()))
                break
    return max(1, available)


def _blas_controls():
    for path in _math_libraries():
        if "openblas" not in path.name:
            continue
        lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        for suffix in ("", "64_", "_64_"):
            get = getattr(lib, "openblas_get_num_threads" + suffix, None)
            put = getattr(lib, "openblas_set_num_threads" + suffix, None)
            if get is not None and put is not None:
                get.argtypes, get.restype = [], ctypes.c_int
                put.argtypes, put.restype = [ctypes.c_int], None
                yield get, put
                break


@contextmanager
def math_threads(count, *, blas_count=None):
    """Restore each runtime's thread setting before returning to the evaluator."""
    with _MATH_LOCK:
        torch_threads = torch.get_num_threads()
        controls = [(get, put, get()) for get, put in _blas_controls()]
        try:
            torch.set_num_threads(count)
            blas_count = count if blas_count is None else blas_count
            for get, put, _ in controls:
                put(blas_count)
                if get() != blas_count:
                    raise RuntimeError("OpenBLAS did not accept the reference thread limit")
            yield
        finally:
            torch.set_num_threads(torch_threads)
            for _, put, previous in controls:
                put(previous)


class ArmBf16:
    """Experimental BF16 backend for a qualified OpenBLAS dispatch table."""

    def __init__(self, path, expected_digest, *, core="TSV110"):
        if platform.machine() != "aarch64" or file_digest(path) != expected_digest:
            raise RuntimeError("ARM reference library does not match the qualification")
        if core not in ARM_BF16_CORES:
            raise RuntimeError(f"Unsupported OpenBLAS core for ARM reference route: {core}")
        blas, = [p for p in _math_libraries() if p.name == "libopenblasp-r0-121ca252.3.30.so"]
        if file_digest(blas) != _Q1_TSV110_SHA256:
            raise RuntimeError("Unsupported OpenBLAS build for ARM reference route")
        self.blas = ctypes.CDLL(str(blas), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
        self.kernel = ctypes.CDLL(str(Path(path).resolve()))
        self.kernel.original_bf16_kernel.argtypes = [ctypes.c_void_p]
        self.kernel.original_bf16_kernel.restype = None
        self.kernel.bf16_calls.argtypes = [ctypes.c_int]
        self.kernel.bf16_calls.restype = ctypes.c_uint64
        pointer = ctypes.c_void_p
        self.layout = (pointer * (0x1560 // ctypes.sizeof(pointer))).in_dll(self.blas, f"gotoblas_{core}")
        active = pointer.in_dll(self.blas, "gotoblas")
        self.original = ctypes.cast(getattr(self.blas, f"sbgemm_kernel_{core}"), pointer).value
        indexes = [index for index, address in enumerate(self.layout) if address == self.original]
        if active.value != ctypes.addressof(self.layout) or len(indexes) != 1:
            raise RuntimeError(f"OpenBLAS dispatch did not match the qualified {core} layout")
        self.index = indexes[0]

    @contextmanager
    def activate(self):
        if self.layout[self.index] != self.original:
            raise RuntimeError("OpenBLAS reference dispatch already in use")
        self.kernel.original_bf16_kernel(self.original)
        self.layout[self.index] = ctypes.cast(self.kernel.ordered_bf16, ctypes.c_void_p).value
        try:
            yield self.kernel.bf16_calls
        finally:
            self.layout[self.index] = self.original


def conv3d_output_channels(func, params, arm_calls=None):
    grad = params["grad"]
    filter_size = params["filter_size"]
    channels = grad.shape[1]
    if params["groups"] != 1 or channels != filter_size[0]:
        raise ValueError("Output-channel splitting requires an ungrouped Conv3D fixture")
    step = max(16, ((channels + 63) // 64) * 16)
    ranges = [(first, min(first + step, channels)) for first in range(0, channels, step)]

    def tile(bounds):
        first, last = bounds
        before = tuple(arm_calls(i) for i in (0, 1)) if arm_calls else (0, 0)
        with torch.no_grad():
            output = func(
                **{**params, "grad": grad[:, first:last].contiguous(),
                   "filter_size": (last - first, *filter_size[1:])}
            )
        hits, fallbacks = (tuple(arm_calls(i) - before[i] for i in (0, 1))
                           if arm_calls else (0, 0))
        return output, hits, fallbacks

    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(tile, ranges))
    return (torch.cat([output for output, _, _ in parts], dim=0),
            sum(hits for _, hits, _ in parts), sum(fallbacks for _, _, fallbacks in parts))


class CPUReferenceRouter:
    """One CPU route selector shared by evaluation, retries and trusted cache."""

    def __init__(self, manifest, arm_library="", *, cpu_slots=1):
        with open(manifest, encoding="utf-8") as stream:
            config = json.load(stream)
        if config.get("version") != 1 or not isinstance(config.get("routes"), dict):
            raise ValueError("Unsupported CPU reference route manifest")
        if any(route not in _ROUTES for route in config["routes"].values()):
            raise ValueError("Unsupported CPU reference route")
        pairs = config.get("lstm_pairs", {})
        if not isinstance(pairs, dict) or any(
            not isinstance(plan, dict)
            or not isinstance(plan.get("same_precision"), str)
            or plan.get("threads") not in ([2, 2], [1, 3])
            for plan in pairs.values()
        ):
            raise ValueError("Unsupported paired LSTM reference routes")
        if (config["routes"] or pairs) and config.get("verified") is not True:
            raise ValueError("CPU reference routes require a verified manifest")
        self.runtime_matches = runtime_identity() == config["runtime"]
        self.routes = config["routes"] if self.runtime_matches else {}
        self.lstm_pairs = pairs if self.runtime_matches else {}
        self._pair_pool = None
        if not self.runtime_matches:
            _LOG.warning("CPU reference runtime differs from the qualification; using one math thread")
        self.thread_budget = max(1, cpu_budget() // max(1, cpu_slots))
        self.tsv110 = next(
            (path for path in _math_libraries()
             if path.name == "libopenblasp-r0-121ca252.3.30.so"
             and file_digest(path) == _Q1_TSV110_SHA256),
            None,
        )
        self.arm = None
        if arm_library and self.runtime_matches and "arm_library_sha256" in config:
            try:
                self.arm = ArmBf16(
                    arm_library, config["arm_library_sha256"], core=config.get("arm_blas_core", "TSV110"),
                )
            except (OSError, ValueError, AttributeError, RuntimeError) as exc:
                _LOG.warning("ARM reference route unavailable: %s", exc)

    def run_lstm_pair(self, case, tasks_root, golden, same_precision, seed, input_dist):
        """Return both LSTM results only when the exact joint route is qualified."""
        if not self.lstm_pairs or case.rel_path != _LSTM or self.thread_budget < 4 or seed is None:
            return None
        calls = (golden, same_precision)
        roles = ("golden", "same_precision")
        try:
            keys = [fixture_key(func, case, role, params, seed, input_dist)
                    for (func, params), role in zip(calls, roles, strict=True)]
        except (OSError, TypeError, ValueError):
            return None
        plan = self.lstm_pairs.get(keys[0])
        if plan is None or plan["same_precision"] != keys[1]:
            return None

        # Each worker owns its math runtime so the two calls can set different
        # thread counts without changing the evaluator or the other worker.
        with _MATH_LOCK:
            if self._pair_pool is None:
                context = multiprocessing.get_context("spawn")
                self._pair_pool = ProcessPoolExecutor(
                    max_workers=2, mp_context=context, initializer=_init_pair_worker,
                    initargs=(context.Barrier(2),),
                )
            try:
                futures = [
                    self._pair_pool.submit(
                        _run_pair_worker, tasks_root, case.rel_path, role, params, threads,
                    )
                    for (_, params), role, threads in zip(calls, roles, plan["threads"], strict=True)
                ]
                left, right = (future.result() for future in futures)
            except (BrokenProcessPool, BrokenBarrierError, OSError) as exc:
                _LOG.warning("Paired LSTM workers unavailable for %s: %s", case.get_case_id_str(), exc)
                self.shutdown()
                return None
        overlap_ns = min(left[2], right[2]) - max(left[1], right[1])
        _LOG.info("Paired LSTM %s threads=%s pids=%s overlap_ns=%d",
                  case.get_case_id_str(), plan["threads"], (left[3], right[3]), overlap_ns)
        return left[0], right[0]

    def shutdown(self):
        if self._pair_pool is not None:
            self._pair_pool.shutdown(wait=True, cancel_futures=True)
            self._pair_pool = None

    def bind(self, func, case, role, seed, input_dist, *, audit=None):
        @wraps(func)
        def reference(**params):
            route = "stock_one"
            if self.routes and self.thread_budget == 4 and seed is not None:
                try:
                    key = fixture_key(func, case, role, params, seed, input_dist)
                except (OSError, TypeError, ValueError):
                    key = None
                route = self.routes.get(key, "stock_one")
            if route.startswith("arm_") and self.arm is None:
                route = "stock_one"
            if route in _SPLIT_TASKS and case.rel_path != _SPLIT_TASKS[route]:
                route = "stock_one"
            if route.startswith("conv2d_spatial_") and self.tsv110 is None:
                route = "stock_one"
            started = perf_counter()
            hits = fallbacks = 0
            threads = 4 if route == "resize_rgb_padded" else _STOCK_THREADS.get(route, 1)
            with math_threads(threads):
                if route == "arm_conv3d_output_channels":
                    with self.arm.activate() as counts:
                        output, hits, fallbacks = conv3d_output_channels(func, params, counts)
                    if hits == 0:
                        raise RuntimeError("Qualified ARM reference route did not dispatch")
                elif route == "conv3d_output_channels":
                    output, _, _ = conv3d_output_channels(func, params)
                elif route == "conv2d_spatial_tiles":
                    output = splits.conv2d_spatial_tiles(params, self.tsv110)
                elif route == "conv2d_spatial_aligned":
                    output = splits.conv2d_spatial_tiles(params, self.tsv110, quantum=12)
                elif route == "lstm_aligned":
                    output = splits.lstm_aligned(func, params, math_threads)
                elif route == "sparse_segments":
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        output = func(**{**params, "_segment_pool": pool})
                elif route in _SPLITS:
                    output = _SPLITS[route](func, params)
                else:
                    output = func(**params)
            _LOG.info(
                "CPU reference %s %s route=%s elapsed_s=%.3f arm_calls=%d arm_fallback_calls=%d",
                case.get_case_id_str(), role, route, perf_counter() - started, hits, fallbacks,
            )
            if audit is not None:
                audit.update(route=route, arm_calls=hits, arm_fallback_calls=fallbacks)
            return output

        return reference

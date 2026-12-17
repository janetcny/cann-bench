"""In-case reference splits admitted only by the qualification manifest."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import math

import torch
from torch.nn import functional as F


def _map_tiles(call, tiles):
    def evaluate(tile):
        with torch.no_grad():
            return call(tile)

    with ThreadPoolExecutor(max_workers=4) as workers:
        return list(workers.map(evaluate, tiles))


def conv2d_batches(func, params):
    return torch.cat(_map_tiles(lambda x: func(**{**params, "x": x}), params["x"].split(1)))


def swiglu_rows(func, params):
    return torch.cat(_map_tiles(lambda x: func(**{**params, "input": x}), params["input"].chunk(4)))


def softmax_slices(func, params):
    x = params["x"]
    dim = params["dim"] % x.ndim
    if dim:
        rows = x.reshape(math.prod(x.shape[:dim]), *x.shape[dim:])
        pieces = _map_tiles(lambda tile: func(x=tile, dim=1), rows.chunk(4, dim=0))
        return torch.cat(pieces, dim=0).reshape(x.shape)
    rows = x.reshape(x.shape[0], -1)
    step = max(128, (rows.shape[1] // 512) * 128)
    cuts = (0, step, 2 * step, 3 * step, rows.shape[1])
    tiles = [rows[:, first:last].contiguous() for first, last in zip(cuts, cuts[1:])]
    pieces = _map_tiles(lambda tile: func(x=tile, dim=0), tiles)
    return torch.cat(pieces, dim=1).reshape(x.shape)


def softmax_lanes(func, params):
    x = params["x"]
    axis = params["dim"] % x.ndim
    leading, trailing = math.prod(x.shape[:axis]), math.prod(x.shape[axis + 1:])
    source = x.reshape(leading, x.shape[axis], trailing)
    width = 4
    vector_end = trailing - trailing % width

    def lane(index):
        column = source[:, :, index:index + 1].contiguous()
        if index < vector_end:
            column = column.expand(-1, -1, width).contiguous()
        return func(x=column, dim=1)[:, :, :1]

    return torch.cat(_map_tiles(lane, range(trailing)), dim=-1).reshape(x.shape)


def resize_rgb_padded(func, params):
    x = params["x"]
    padding = 4
    expanded = torch.empty(
        (x.shape[0], x.shape[1] + padding, *x.shape[2:]),
        dtype=x.dtype, device=x.device, memory_format=torch.channels_last,
    )
    expanded[:, :padding].zero_()
    expanded[:, padding:].copy_(x)
    mean = F.pad(params["mean"], (padding, 0))
    std = F.pad(params["std"], (padding, 0), value=1)
    return func(**{**params, "x": expanded, "mean": mean, "std": std})[:, padding:].contiguous()


def cross_entropy_ordered(func, params):
    x, target = params["input"], params["target"]
    reduction = params.get("reduction", "mean")
    step = max(1, x.shape[0] // 4)
    bounds = [0, *(i * step for i in (1, 2, 3) if i * step < x.shape[0]), x.shape[0]]
    spans = list(zip(bounds, bounds[1:]))
    probs = torch.cat(_map_tiles(lambda span: F.log_softmax(
        x[span[0]:span[1]], dim=1, dtype=x.dtype), spans))
    if target.shape != x.shape:
        return F.nll_loss(
            probs, target.to(torch.int64), reduction=reduction,
            ignore_index=params.get("ignore_index", -100),
        )
    values = torch.cat(_map_tiles(lambda span: (
        probs[span[0]:span[1]] * target[span[0]:span[1]]), spans))
    if reduction == "none":
        return -values.sum(dim=1)
    total = -values.sum()
    return total / (x.numel() // x.shape[1]) if reduction == "mean" else total


def grouped_experts(func, params):
    x, weight = params["x"], params["weight"]
    bias = params.get("bias")
    ends = params["group_list"]
    ends = ends.tolist() if isinstance(ends, torch.Tensor) else list(ends)
    starts = [0, *ends[:-1]]

    def part(index):
        start, end = starts[index], ends[index]
        return func(
            **{**params, "x": x[start:end], "weight": weight[index:index + 1],
               "bias": None if bias is None else bias[index:index + 1],
               "group_list": [end - start], "split_item": 0}
        )[0]

    chunks = _map_tiles(part, range(len(ends)))
    return chunks if params.get("split_item", 0) in (0, 1) else [torch.cat(chunks)]


@lru_cache(maxsize=3)
def _gemm(path, dtype):
    blas = ctypes.CDLL(str(path))
    fn = getattr(blas, {torch.bfloat16: "sbgemm_", torch.float32: "sgemm_", torch.float64: "dgemm_"}[dtype])
    integer = ctypes.POINTER(ctypes.c_int)
    scalar_type = ctypes.c_double if dtype == torch.float64 else ctypes.c_float
    scalar = ctypes.POINTER(scalar_type)
    pointer = ctypes.c_void_p
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, integer, integer, integer,
                   scalar, pointer, integer, pointer, integer, scalar, pointer, integer]
    fn.restype = None
    return fn, scalar_type


def conv2d_spatial_tiles(params, blas_path, *, quantum=None):
    x, weight, bias = (params[name] for name in ("x", "filter", "bias"))
    strides, pads, dilations = (params[name] for name in ("strides", "pads", "dilations"))
    kernel = weight.shape[-2:]
    padded = (x.shape[-2] + pads[0] + pads[1], x.shape[-1] + pads[2] + pads[3])
    height, width = [(size - dilation * (k - 1) - 1) // stride + 1
                     for size, dilation, k, stride in zip(padded, dilations, kernel, strides)]
    if pads[0] == pads[1] and pads[2] == pads[3]:
        padding = (pads[0], pads[2])
    else:
        x = F.pad(x, (pads[2], pads[3], pads[0], pads[1]))
        padding = 0
    cols = F.unfold(x, kernel, dilation=dilations, padding=padding, stride=strides).contiguous()
    weight = weight.flatten(1).contiguous()
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    offset = bias.to(dtype) if bias is not None else torch.zeros(weight.shape[0], dtype=dtype)
    output = offset.view(1, -1, 1).expand(x.shape[0], weight.shape[0], cols.shape[-1]).contiguous()
    blas, scalar = _gemm(blas_path, x.dtype)

    def part(bounds):
        batch, first, last = bounds
        a = cols[batch, :, first:last].contiguous()
        c = output[batch, :, first:last].contiguous()
        k, m = (ctypes.c_int(value) for value in a.shape)
        n = ctypes.c_int(weight.shape[0])
        one = scalar(1)
        ref = ctypes.byref
        blas(b"N", b"N", ref(m), ref(n), ref(k), ref(one), a.data_ptr(),
             ref(m), weight.data_ptr(), ref(k), ref(one), c.data_ptr(), ref(m))
        output[batch, :, first:last].copy_(c)

    if quantum is None:
        interior = (3840, 7680, 11520)
    else:
        step = max(quantum, (cols.shape[-1] // 4 // quantum) * quantum)
        interior = (step, 2 * step, 3 * step)
    cuts = [0, *(cut for cut in interior if cut < cols.shape[-1]), cols.shape[-1]]
    _map_tiles(part, ((batch, first, last) for batch in range(x.shape[0])
                      for first, last in zip(cuts, cuts[1:])))
    return output.to(x.dtype).reshape(x.shape[0], weight.shape[0], height, width)


def lstm_aligned(func, params, math_threads):
    source = params["x"]
    x = source.float()
    steps, batch, _ = x.shape
    remainder = batch % 6
    period = 6 // math.gcd(remainder, 6)
    prefix = steps - steps % period
    if not prefix:
        return func(**params)
    padding = (-batch) % 12
    h0, c0 = params.get("h0"), params.get("c0")

    def initial(value):
        return None if value is None else F.pad(value.float(), (0, 0, 0, padding))

    def forward(value, h, c):
        return func(**{**params, "x": value, "h0": h, "c0": c})

    # Only the aligned bulk uses four intra-op threads. The tail retains
    # the width and reduction order of the original one-thread call.
    with math_threads(4, blas_count=1):
        y, h, c = forward(F.pad(x[:prefix], (0, 0, 0, padding)), initial(h0), initial(c0))
    y, h, c = (value[:, :batch].contiguous() for value in (y, h, c))
    if remainder:
        tail_h = None if h0 is None else h0[:, -remainder:].float().contiguous()
        tail_c = None if c0 is None else c0[:, -remainder:].float().contiguous()
        with torch.random.fork_rng(devices=[]):
            yt, ht, ct = forward(x[:prefix, -remainder:].contiguous(), tail_h, tail_c)
        y[:, -remainder:] = yt
        h[:, -remainder:] = ht
        c[:, -remainder:] = ct
    if prefix < steps:
        with torch.random.fork_rng(devices=[]):
            tail, h, c = forward(x[prefix:], h, c)
        y = torch.cat((y, tail))
    return tuple(value.to(source.dtype) for value in (y, h, c))

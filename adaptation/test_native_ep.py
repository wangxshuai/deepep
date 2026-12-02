"""Exercise the expanded BF16 EP path used by DeepInfer on a single node."""
import argparse
import json
import math
import os
from datetime import timedelta
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
import torch.distributed as dist


LOCAL_EXPERTS = 48
TOPK = 6
ALIGNMENT = 128


def make_inputs(case, rows, world, hidden):
    inputs = []
    for source in range(world):
        size = 0 if case == "empty" or (case == "uneven" and source == 0) else rows
        if case == "uneven" and source > 0:
            size = max(1, size - source)
        generator = torch.Generator().manual_seed(900 + source)
        x = torch.randn((size, hidden), generator=generator).to(torch.bfloat16)
        t = torch.arange(size)[:, None]
        j = torch.arange(TOPK)[None, :]
        if case == "local":
            dest = torch.full((size, TOPK), source, dtype=torch.int64)
        elif case == "sparse":
            dest = (source + j % 2).expand(size, TOPK) % world
        elif case in ("skew", "shifted"):
            dest = torch.full((size, TOPK), 0 if case == "skew" else world - 1, dtype=torch.int64)
        else:
            dest = (source + t + j) % world
        indices = dest * LOCAL_EXPERTS + (t + j * 7 + source) % LOCAL_EXPERTS
        if case == "random":
            first = torch.randint(world * LOCAL_EXPERTS, (size, 1), generator=generator)
            indices = (first + j * 67) % (world * LOCAL_EXPERTS)
        if case == "one_expert":
            indices = torch.where(j.expand(size, TOPK) == 0, source * LOCAL_EXPERTS, -1)
        if case == "invalid":
            indices.fill_(-1)
        if case == "uneven":
            indices[::2, -2:] = -1
        weights = (1 + (source * rows + t) * TOPK + j).float() / (world * rows * TOPK + 1)
        weights = torch.where(indices >= 0, weights, 0.0)
        bias = torch.randn((size, hidden), generator=generator).mul_(0.125).to(torch.bfloat16)
        inputs.append((x, indices, weights, bias))
    return inputs


def dispatch(buffer, x, indices, weights, stats, capacity, world, *, prefill, previous_event=None):
    return buffer.dispatch(
        x=x,
        topk_idx=indices,
        topk_weights=weights,
        cumulative_local_expert_recv_stats=stats,
        num_experts=world * LOCAL_EXPERTS,
        num_max_tokens_per_rank=capacity,
        expert_alignment=ALIGNMENT,
        previous_event=previous_event,
        async_with_compute_stream=True,
        allocate_on_comm_stream=previous_event is not None,
        do_cpu_sync=prefill,
        do_expand=True,
        use_tma_aligned_col_major_sf=True,
        defer_epilogue=True,
    ).current_stream_wait()


def combine(buffer, expert_output, bias, handle):
    return buffer.combine(
        x=expert_output,
        handle=handle,
        bias=bias,
        previous_event=buffer.capture(),
        async_with_compute_stream=True,
        allocate_on_comm_stream=True,
        defer_epilogue=True,
    ).current_stream_wait()


def expert_scale(expert):
    return 1.0 + (expert % 7) * 0.125


def check_case(buffer, case, rows, rank, world, args):
    inputs = make_inputs(case, rows, world, args.hidden)
    x, indices, weights, bias = (tensor.cuda() for tensor in inputs[rank])
    if case == "offset_view":
        offset = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)[1:].view_as(x)
        x = offset.copy_(x)
    stats = torch.zeros(LOCAL_EXPERTS, device="cuda", dtype=torch.int32)
    expanded, returned_ids, route_weights, handle = dispatch(
        buffer, x, indices, weights, stats, args.capacity, world,
        prefill=rows != 1, previous_event=buffer.capture() if case == "shifted" else None,
    )
    assert returned_ids is None
    assert expanded.dtype == torch.bfloat16 and expanded.shape[1:] == (args.hidden,)
    assert route_weights.dtype == torch.float32
    assert route_weights.shape == expanded.shape[:1]
    actual_x, actual_weights = expanded.cpu(), route_weights.cpu()
    expected_counts = []
    actual_ends = handle.psum_num_recv_tokens_per_expert.cpu().tolist()
    scaled = torch.zeros_like(expanded)
    start = 0
    for local_expert in range(LOCAL_EXPERTS):
        expert = rank * LOCAL_EXPERTS + local_expert
        matched_x, matched_weights = [], []
        for source_x, source_indices, source_weights, _ in inputs:
            tokens, routes = torch.where(source_indices == expert)
            matched_x.append(source_x[tokens])
            matched_weights.append(source_weights[tokens, routes])
        expected_x, expected_weights = torch.cat(matched_x), torch.cat(matched_weights)
        count = len(expected_x)
        end = start + count
        padded_end = start + math.ceil(count / ALIGNMENT) * ALIGNMENT
        expected_counts.append(count)
        assert actual_ends[local_expert] == end, (case, local_expert, actual_ends[local_expert], end)
        actual_order = actual_weights[start:end].argsort()
        expected_order = expected_weights.argsort()
        torch.testing.assert_close(actual_weights[start:end][actual_order], expected_weights[expected_order], rtol=0, atol=0)
        torch.testing.assert_close(actual_x[start:end][actual_order], expected_x[expected_order], rtol=0, atol=0)
        assert torch.count_nonzero(actual_weights[end:padded_end]).item() == 0
        assert torch.count_nonzero(actual_x[end:padded_end]).item() == 0
        scaled[start:end] = (expanded[start:end].float() * expert_scale(expert)).to(torch.bfloat16)
        start = padded_end
    assert expanded.shape[0] == start
    assert stats.cpu().tolist() == expected_counts

    # The model applies routing weights to expert results before issuing combine.
    for first in range(0, len(scaled), 256):
        values = scaled[first : first + 256]
        values.copy_(values.float() * route_weights[first : first + 256, None])
    if rows >= 1024:
        # CPU reference checks can delay the rank receiving a skewed batch.
        # Align ranks before combine to keep that latency outside GPU peer waits.
        dist.barrier()
    combined, combined_weights = combine(buffer, scaled, bias, handle)
    assert combined_weights is None
    cpu_x, cpu_indices, cpu_weights, cpu_bias = inputs[rank]
    expected = cpu_bias.float()
    for route in range(TOPK):
        experts = cpu_indices[:, route]
        scales = torch.where(experts >= 0, expert_scale(experts), 0.0)
        values = (cpu_x.float() * scales[:, None]).to(torch.bfloat16).float()
        expected += (values * cpu_weights[:, route, None]).to(torch.bfloat16).float()
    torch.testing.assert_close(combined.cpu(), expected.to(torch.bfloat16), rtol=0.01, atol=0.015625)


def percentile(values, p):
    values = sorted(values)
    return round(values[math.ceil(len(values) * p) - 1], 3)


def benchmark(buffer, case, rows, rank, world, args, *, variant, comparison):
    x, indices, weights, bias = (tensor.cuda() for tensor in make_inputs(case, rows, world, args.hidden)[rank])

    stats = torch.zeros(LOCAL_EXPERTS, device="cuda", dtype=torch.int32)

    def step(events=None):
        if events is not None:
            events[0].record()
        start = perf_counter_ns()
        expanded, _, _, handle = dispatch(
            buffer, x, indices, weights, stats, args.capacity, world, prefill=rows != 1
        )
        dispatch_host = (perf_counter_ns() - start) / 1000
        if events is not None:
            events[1].record()
        if events is not None:
            events[2].record()
        # Combine consumes BF16 rows in the expanded layout. Measure communication
        # with those rows directly and leave expert arithmetic to the correctness test.
        combine(buffer, expanded, bias, handle)
        if events is not None:
            events[3].record()
        return dispatch_host

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    timing = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(args.iters)]
    # Create event handles before the measured region.
    for events in timing:
        for event in events:
            event.record()
    torch.cuda.synchronize()
    host = [step(events) for events in timing]
    torch.cuda.synchronize()
    local = []
    for dispatch_host, (start, dispatched, combined_start, end) in zip(host, timing, strict=True):
        dispatch_stream = start.elapsed_time(dispatched) * 1000
        combine_stream = combined_start.elapsed_time(end) * 1000
        local.append([dispatch_host, dispatch_stream, combine_stream, dispatch_stream + combine_stream])
    worst = torch.tensor(local, device="cuda")
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    if rank == 0:
        metrics = {
            "variant": variant, "comparison": comparison, "case": case, "rows": rows,
            "ranks": world, "iterations": args.iters,
        }
        names = ("dispatch_host_us", "dispatch_stream_us", "combine_stream_us", "pair_stream_us")
        for key, values in zip(names, worst.cpu().T.tolist(), strict=True):
            metrics[key] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
        print("EP_BENCH " + json.dumps(metrics), flush=True)


def token_counts(value):
    try:
        counts = sorted({int(part) for part in value.split(",")})
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated positive token counts") from error
    if not counts or counts[0] < 1:
        raise argparse.ArgumentTypeError("Token counts must be positive")
    return counts


def library_variant(value):
    name, separator, location = value.partition("=")
    path = Path(location).resolve()
    if not name or not separator or not path.is_file():
        raise argparse.ArgumentTypeError("Expected NAME=/path/to/an/existing/library.so")
    return name, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--tokens", type=token_counts, help="Comma-separated token counts up to capacity")
    parser.add_argument("--iters", type=int, default=0, help="Timed iterations per benchmark case")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=1, help="Repeat paired timing in reversed order")
    parser.add_argument("--variant", type=library_variant, action="append", default=[],
                        help="NAME=/path/library.so. The first library is the reference for each remaining one")
    parser.add_argument("--deepinfer-adapter", action="store_true", help="Import the adapter used by DeepInfer")
    args = parser.parse_args()
    if args.capacity < 1 or args.hidden < 2 or args.hidden % 2 or min(args.iters, args.warmup) < 0 or args.rounds < 1:
        parser.error("Use positive capacity, even hidden size, nonnegative iterations, and positive rounds")
    if args.tokens and args.tokens[-1] > args.capacity:
        parser.error("Token counts must not exceed capacity")
    if len({name for name, _ in args.variant}) != len(args.variant):
        parser.error("Library variant names must be unique")

    from deepep_dtk import native_ep

    if args.deepinfer_adapter:
        from deepinfer.model_executor.parallel_utils.dtk_native_ep import EPBuffer
    else:
        EPBuffer = native_ep.EPBuffer

    torch.set_num_threads(1)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=240))
    rank, world = dist.get_rank(), dist.get_world_size()

    tokens = args.tokens or sorted({
        n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, args.capacity) if n <= args.capacity
    })
    short = min(17, args.capacity)
    largest = tokens[-1]
    checks = [
        ("empty", 0), ("invalid", short), ("uneven", short), ("local", short),
        ("offset_view", short), ("skew", largest), ("shifted", 1),
        ("random", largest), ("sparse", short),
    ]
    checks.extend(("balanced", n) for n in tokens)
    checks.extend(("one_expert", n) for n in (127, 128, 129) if n <= args.capacity)

    skew_sizes = sorted({tokens[0], min(32, largest), min(128, largest), largest})
    timings = [("balanced", n) for n in tokens]
    timings.extend(("skew", n) for n in skew_sizes)
    timings.extend([("sparse", min(8, largest)), ("random", largest)])

    def create(path):
        if path is None:
            return EPBuffer(dist.group.WORLD, args.capacity, args.hidden, TOPK)
        library = native_ep._open_library(path)
        with patch.object(native_ep, "_library", return_value=library):
            return EPBuffer(dist.group.WORLD, args.capacity, args.hidden, TOPK)

    def validate(name, buffer):
        for case, rows in checks:
            check_case(buffer, case, rows, rank, world, args)
            if rank == 0:
                print(f"EP_CHECK_PASS variant={name} ranks={world} case={case} rows={rows}", flush=True)
        dist.barrier()

    reference, *candidates = args.variant or [("native", None)]
    ref_name, ref_path = reference
    ref_buffer = create(ref_path)
    validate(ref_name, ref_buffer)
    if not candidates and args.iters:
        for case, rows in timings:
            benchmark(ref_buffer, case, rows, rank, world, args, variant=ref_name, comparison=ref_name)
    for name, path in candidates:
        if rank == 0:
            print(f"EP_VARIANT_START {name}", flush=True)
        candidate = create(path)
        validate(name, candidate)
        for repetition in range(args.rounds):
            for case_index, (case, rows) in enumerate(timings if args.iters else []):
                pair = [(ref_name, ref_buffer), (name, candidate)]
                if (case_index + repetition) % 2:
                    pair.reverse()
                for variant, buffer in pair:
                    benchmark(buffer, case, rows, rank, world, args, variant=variant,
                              comparison=f"{name}-{repetition + 1}")
        candidate.destroy()
        if rank == 0:
            print(f"EP_VARIANT_PASS {name}", flush=True)
    ref_buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

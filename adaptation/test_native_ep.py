"""Exercise the expanded BF16 EP path used by DeepInfer on a single node."""
import argparse
import json
import math
import os
from datetime import timedelta
from time import perf_counter_ns

import torch
import torch.distributed as dist


LOCAL_EXPERTS = 48
TOPK = 6
ALIGNMENT = 128


def make_inputs(case, rows, world, hidden):
    inputs = []
    for source in range(world):
        size = 0 if case == "empty" or case == "uneven" and source == 0 else rows
        if case == "uneven" and source > 0:
            size = max(1, size - source)
        generator = torch.Generator().manual_seed(900 + source)
        x = torch.randn((size, hidden), generator=generator).to(torch.bfloat16)
        t = torch.arange(size)[:, None]
        j = torch.arange(TOPK)[None, :]
        if case == "local":
            dest = torch.full((size, TOPK), source, dtype=torch.int64)
        elif case in ("skew", "shifted"):
            dest = torch.full((size, TOPK), 0 if case == "skew" else world - 1, dtype=torch.int64)
        else:
            dest = (source + t + j) % world
        indices = dest * LOCAL_EXPERTS + (t + j * 7 + source) % LOCAL_EXPERTS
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
    weighted = (scaled.float() * route_weights[:, None]).to(torch.bfloat16)
    combined, combined_weights = combine(buffer, weighted, bias, handle)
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


def benchmark(buffer, case, rows, rank, world, args):
    x, indices, weights, bias = (tensor.cuda() for tensor in make_inputs(case, rows, world, args.hidden)[rank])

    stats = torch.zeros(LOCAL_EXPERTS, device="cuda", dtype=torch.int32)

    def step(events=None):
        if events is not None:
            events[0].record()
        start = perf_counter_ns()
        expanded, _, route_weights, handle = dispatch(
            buffer, x, indices, weights, stats, args.capacity, world, prefill=rows != 1
        )
        dispatch_host = (perf_counter_ns() - start) / 1000
        if events is not None:
            events[1].record()
        weighted = (expanded.float() * route_weights[:, None]).to(torch.bfloat16)
        if events is not None:
            events[2].record()
        combine(buffer, weighted, bias, handle)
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
        metrics = {"case": case, "rows": rows, "ranks": world, "iterations": args.iters}
        names = ("dispatch_host_us", "dispatch_stream_us", "combine_stream_us", "pair_stream_us")
        for key, values in zip(names, worst.cpu().T.tolist(), strict=True):
            metrics[key] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
        print("EP_BENCH " + json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--iters", type=int, default=0, help="Timed iterations per benchmark case")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--deepinfer-adapter", action="store_true", help="Import the adapter used by DeepInfer")
    args = parser.parse_args()
    if args.capacity < 1 or args.hidden < 2 or args.hidden % 2 or args.iters < 0 or args.warmup < 0:
        parser.error("Use positive capacity, positive even hidden size, and nonnegative iterations")

    if args.deepinfer_adapter:
        from deepinfer.model_executor.parallel_utils.dtk_native_ep import EPBuffer
    else:
        from deepep_dtk.native_ep import EPBuffer

    torch.set_num_threads(1)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    rank, world = dist.get_rank(), dist.get_world_size()
    short = min(17, args.capacity)
    buffer = EPBuffer(dist.group.WORLD, args.capacity, args.hidden, TOPK)
    cases = [
        ("balanced", 1), ("skew", short), ("shifted", short), ("empty", 1),
        ("invalid", short), ("uneven", short), ("local", short),
        ("balanced", args.capacity), ("skew", args.capacity), ("shifted", 1),
    ]
    for case, rows in cases:
        check_case(buffer, case, rows, rank, world, args)
        dist.barrier()
        if rank == 0:
            print(f"EP_CHECK_PASS ranks={world} case={case} rows={rows}", flush=True)
    if args.iters:
        for case, rows in [
            ("balanced", 1), ("skew", 1), ("balanced", short),
            ("balanced", args.capacity), ("skew", args.capacity),
        ]:
            benchmark(buffer, case, rows, rank, world, args)
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

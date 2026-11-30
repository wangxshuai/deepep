"""Experimental single-node HIP expanded EP: Triton layouts + RCCL all-to-all.

Not a port of the upstream PTX kernels. Fixed-capacity transfers deliberately
favor a small auditable correctness backend over production bandwidth efficiency.
No activations, routing payloads, or expert outputs are exchanged through the CPU.
"""

from dataclasses import dataclass
import torch
import torch.distributed as dist
import triton
import triton.language as tl


class Event:
    def __init__(self):
        self.event = torch.cuda.Event()
        self.event.record()

    def current_stream_wait(self):
        self.event.wait()


class Result:
    def __init__(self, value):
        self.value = value
        self.event = Event()
        self.hook = None

    def current_stream_wait(self, *args, **kwargs):
        self.event.current_stream_wait()
        if self.hook is not None:
            hook, self.hook = self.hook, None
            hook()
        return self.value

    def register_hook_after_wait(self, hook):
        if self.hook is not None:
            raise RuntimeError("Only one wait hook is supported")
        self.hook = hook

    def __call__(self, *args, **kwargs):
        self.current_stream_wait()
        return self


@triton.jit
def _count(IDX, COUNT, R: tl.constexpr, LO: tl.constexpr, LE: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(IDX + r, r < R, other=-1) - LO
    tl.atomic_add(COUNT + e, 1, (r < R) & (e >= 0) & (e < LE))


@triton.jit
def _prefix(COUNT, START, END, E: tl.constexpr, ALIGN: tl.constexpr, B: tl.constexpr):
    e = tl.arange(0, B)
    count = tl.load(COUNT + e, e < E, other=0)
    padded = tl.cdiv(count, ALIGN) * ALIGN
    start = tl.cumsum(padded, 0) - padded
    tl.store(START + e, start, e < E)
    tl.store(END + e, start + count, e < E)


@triton.jit
def _expand(
    X,
    IDX,
    W,
    START,
    COUNTER,
    Y,
    WY,
    DEST,
    R: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    LO: tl.constexpr,
    LE: tl.constexpr,
    B: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(IDX + route) - LO
    col = tl.arange(0, B)
    if expert >= 0 and expert < LE:
        offset = tl.atomic_add(COUNTER + expert, 1)
        dst = tl.load(START + expert) + offset
        x = tl.load(X + (route // K) * H + col, col < H, other=0)
        tl.store(Y + dst * H + col, x, col < H)
        tl.store(WY + dst, tl.load(W + route))
        tl.store(DEST + route, dst)
    else:
        tl.store(DEST + route, -1)


@triton.jit
def _collapse(Y, DEST, SEND, K: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    token = tl.program_id(0)
    block = tl.program_id(1)
    col = block * B + tl.arange(0, B)
    result = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        dst = tl.load(DEST + token * K + j)
        result += tl.load(Y + tl.maximum(dst, 0) * H + col, (dst >= 0) & (col < H), other=0).to(tl.float32)
    tl.store(SEND + token * H + col, result, col < H)


@triton.jit
def _reduce(
    RECV,
    BIAS0,
    BIAS1,
    OUT,
    N: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    WORLD: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    value = tl.full((B,), 0, tl.float32)
    for rank in tl.static_range(WORLD):
        value += tl.load(RECV + (rank * N + row) * H + c, c < H, other=0)
    if NB > 0:
        value += tl.load(BIAS0 + row * H + c, c < H, other=0).to(tl.float32)
    if NB > 1:
        value += tl.load(BIAS1 + row * H + c, c < H, other=0).to(tl.float32)
    tl.store(OUT + row * H + c, value, c < H)


@dataclass
class Handle:
    owner: object
    destinations: torch.Tensor
    psum_num_recv_tokens_per_expert: torch.Tensor
    input_shape: tuple
    expanded_size: int
    k: int


class EPBuffer:
    backend_name = "dtk-source-rccl-expanded"

    def __init__(self, group, num_max_tokens_per_rank, hidden, num_topk=0, **kwargs):
        if torch.version.hip is None or dist.get_backend(group) != "nccl":
            raise RuntimeError("This source backend requires HIP PyTorch and RCCL/NCCL")
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.world not in (2, 4, 8):
            raise NotImplementedError("Single-node groups of 2/4/8 ranks only")
        self.capacity = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_bytes = self.get_buffer_size_hint(group, num_max_tokens_per_rank, hidden, num_topk)
        self.closed = False

    @staticmethod
    def get_buffer_size_hint(group, num_max_tokens_per_rank, hidden, num_topk=0, **kwargs):
        return group.size() * num_max_tokens_per_rank * (hidden * 8 + num_topk * 16)

    @staticmethod
    def get_theoretical_num_sms(**kwargs):
        return 0  # no persistent communication-SM reservation

    def capture(self):
        return Event()

    def dispatch(
        self,
        x,
        topk_idx=None,
        topk_weights=None,
        handle=None,
        num_experts=None,
        expert_alignment=1,
        previous_event=None,
        defer_epilogue=False,
        do_expand=False,
        cumulative_local_expert_recv_stats=None,
        **kwargs
    ):
        if self.closed:
            raise RuntimeError("EP buffer destroyed")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Experimental source backend requires eager execution")
        if handle is not None or not do_expand or not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            raise NotImplementedError("Uncached expanded BF16 dispatch only")
        if num_experts is None or num_experts % self.world or expert_alignment < 1:
            raise ValueError("Invalid expert count/alignment")
        m, h = x.shape
        if m > self.capacity or h != self.hidden or not x.is_contiguous():
            raise ValueError("Input exceeds capacity or has unsupported layout")
        if (
            topk_idx is None
            or topk_weights is None
            or topk_idx.ndim != 2
            or topk_idx.shape != topk_weights.shape
            or topk_idx.shape[0] != m
            or topk_idx.dtype != torch.int64
            or topk_weights.dtype != torch.float32
            or any(t.device != x.device or not t.is_contiguous() for t in (topk_idx, topk_weights))
        ):
            raise ValueError("Routing payload mismatch")
        if previous_event is not None:
            previous_event.current_stream_wait()
        k = topk_idx.shape[1]
        n = self.capacity
        # Every rank uses the same padded collective shape, including empty ranks.
        pad_x = x.new_zeros((n, h))
        pad_x[:m].copy_(x)
        pad_i = topk_idx.new_full((n, k), -1)
        pad_i[:m].copy_(topk_idx)
        pad_w = topk_weights.new_zeros((n, k))
        pad_w[:m].copy_(topk_weights)
        received = []
        for value in (pad_x, pad_i, pad_w):
            send = value.unsqueeze(0).expand(self.world, *value.shape).contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, group=self.group)
            received.append(recv)
        rx, ri, rw = received
        le = num_experts // self.world
        counts = torch.zeros(le, device=x.device, dtype=torch.int32)
        routes = self.world * n * k
        _count[(triton.cdiv(routes, 256),)](ri, counts, routes, self.rank * le, le, 256)
        # Only small expert-count metadata crosses to the host, to size outputs.
        debug_mode = torch.cuda.get_sync_debug_mode()
        try:
            if debug_mode:
                torch.cuda.set_sync_debug_mode(0)
            host_counts = counts.cpu().tolist()
        finally:
            if debug_mode:
                torch.cuda.set_sync_debug_mode(debug_mode)
        size = sum(triton.cdiv(count, expert_alignment) * expert_alignment for count in host_counts)
        starts_gpu = torch.empty_like(counts)
        end_gpu = torch.empty_like(counts)
        _prefix[(1,)](counts, starts_gpu, end_gpu, le, expert_alignment, triton.next_power_of_2(le))
        counter = torch.zeros_like(counts)
        y = x.new_zeros((size, h))
        wy = topk_weights.new_zeros(size)
        destinations = topk_idx.new_empty(routes)
        _expand[(routes,)](
            rx,
            ri,
            rw,
            starts_gpu,
            counter,
            y,
            wy,
            destinations,
            routes,
            k,
            h,
            self.rank * le,
            le,
            triton.next_power_of_2(h),
        )
        if cumulative_local_expert_recv_stats is not None:
            cumulative_local_expert_recv_stats.add_(
                counts.to(cumulative_local_expert_recv_stats.dtype).view_as(cumulative_local_expert_recv_stats)
            )
        adapted = Handle(self, destinations, end_gpu, tuple(x.shape), size, k)
        values = (y, None, wy, adapted)
        return Result(values) if defer_epilogue else (*values, Result(()))

    def combine(self, x, handle, bias=None, previous_event=None, defer_epilogue=False, topk_weights=None, **kwargs):
        if self.closed or handle.owner is not self or x.shape != (handle.expanded_size, self.hidden):
            raise ValueError("Invalid combine handle")
        if topk_weights is not None:
            raise NotImplementedError("Routing weights must be applied by the expert activation")
        if previous_event is not None:
            previous_event.current_stream_wait()
        n, h = self.capacity, self.hidden
        send = torch.empty((self.world, n, h), device=x.device, dtype=torch.float32)
        _collapse[(self.world * n, triton.cdiv(h, 256))](x, handle.destinations, send, handle.k, h, 256)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        biases = [] if bias is None else list(bias if isinstance(bias, tuple) else (bias,))
        if len(biases) > 2 or any(
            t.shape != handle.input_shape or t.device != x.device or not t.is_contiguous() for t in biases
        ):
            raise ValueError("At most two contiguous combine biases supported")
        out = torch.empty(handle.input_shape, device=x.device, dtype=x.dtype)
        if len(out):
            _reduce[(len(out), triton.cdiv(h, 256))](
                recv,
                biases[0] if biases else x,
                biases[1] if len(biases) > 1 else x,
                out,
                n,
                len(out),
                h,
                self.world,
                len(biases),
                256,
            )
        values = (out, None)
        return Result(values) if defer_epilogue else (*values, Result(()))

    def destroy(self):
        self.closed = True

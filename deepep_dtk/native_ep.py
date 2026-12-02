"""Experimental eager EP adapter for the HIP IPC kernels in native_ep.hip."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from .ep import Event, Result

P, I, U = C.c_void_p, C.c_int, C.c_uint


@lru_cache(maxsize=1)
def _library():
    return _open_library(Path(__file__).with_name("libdeepep_dtk_native.so"))


def _open_library(path):
    lib = C.CDLL(str(path))
    signatures = {
        "ep_ipc_size": [],
        "ep_create": [P, P, I, I, I, I, I],
        "ep_open": [P, I, P],
        "ep_close_peers": [P],
        "ep_destroy": [P],
        "ep_layout": [P, P, U, I, I, I] + [P] * 7,
        "ep_expand": [P] * 7 + [I, I],
        "ep_combine": [P, P, U, I, I, I] + [P] * 8,
    }
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, I
    return lib


@dataclass(frozen=True)
class Handle:
    indices: torch.Tensor
    psum_num_recv_tokens_per_expert: torch.Tensor
    expanded_size: int
    experts: int
    max_rows: int


class EPBuffer:
    backend_name = "dtk-native-hip-ipc"

    def __init__(self, group, num_max_tokens_per_rank, hidden, num_topk=0, **kwargs):
        if torch.version.hip is None or kwargs.get("use_fp8_dispatch"):
            raise NotImplementedError("Native IPC requires HIP and BF16 dispatch")
        self.group = group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.cap, self.k, self.hidden = num_max_tokens_per_rank, num_topk, hidden
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_bytes = self.get_buffer_size_hint(group, self.cap, hidden, self.k)
        self._active = self._stream = None
        self._epoch = 0
        self._lib = _library()
        self._state = P()
        ipc = C.create_string_buffer(self._lib.ep_ipc_size())
        status = self._lib.ep_create(C.byref(self._state), ipc, self.rank, self.world, self.cap, hidden, self.k)
        handles = [None] * self.world
        # One-time rendezvous for handles only. No activation uses the process group.
        dist.all_gather_object(handles, (status, ipc.raw), group=group)
        if any(code != 0 for code, _ in handles):
            if self._state:
                self._call("ep_destroy", self._state)
            raise RuntimeError(f"Native EP allocation failed, HIP statuses {[code for code, _ in handles]}")
        local_error = None
        try:
            for rank, (_, handle) in enumerate(handles):
                if rank != self.rank:
                    self._call("ep_open", self._state, rank, C.create_string_buffer(handle))
        except RuntimeError as exc:
            local_error = exc
        failed = torch.tensor(int(local_error is not None), device=self.device)
        dist.all_reduce(failed, group=group)
        if failed.item():
            self.destroy()
            raise RuntimeError("Could not map HIP IPC buffers across all EP ranks") from local_error
        self._ordinal = torch.empty(self.world * self.cap * self.k, dtype=torch.int32, device=self.device)
        self._counts = torch.empty(256, dtype=torch.int32, device=self.device)
        self._sizes = torch.empty(2, dtype=torch.int32, device=self.device)

    def _call(self, fn, *args):
        status = getattr(self._lib, fn)(*args)
        if status:
            raise RuntimeError(f"{fn} failed with HIP status {status}")

    @staticmethod
    def get_buffer_size_hint(group, num_max_tokens_per_rank, hidden, num_topk=0, **kwargs):
        return 160 + group.size() * num_max_tokens_per_rank * (6 * hidden + 8 * num_topk + 4)

    @staticmethod
    def get_theoretical_num_sms(**kwargs):
        return 0

    def _current_stream(self):
        if not self._state:
            raise RuntimeError("Destroyed native EP buffer")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("Native EP buffer must run on its owning device")
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if self._stream is None:
            self._stream = stream
        if self._stream != stream:
            raise RuntimeError("Native EP requires a single stream per buffer")
        return stream

    def _ptr(self, value, shape, dtype):
        if (not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype
                or value.device != self.device or not value.is_contiguous()):
            raise ValueError(f"Expected contiguous {dtype} tensor of shape {shape} on {self.device}")
        return value.data_ptr()

    def capture(self):
        return Event()

    def dispatch(self, x, topk_idx=None, topk_weights=None, handle=None, num_experts=None,
                 expert_alignment=1, previous_event=None, defer_epilogue=False, do_expand=False,
                 cumulative_local_expert_recv_stats=None, **kwargs):
        if handle is not None or not do_expand or torch.cuda.is_current_stream_capturing():
            raise NotImplementedError("Native IPC requires eager, uncached expanded dispatch")
        if self._active is not None:
            raise RuntimeError("Combine the previous dispatch before reusing the buffer")
        if not num_experts or num_experts % self.world or not 1 <= expert_alignment <= 1024:
            raise ValueError("Invalid native expert count or alignment")
        experts, m = num_experts // self.world, len(x)
        px = self._ptr(x, (m, self.hidden), torch.bfloat16)
        pi = self._ptr(topk_idx, (m, self.k), torch.int64)
        pw = self._ptr(topk_weights, (m, self.k), torch.float32)
        if m > self.cap or experts > len(self._counts):
            raise ValueError("Route exceeds native EP capacity")
        if previous_event is not None:
            previous_event.current_stream_wait()
        stream = self._current_stream()
        self._epoch += 1
        ends = torch.empty(experts, dtype=torch.int32, device=self.device)
        self._call("ep_layout", self._state, stream, self._epoch, m, experts, expert_alignment,
                   px, pi, pw, self._ordinal.data_ptr(), self._counts.data_ptr(),
                   ends.data_ptr(), self._sizes.data_ptr())
        # Read only compact allocation and launch sizes, both in one transfer.
        size, max_rows = self._sizes.tolist()
        y = torch.empty((size, self.hidden), device=self.device, dtype=torch.bfloat16)
        weights = torch.empty(size, device=self.device, dtype=torch.float32)
        self._call("ep_expand", self._state, stream, self._ordinal.data_ptr(),
                   self._counts.data_ptr(), ends.data_ptr(), y.data_ptr(), weights.data_ptr(), size, max_rows)
        if cumulative_local_expert_recv_stats is not None:
            cumulative_local_expert_recv_stats.view(-1).add_(self._counts[:experts])
        self._active = Handle(topk_idx, ends, size, experts, max_rows)
        values = (y, None, weights, self._active)
        return Result(values) if defer_epilogue else (*values, Result(()))

    def combine(self, x, handle, bias=None, previous_event=None, defer_epilogue=False,
                topk_weights=None, **kwargs):
        if handle is None or handle is not self._active or topk_weights is not None:
            raise ValueError("Expected active handle and already weighted expert output")
        if previous_event is not None:
            previous_event.current_stream_wait()
        stream = self._current_stream()
        m = len(handle.indices)
        px = self._ptr(x, (handle.expanded_size, self.hidden), torch.bfloat16)
        biases = () if bias is None else (bias if isinstance(bias, tuple) else (bias,))
        if len(biases) > 2:
            raise NotImplementedError("Native combine accepts up to two BF16 biases")
        pointers = [self._ptr(b, (m, self.hidden), torch.bfloat16) for b in biases]
        pointers.extend([None] * (2 - len(pointers)))
        output = torch.empty((m, self.hidden), device=self.device, dtype=torch.bfloat16)
        self._call("ep_combine", self._state, stream, self._epoch, m, handle.experts, handle.max_rows,
                   px, handle.indices.data_ptr(), self._ordinal.data_ptr(), self._counts.data_ptr(),
                   handle.psum_num_recv_tokens_per_expert.data_ptr(), *pointers, output.data_ptr())
        self._active = None
        values = (output, None)
        return Result(values) if defer_epilogue else (*values, Result(()))

    def destroy(self):
        if self._state:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._call("ep_close_peers", self._state)
            dist.barrier(group=self.group)
            self._call("ep_destroy", self._state)
            self._state = P()

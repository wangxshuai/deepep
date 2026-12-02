#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <new>
using BF = hip_bfloat16;
constexpr int max_ranks = 8;
constexpr int max_topk = 16;

struct Header {
    unsigned arrivals[3][max_ranks];
    int lengths[max_ranks];
    int outgoing[max_ranks];
};
struct Route { int expert; float weight; };
struct Buffer {
    Header* header;
    Route* routes;
    BF* tokens;
    float* partial;
    int* send_slots;
};
struct State {
    Buffer peer[max_ranks]{};
    int rank, world, cap, hidden, k;
};
struct View {
    Buffer peer[max_ranks];
    int rank, world, cap, hidden, k;
};
static View view(const State& state) {
    View result{{}, state.rank, state.world, state.cap, state.hidden, state.k};
    for (int i = 0; i < state.world; ++i) result.peer[i] = state.peer[i];
    return result;
}
static Buffer split(void* p, int world, int cap, int hidden, int k) {
    auto* header = static_cast<Header*>(p);
    auto* route = reinterpret_cast<Route*>(header + 1);
    size_t rows = size_t(world) * cap;
    auto* input = reinterpret_cast<BF*>(route + rows * k);
    auto* partial = reinterpret_cast<float*>(input + rows * hidden);
    auto* send_slots = reinterpret_cast<int*>(partial + rows * hidden);
    return {header, route, input, partial, send_slots};
}

__device__ void wait_peer(View v, int src, int phase, unsigned epoch) {
    if (src >= v.world || src == v.rank) return;
    auto* flag = &v.peer[v.rank].header->arrivals[phase][src];
    auto start = clock64();
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch)
        if (clock64() - start > 3000000000ULL) __builtin_trap();
}

__global__ void prepare_send(View v, unsigned epoch) {
    int peer = threadIdx.x;
    if (peer < v.world) v.peer[v.rank].header->outgoing[peer] = 0;
    // Keep peer reads from the previous combine ahead of the next writes.
    if (epoch > 1) wait_peer(v, peer, 2, epoch - 1);
}

template <int phase>
__global__ void publish(View v, unsigned epoch) {
    int dst = threadIdx.x;
    if (dst < v.world) {
        auto* target = v.peer[dst].header;
        if constexpr (phase == 0)
            target->lengths[v.rank] = v.peer[v.rank].header->outgoing[dst];
        if (dst != v.rank)
            __hip_atomic_store(&target->arrivals[phase][v.rank], epoch,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if constexpr (phase != 2) {
        // Publish to all peers before polling any of them.
        __syncthreads();
        wait_peer(v, dst, phase, epoch);
    }
}

__device__ __forceinline__ void copy_bf16_payload(BF* destination, const BF* source, int width) {
    constexpr size_t transfer_bytes = 16;
    constexpr int elements_per_transfer = transfer_bytes / sizeof(BF);
    uintptr_t addresses = reinterpret_cast<uintptr_t>(destination) | reinterpret_cast<uintptr_t>(source);
    int copied = 0;
    if ((addresses & (transfer_bytes - 1)) == 0) {
        int transfers = width / elements_per_transfer;
        for (int i = threadIdx.x; i < transfers; i += blockDim.x) {
            int offset = i * elements_per_transfer;
            void* dst = __builtin_assume_aligned(destination + offset, transfer_bytes);
            const void* src = __builtin_assume_aligned(source + offset, transfer_bytes);
            __builtin_memcpy(dst, src, transfer_bytes);
        }
        copied = transfers * elements_per_transfer;
    }
    for (int i = copied + threadIdx.x; i < width; i += blockDim.x)
        destination[i] = source[i];
}

// With at most one local row each destination can reserve slot zero.
// This combines the reuse wait, count initialization, and optional send.
__global__ void send_single(View v, unsigned epoch, int rows, const BF* x, const int64_t* idx,
                            const float* weights, int experts) {
    int dst = blockIdx.x;
    int row = 0;
    if (epoch > 1) wait_peer(v, threadIdx.x, 2, epoch - 1);
    __syncthreads();

    bool needed = false;
    if (rows != 0) {
        for (int j = 0; j < v.k; ++j) {
            int64_t expert = idx[j];
            if (expert < -1 || expert >= experts * v.world) __builtin_trap();
            needed |= expert >= 0 && expert / experts == dst;
        }
    }
    if (threadIdx.x == 0) v.peer[v.rank].header->outgoing[dst] = needed;
    if (!needed) return;
    if (threadIdx.x == 0) {
        v.peer[v.rank].send_slots[size_t(row) * v.world + dst] = 0;
    }
    Buffer target = v.peer[dst];
    size_t slot = size_t(v.rank) * v.cap;
    int j = threadIdx.x;
    if (j < v.k) {
        int64_t expert = idx[j];
        bool selected = expert >= 0 && expert / experts == dst;
        target.routes[slot * v.k + j] = {selected ? int(expert % experts) : -1,
                                        selected ? weights[j] : 0.f};
    }
    copy_bf16_payload(target.tokens + slot * v.hidden, x, v.hidden);
}

// Assign one packed slot per token and destination. Its inverse lives on the
// source device so combine can locate each contribution without sending indices.
template <bool by_rank>
__global__ void send(View v, const BF* x, const int64_t* idx, const float* weights, int experts) {
    int row = blockIdx.x;
    size_t first = size_t(row) * v.k;
    int dst = blockIdx.y;
    if constexpr (by_rank) {
        bool needed = false;
        for (int j = 0; j < v.k; ++j) {
            int64_t expert = idx[first + j];
            if (expert < -1 || expert >= experts * v.world) __builtin_trap();
            needed |= expert >= 0 && expert / experts == dst;
        }
        if (!needed) return;
    } else {
        int route = blockIdx.y;
        int64_t expert = idx[first + route];
        if (expert < -1 || expert >= experts * v.world) __builtin_trap();
        if (expert < 0) return;
        dst = expert / experts;
        for (int j = 0; j < route; ++j)
            if (idx[first + j] >= 0 && idx[first + j] / experts == dst) return;
    }

    __shared__ int packed;
    if (threadIdx.x == 0) {
        packed = atomicAdd(&v.peer[v.rank].header->outgoing[dst], 1);
        v.peer[v.rank].send_slots[size_t(row) * v.world + dst] = packed;
    }
    __syncthreads();
    Buffer target = v.peer[dst];
    size_t slot = size_t(v.rank) * v.cap + packed;
    int j = threadIdx.x;
    if (j < v.k) {
        int64_t expert = idx[first + j];
        bool selected = expert >= 0 && expert / experts == dst;
        target.routes[slot * v.k + j] = {selected ? int(expert % experts) : -1,
                                        selected ? weights[first + j] : 0.f};
    }
    copy_bf16_payload(target.tokens + slot * v.hidden, x + size_t(row) * v.hidden, v.hidden);
}

__global__ void make_layout(View v, int* ordinal, int* counts, int* ends, int* sizes,
                            int experts, int align) {
    __shared__ int expert_counts[256];
    int lane = threadIdx.x;
    Buffer local = v.peer[v.rank];
    if (lane < experts) expert_counts[lane] = 0;
    __syncthreads();

    for (int src = 0; src < v.world; ++src) {
        int begin = src * v.cap * v.k;
        int length = local.header->lengths[src] * v.k;
        for (int route = lane; route < length; route += blockDim.x) {
            int expert = local.routes[begin + route].expert;
            if (expert >= 0) ordinal[begin + route] = atomicAdd(&expert_counts[expert], 1);
        }
    }
    __syncthreads();
    if (lane < experts) counts[lane] = expert_counts[lane];
    if (lane != 0) return;
    int start = 0, max_rows = 0;
    for (int e = 0; e < experts; ++e) {
        ends[e] = start + expert_counts[e];
        start += ((expert_counts[e] + align - 1) / align) * align;
    }
    for (int src = 0; src < v.world; ++src) {
        int rows = local.header->lengths[src];
        max_rows = rows > max_rows ? rows : max_rows;
    }
    sizes[0] = start;
    sizes[1] = max_rows;
}
__global__ void expand(View v, const int* ordinal, const int* counts, const int* ends, BF* y, float* w) {
    int src = blockIdx.y, route = blockIdx.x;
    Buffer local = v.peer[v.rank];
    if (route >= local.header->lengths[src] * v.k) return;
    int i = src * v.cap * v.k + route;
    Route info = local.routes[i];
    if (info.expert < 0) return;
    int dst = ends[info.expert] - counts[info.expert] + ordinal[i];
    if (threadIdx.x == 0) w[dst] = info.weight;
    copy_bf16_payload(y + size_t(dst) * v.hidden, local.tokens + size_t(i / v.k) * v.hidden, v.hidden);
}
__global__ void collapse(View v, const BF* x, const int* ordinal, const int* counts, const int* ends) {
    int src = blockIdx.y, row = blockIdx.x;
    Buffer local = v.peer[v.rank];
    if (row >= local.header->lengths[src]) return;
    size_t slot = size_t(src) * v.cap + row;
    __shared__ size_t offsets[max_topk];
    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
        for (int j = 0; j < v.k; ++j) {
            size_t i = slot * v.k + j;
            int expert = local.routes[i].expert;
            if (expert >= 0) {
                int expanded = ends[expert] - counts[expert] + ordinal[i];
                offsets[count++] = size_t(expanded) * v.hidden;
            }
        }
    }
    __syncthreads();
    if (!count) return;
    for (int c = threadIdx.x; c < v.hidden; c += blockDim.x) {
        float sum = 0;
        for (int j = 0; j < count; ++j) sum += float(x[offsets[j] + c]);
        local.partial[slot * v.hidden + c] = sum;
    }
}
__global__ void gather(View v, const int64_t* idx, const BF* bias0, const BF* bias1, BF* y, int experts) {
    int row = blockIdx.x;
    __shared__ size_t offsets[max_ranks];
    __shared__ unsigned selected;
    if (threadIdx.x == 0) {
        unsigned mask = 0;
        for (int j = 0; j < v.k; ++j) {
            int64_t expert = idx[size_t(row) * v.k + j];
            if (expert >= 0) mask |= 1u << (expert / experts);
        }
        selected = mask;
        while (mask) {
            int peer = __ffs(mask) - 1;
            int packed = v.peer[v.rank].send_slots[size_t(row) * v.world + peer];
            offsets[peer] = (size_t(v.rank) * v.cap + packed) * v.hidden;
            mask &= mask - 1;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < v.hidden; c += blockDim.x) {
        float sum = 0;
        for (unsigned mask = selected; mask; mask &= mask - 1) {
            int peer = __ffs(mask) - 1;
            sum += v.peer[peer].partial[offsets[peer] + c];
        }
        size_t pos = size_t(row) * v.hidden + c;
        if (bias0) sum += float(bias0[pos]);
        if (bias1) sum += float(bias1[pos]);
        y[pos] = BF(sum);
    }
}

#define TRY(call) do { auto status = (call); if (status != hipSuccess) return int(status); } while (0)
extern "C" int ep_ipc_size() { return sizeof(hipIpcMemHandle_t); }
extern "C" int ep_create(State** out, hipIpcMemHandle_t* ipc, int rank, int world, int cap, int hidden, int k) {
    if (world < 2 || world > max_ranks || rank < 0 || rank >= world || cap <= 0 ||
        hidden <= 0 || hidden % 2 || k <= 0 || k > max_topk) return int(hipErrorInvalidValue);
    auto* state = new (std::nothrow) State{};
    if (!state) return int(hipErrorOutOfMemory);
    state->rank = rank;
    state->world = world;
    state->cap = cap;
    state->hidden = hidden;
    state->k = k;
    void* local = nullptr;
    size_t bytes = sizeof(Header) + size_t(world) * cap * (sizeof(Route) * k + 6 * size_t(hidden) + sizeof(int));
    auto status = hipExtMallocWithFlags(&local, bytes, hipDeviceMallocFinegrained);
    if (status == hipSuccess) status = hipMemset(local, 0, sizeof(Header));
    if (status == hipSuccess) status = hipDeviceSynchronize();
    if (status == hipSuccess) status = hipIpcGetMemHandle(ipc, local);
    if (status != hipSuccess) {
        if (local) hipFree(local);
        delete state;
        return int(status);
    }
    state->peer[rank] = split(local, world, cap, hidden, k);
    *out = state;
    return 0;
}
extern "C" int ep_open(State* s, int rank, const hipIpcMemHandle_t* ipc) {
    void* remote = nullptr;
    TRY(hipIpcOpenMemHandle(&remote, *ipc, hipIpcMemLazyEnablePeerAccess));
    s->peer[rank] = split(remote, s->world, s->cap, s->hidden, s->k);
    return 0;
}
extern "C" int ep_close_peers(State* s) {
    for (int r = 0; r < s->world; ++r)
        if (r != s->rank && s->peer[r].header) {
            TRY(hipIpcCloseMemHandle(s->peer[r].header));
            s->peer[r] = {};
        }
    return 0;
}
extern "C" int ep_destroy(State* s) {
    TRY(hipFree(s->peer[s->rank].header));
    delete s;
    return 0;
}
extern "C" int ep_layout(State* s, hipStream_t stream, unsigned epoch, int m, int experts, int align,
                         const BF* x, const int64_t* idx, const float* w,
                         int* ordinal, int* counts, int* ends, int* sizes) {
    View v = view(*s);
    if (m <= 1) {
        send_single<<<s->world, 128, 0, stream>>>(v, epoch, m, x, idx, w, experts);
    } else {
        prepare_send<<<1, 32, 0, stream>>>(v, epoch);
        if (s->world <= s->k)
            send<true><<<dim3(m, s->world), 128, 0, stream>>>(v, x, idx, w, experts);
        else
            send<false><<<dim3(m, s->k), 128, 0, stream>>>(v, x, idx, w, experts);
    }
    publish<0><<<1, 32, 0, stream>>>(v, epoch);
    make_layout<<<1, 256, 0, stream>>>(v, ordinal, counts, ends, sizes, experts, align);
    return int(hipGetLastError());
}
extern "C" int ep_expand(State* s, hipStream_t stream, const int* ordinal,
                         const int* counts, const int* ends, BF* y, float* w, int size, int max_rows) {
    if (!size) return 0;
    TRY(hipMemsetAsync(y, 0, size_t(size) * s->hidden * sizeof(BF), stream));
    TRY(hipMemsetAsync(w, 0, size_t(size) * sizeof(float), stream));
    expand<<<dim3(max_rows * s->k, s->world), 128, 0, stream>>>(view(*s), ordinal, counts, ends, y, w);
    return int(hipGetLastError());
}
extern "C" int ep_combine(State* s, hipStream_t stream, unsigned epoch, int m, int experts, int max_rows,
                          const BF* x, const int64_t* idx, const int* ordinal, const int* counts,
                          const int* ends, const BF* bias0, const BF* bias1, BF* y) {
    View v = view(*s);
    if (max_rows) collapse<<<dim3(max_rows, s->world), 128, 0, stream>>>(v, x, ordinal, counts, ends);
    publish<1><<<1, 32, 0, stream>>>(v, epoch);
    if (m) gather<<<m, 128, 0, stream>>>(v, idx, bias0, bias1, y, experts);
    publish<2><<<1, 32, 0, stream>>>(v, epoch);
    return int(hipGetLastError());
}

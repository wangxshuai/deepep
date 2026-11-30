#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <new>
using BF = hip_bfloat16;
constexpr int max_ranks = 8;

struct Header {
    unsigned arrivals[3][max_ranks];
    int lengths[max_ranks];
};
struct Route { int expert; float weight; };
struct Buffer { Header* header; Route* routes; BF* tokens; float* partial; };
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
    return {header, route, input, reinterpret_cast<float*>(input + rows * hidden)};
}

__global__ void wait_peers(View v, int phase, unsigned epoch) {
    int src = threadIdx.x;
    if (src >= v.world || src == v.rank) return;
    auto* flag = &v.peer[v.rank].header->arrivals[phase][src];
    auto start = clock64();
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch)
        if (clock64() - start > 3000000000ULL) __builtin_trap();
}
__global__ void publish(View v, int phase, unsigned epoch, int rows) {
    int dst = threadIdx.x;
    if (dst >= v.world) return;
    auto* h = v.peer[dst].header;
    if (phase == 0) h->lengths[v.rank] = rows;
    if (dst != v.rank)
        __hip_atomic_store(&h->arrivals[phase][v.rank], epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One payload per source token per destination rank, with one metadata entry per expert route.
__global__ void send(View v, const BF* x, const int64_t* idx, const float* weights, int experts) {
    int row = blockIdx.x, dst = blockIdx.y, slot = v.rank * v.cap + row;
    Buffer target = v.peer[dst];
    bool needed = false;
    for (int j = 0; j < v.k; ++j) {
        int64_t e = idx[row * v.k + j];
        if (e < -1 || e >= experts * v.world) __builtin_trap();
        bool selected = e >= 0 && e / experts == dst;
        needed |= selected;
        if (threadIdx.x == 0)
            target.routes[slot * v.k + j] = {selected ? int(e % experts) : -1,
                                            selected ? weights[row * v.k + j] : 0.f};
    }
    if (needed)
        for (int c = threadIdx.x; c < v.hidden; c += blockDim.x)
            target.tokens[size_t(slot) * v.hidden + c] = x[size_t(row) * v.hidden + c];
}

// Generate a stable ordinal inside each expert using the source rank/token/route order.
__global__ void count_routes(View v, int* ordinal, int* counts, int experts) {
    int expert = threadIdx.x;
    if (expert >= experts) return;
    Buffer local = v.peer[v.rank];
    int count = 0;
    for (int src = 0; src < v.world; ++src) {
        int begin = src * v.cap * v.k, length = local.header->lengths[src] * v.k;
        for (int i = begin; i < begin + length; ++i)
            if (local.routes[i].expert == expert) ordinal[i] = count++;
    }
    counts[expert] = count;
}
__global__ void boundaries(View v, const int* counts, int* ends, int* sizes, int experts, int align) {
    int start = 0, max_rows = 0;
    for (int e = 0; e < experts; ++e) {
        ends[e] = start + counts[e];
        start += ((counts[e] + align - 1) / align) * align;
    }
    for (int src = 0; src < v.world; ++src) {
        int rows = v.peer[v.rank].header->lengths[src];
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
    for (int c = threadIdx.x; c < v.hidden; c += blockDim.x)
        y[size_t(dst) * v.hidden + c] = local.tokens[size_t(i / v.k) * v.hidden + c];
}
__global__ void collapse(View v, const BF* x, const int* ordinal, const int* counts, const int* ends) {
    int src = blockIdx.y, row = blockIdx.x;
    Buffer local = v.peer[v.rank];
    if (row >= local.header->lengths[src]) return;
    int slot = src * v.cap + row, expanded[16], n = 0;
    for (int j = 0; j < v.k; ++j) {
        int i = slot * v.k + j, e = local.routes[i].expert;
        if (e >= 0) expanded[n++] = ends[e] - counts[e] + ordinal[i];
    }
    if (!n) return;
    for (int c = threadIdx.x; c < v.hidden; c += blockDim.x) {
        float sum = 0;
        for (int j = 0; j < n; ++j) sum += float(x[size_t(expanded[j]) * v.hidden + c]);
        local.partial[size_t(slot) * v.hidden + c] = sum;
    }
}
__global__ void gather(View v, const int64_t* idx, const BF* bias0, const BF* bias1, BF* y, int experts) {
    int row = blockIdx.x;
    unsigned mask = 0;
    for (int j = 0; j < v.k; ++j) {
        int64_t expert = idx[row * v.k + j];
        if (expert >= 0) mask |= 1u << (expert / experts);
    }
    for (int c = threadIdx.x; c < v.hidden; c += blockDim.x) {
        float sum = 0;
        for (int peer = 0; peer < v.world; ++peer)
            if (mask & (1u << peer))
                sum += v.peer[peer].partial[size_t(v.rank * v.cap + row) * v.hidden + c];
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
        hidden <= 0 || hidden % 2 || k <= 0 || k > 16) return int(hipErrorInvalidValue);
    auto* state = new (std::nothrow) State{};
    if (!state) return int(hipErrorOutOfMemory);
    state->rank = rank;
    state->world = world;
    state->cap = cap;
    state->hidden = hidden;
    state->k = k;
    void* local = nullptr;
    size_t bytes = sizeof(Header) + size_t(world) * cap * (sizeof(Route) * k + 6 * hidden);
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
    if (epoch > 1) wait_peers<<<1, 32, 0, stream>>>(v, 2, epoch - 1);
    if (m) send<<<dim3(m, s->world), 128, 0, stream>>>(v, x, idx, w, experts);
    publish<<<1, 32, 0, stream>>>(v, 0, epoch, m);
    wait_peers<<<1, 32, 0, stream>>>(v, 0, epoch);
    count_routes<<<1, 256, 0, stream>>>(v, ordinal, counts, experts);
    boundaries<<<1, 1, 0, stream>>>(v, counts, ends, sizes, experts, align);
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
    publish<<<1, 32, 0, stream>>>(v, 1, epoch, 0);
    wait_peers<<<1, 32, 0, stream>>>(v, 1, epoch);
    if (m) gather<<<m, 128, 0, stream>>>(v, idx, bias0, bias1, y, experts);
    publish<<<1, 32, 0, stream>>>(v, 2, epoch, 0);
    return int(hipGetLastError());
}

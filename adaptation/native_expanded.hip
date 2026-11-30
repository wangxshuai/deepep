// Two-process HIP IPC transport test. Each rank owns its inbox.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { auto e = (call); if (e != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); _exit(1); } } while (0)
constexpr int rows = 4, topk = 6, routes = rows * topk, hidden = 5120;
using BF = hip_bfloat16;
constexpr int experts = 6, alignment = 128, incoming = 2 * routes;
constexpr int expanded_capacity = incoming + experts * (alignment - 1);
struct Inbox {
    unsigned cleared, ready, result_ready, consumed;
    int expert[2][routes];
    BF data[2][routes][hidden];
};
struct Expanded {
    int start[experts], end[experts], row[incoming];
    BF data[expanded_capacity][hidden];
};
struct Peers { Inbox* p[2]; };

__global__ void layout(const int* destinations, int* counts, int* slots) {
    int route = threadIdx.x;
    if (route < routes) {
        int peer = destinations[route];
        slots[route] = peer < 0 ? -1 : atomicAdd(counts + peer, 1);
    }
}

__global__ void dispatch(Peers peers, const BF* input, const int* destinations,
                         const int* slots, int rank) {
    int route = blockIdx.x, peer = destinations[route];
    if (peer >= 0) {
        if (threadIdx.x == 0)
            peers.p[peer]->expert[rank][slots[route]] = route % experts;
        for (int c = threadIdx.x; c < hidden; c += blockDim.x)
            peers.p[peer]->data[rank][slots[route]][c] = input[(route / topk) * hidden + c];
    }
}

__global__ void publish(unsigned* remote, unsigned epoch, const int* status) {
    if (!*status)
        __hip_atomic_store(remote, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void await_peer(unsigned* local, unsigned epoch, int* status) {
    if (*status) return;
    auto start = clock64();
    while (__hip_atomic_load(local, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        if (clock64() - start > 3000000000ULL) { *status = 1; return; }
    }
}

// Build compact expert segments from the routes published by both sources.
__global__ void expert_layout(const Inbox* inbox, Expanded* out, const int* status) {
    if (*status) return;
    __shared__ int counts[experts], cursor[experts];
    int i = threadIdx.x;
    if (i < experts) counts[i] = 0;
    __syncthreads();
    int e = i < incoming ? inbox->expert[i / routes][i % routes] : -1;
    if (e >= 0) atomicAdd(counts + e, 1);
    __syncthreads();
    if (i == 0) {
        int start = 0;
        for (int expert = 0; expert < experts; ++expert) {
            cursor[expert] = start;
            out->start[expert] = start;
            out->end[expert] = start + counts[expert];
            start += ((counts[expert] + alignment - 1) / alignment) * alignment;
        }
    }
    __syncthreads();
    if (i < incoming) out->row[i] = e < 0 ? -1 : atomicAdd(cursor + e, 1);
}

__global__ void expand(const Inbox* inbox, Expanded* out, const int* status) {
    if (*status) return;
    int i = blockIdx.x, row = out->row[i];
    if (row >= 0)
        for (int c = threadIdx.x; c < hidden; c += blockDim.x)
            out->data[row][c] = inbox->data[i / routes][i % routes][c];
}

// Exercise expert-specific values and the inverse map used by combine.
__global__ void expert_return(Inbox* inbox, const Expanded* expanded, int rank, const int* status) {
    if (*status) return;
    int i = blockIdx.x, row = expanded->row[i];
    if (row >= 0) {
        int factor = rank + 1 + inbox->expert[i / routes][i % routes];
        for (int c = threadIdx.x; c < hidden; c += blockDim.x)
            inbox->data[i / routes][i % routes][c] = BF(float(expanded->data[row][c]) * factor);
    }
}

__global__ void combine(Peers peers, const int* destinations, const int* slots,
                        const int* status, float* out, int rank) {
    if (*status) return;
    int row = blockIdx.x;
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float value = 0;
        for (int j = 0; j < topk; ++j) {
            int r = row * topk + j, peer = destinations[r];
            if (peer >= 0) value += float(peers.p[peer]->data[rank][slots[r]][c]) * .125f;
        }
        out[row * hidden + c] = value;
    }
}

template<class T> T* alloc(size_t n) {
    T* p; CHECK(hipMalloc(&p, n * sizeof(T))); return p;
}
template<class T> void exchange(int tx, int rx, const T& value, T& remote) {
    if (write(tx, &value, sizeof(T)) != sizeof(T) || read(rx, &remote, sizeof(T)) != sizeof(T)) _exit(4);
}

void run(int rank, int tx, int rx) {
    CHECK(hipSetDevice(rank));
    Inbox* local;
    CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&local), sizeof(Inbox), hipDeviceMallocFinegrained));
    CHECK(hipMemset(local, 0, sizeof(Inbox)));
    CHECK(hipDeviceSynchronize());
    hipIpcMemHandle_t handle, other;
    CHECK(hipIpcGetMemHandle(&handle, local));
    exchange(tx, rx, handle, other);
    Peers peers{};
    peers.p[rank] = local;
    CHECK(hipIpcOpenMemHandle(reinterpret_cast<void**>(&peers.p[1-rank]), other, hipIpcMemLazyEnablePeerAccess));
    Expanded* expanded = alloc<Expanded>(1);
    BF* input = alloc<BF>(rows * hidden);
    int *destinations = alloc<int>(routes), *counts = alloc<int>(2);
    int *slots = alloc<int>(routes), *status = alloc<int>(1);
    float* out = alloc<float>(rows * hidden);
    BF host[rows * hidden];
    int dst[routes];
    CHECK(hipMemset(status, 0, sizeof(int)));
    for (unsigned epoch = 1; epoch <= 30; ++epoch) {
        unsigned scenario = (epoch - 1) % 6;
        for (int i = 0; i < rows * hidden; ++i)
            host[i] = BF(float(rank * 32 + i % 17 + epoch));
        for (int i = 0; i < routes; ++i) {
            switch (scenario) {
                case 0: dst[i] = (rank + i) % 2; break;
                case 1: dst[i] = rank; break;
                case 2: dst[i] = 1 - rank; break;
                case 3: dst[i] = -1; break;
                case 4: dst[i] = rank == 0 ? -1 : 0; break;
                default: dst[i] = i % 3 == 0 ? -1 : (i + rank) % 2; break;
            }
        }
        CHECK(hipMemcpy(input, host, sizeof(host), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(destinations, dst, sizeof(dst), hipMemcpyHostToDevice));
        CHECK(hipMemset(counts, 0, 2 * sizeof(int)));
        CHECK(hipMemset(&local->expert, 0xff, sizeof(local->expert)));
        // Both destinations clear their metadata before either rank sends.
        publish<<<1, 1>>>(&peers.p[1-rank]->cleared, epoch, status);
        await_peer<<<1, 1>>>(&local->cleared, epoch, status);
        layout<<<1, 32>>>(destinations, counts, slots);
        dispatch<<<routes, 256>>>(peers, input, destinations, slots, rank);
        publish<<<1, 1>>>(&peers.p[1-rank]->ready, epoch, status);
        await_peer<<<1, 1>>>(&local->ready, epoch, status);
        expert_layout<<<1, 64>>>(local, expanded, status);
        expand<<<incoming, 256>>>(local, expanded, status);
        expert_return<<<incoming, 256>>>(local, expanded, rank, status);
        publish<<<1, 1>>>(&peers.p[1-rank]->result_ready, epoch, status);
        await_peer<<<1, 1>>>(&local->result_ready, epoch, status);
        combine<<<rows, 256>>>(peers, destinations, slots, status, out, rank);
        publish<<<1, 1>>>(&peers.p[1-rank]->consumed, epoch, status);
        await_peer<<<1, 1>>>(&local->consumed, epoch, status);
        CHECK(hipGetLastError());
        int error, actual_counts[2], actual_slots[routes];
        CHECK(hipMemcpy(&error, status, sizeof(error), hipMemcpyDeviceToHost));
        if (error) { fprintf(stderr, "rank %d timed out at epoch %u\n", rank, epoch); _exit(2); }
        CHECK(hipMemcpy(actual_counts, counts, sizeof(actual_counts), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(actual_slots, slots, sizeof(actual_slots), hipMemcpyDeviceToHost));
        bool seen[2][routes]{};
        int expected_counts[2]{};
        for (int i = 0; i < routes; ++i) {
            int peer = dst[i], slot = actual_slots[i];
            if (peer < 0) { if (slot != -1) _exit(5); continue; }
            ++expected_counts[peer];
            if (slot < 0 || slot >= routes || seen[peer][slot]) _exit(5);
            seen[peer][slot] = true;
        }
        for (int peer = 0; peer < 2; ++peer) {
            if (actual_counts[peer] != expected_counts[peer]) _exit(5);
            for (int slot = 0; slot < expected_counts[peer]; ++slot)
                if (!seen[peer][slot]) _exit(5);
        }
        int starts[experts], ends[experts], expanded_rows[incoming], received_experts[incoming];
        CHECK(hipMemcpy(starts, expanded->start, sizeof(starts), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(ends, expanded->end, sizeof(ends), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(expanded_rows, expanded->row, sizeof(expanded_rows), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(received_experts, local->expert, sizeof(received_experts), hipMemcpyDeviceToHost));
        int expert_counts[experts]{};
        bool occupied[expanded_capacity]{};
        for (int i = 0; i < incoming; ++i) {
            int e = received_experts[i], row = expanded_rows[i];
            if (e < 0) { if (row != -1) _exit(6); continue; }
            if (e >= experts || row < 0 || row >= expanded_capacity ||
                row < starts[e] || row >= ends[e] || occupied[row]) _exit(6);
            occupied[row] = true;
            ++expert_counts[e];
        }
        int expected_start = 0;
        for (int e = 0; e < experts; ++e) {
            if (starts[e] != expected_start || ends[e] != expected_start + expert_counts[e]) _exit(6);
            expected_start += ((expert_counts[e] + alignment - 1) / alignment) * alignment;
        }
        float result[rows * hidden];
        CHECK(hipMemcpy(result, out, sizeof(result), hipMemcpyDeviceToHost));
        for (int i = 0; i < rows * hidden; ++i) {
            float expected = 0;
            for (int j = 0; j < topk; ++j) {
                int peer = dst[(i / hidden) * topk + j];
                if (peer >= 0) expected += float(BF(float(host[i]) * (peer + 1 + j))) * .125f;
            }
            if (result[i] != expected) {
                fprintf(stderr, "rank %d epoch %u output mismatch at %d\n", rank, epoch, i);
                _exit(3);
            }
        }
    }
    CHECK(hipIpcCloseMemHandle(peers.p[1-rank]));
    int done;
    exchange(tx, rx, rank, done);
    CHECK(hipFree(expanded));
    CHECK(hipFree(local));
    printf("NATIVE_EXPANDED_EP_PASS epochs=30 rank=%d\n", rank);
    fflush(stdout);
}

int main() {
    int a[2], b[2];
    if (pipe(a) || pipe(b)) return 4;
    pid_t child = fork();
    if (child < 0) return 4;
    if (child == 0) { close(a[1]); close(b[0]); run(1, b[1], a[0]); return 0; }
    close(a[0]); close(b[1]);
    run(0, a[1], b[0]);
    int status;
    if (waitpid(child, &status, 0) != child) return 4;
    return !WIFEXITED(status) || WEXITSTATUS(status);
}

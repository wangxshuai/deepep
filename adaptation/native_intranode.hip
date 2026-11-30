// First port of the intranode data plane: route to peer inboxes and return
// expert rows directly through peer pointers. Host synchronizes phases for now.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { auto status = (expr); if (status != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(status)); std::exit(1); \
} } while (0)

constexpr int ranks = 2;
constexpr int hidden = 5120;
constexpr int tokens = 4;
constexpr int topk = 6;

struct PeerRows { float* ptr[ranks]; };

// One CTA per route. Slot assignment is supplied by the layout phase.
__global__ void dispatch(const float* input, const int* rank, const int* slots,
                         PeerRows inbox, int source) {
    int route = blockIdx.x;
    int peer = rank[route];
    if (peer < 0) return;
    int slot = slots[route];
    for (int col = threadIdx.x; col < hidden; col += blockDim.x)
        inbox.ptr[peer][(source * tokens * topk + slot) * hidden + col] =
            input[(route / topk) * hidden + col];
}

// One CTA per source token. Gather expert contributions from remote inboxes.
__global__ void combine(const int* rank, const int* slots, const float* weights,
                        PeerRows inbox, int source, float* output) {
    int token = blockIdx.x;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        float sum = 0;
        for (int k = 0; k < topk; ++k) {
            int r = token * topk + k;
            int peer = rank[r];
            if (peer >= 0)
                sum += inbox.ptr[peer][(source * tokens * topk + slots[r]) * hidden + col] * weights[r];
        }
        output[token * hidden + col] = sum;
    }
}

template<typename T> T* allocate(size_t count) {
    T* p;
    CHECK(hipMalloc(&p, count * sizeof(T)));
    return p;
}

int main() {
    PeerRows inbox;
    float *input[ranks], *output[ranks], *weights[ranks];
    int *peers[ranks], *slots[ranks];
    for (int r = 0; r < ranks; ++r) {
        CHECK(hipSetDevice(r));
        int accessible = 0;
        CHECK(hipDeviceCanAccessPeer(&accessible, r, 1-r));
        if (!accessible) { std::fprintf(stderr, "Peer access unavailable\n"); return 2; }
        CHECK(hipDeviceEnablePeerAccess(1-r, 0));
        inbox.ptr[r] = allocate<float>(ranks*tokens*topk*hidden);
        input[r] = allocate<float>(tokens*hidden);
        output[r] = allocate<float>(tokens*hidden);
        weights[r] = allocate<float>(tokens*topk);
        peers[r] = allocate<int>(tokens*topk);
        slots[r] = allocate<int>(tokens*topk);
        std::vector<float> host(tokens*hidden), w(tokens*topk, 0.125f);
        std::vector<int> p(tokens*topk), s(tokens*topk);
        for (int i=0; i<tokens*hidden; ++i) host[i] = r*32 + i%17;
        for (int j=0; j<tokens*topk; ++j) {
            p[j] = j/topk == tokens-1 ? -1 : (j+r)%ranks;
            s[j] = tokens*topk-1-j;
        }
        CHECK(hipMemcpy(input[r], host.data(), host.size()*sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(weights[r], w.data(), w.size()*sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(peers[r], p.data(), p.size()*sizeof(int), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(slots[r], s.data(), s.size()*sizeof(int), hipMemcpyHostToDevice));
    }
    for (int r=0; r<ranks; ++r) {
        CHECK(hipSetDevice(r));
        dispatch<<<tokens*topk,256>>>(input[r],peers[r],slots[r],inbox,r);
        CHECK(hipGetLastError());
    }
    for (int r=0; r<ranks; ++r) {
        CHECK(hipSetDevice(r));
        CHECK(hipDeviceSynchronize());
    }
    for (int r=0; r<ranks; ++r) {
        CHECK(hipSetDevice(r));
        combine<<<tokens,256>>>(peers[r],slots[r],weights[r],inbox,r,output[r]);
        CHECK(hipGetLastError());
        std::vector<float> host(tokens*hidden);
        CHECK(hipMemcpy(host.data(),output[r],host.size()*sizeof(float),hipMemcpyDeviceToHost));
        for(int i=0;i<tokens*hidden;++i) {
            float expected=i/hidden==tokens-1?0:(r*32+i%17)*0.75f;
            if(host[i]!=expected) { std::fprintf(stderr,"Mismatch rank %d index %d\n",r,i); return 3; }
        }
    }
    std::puts("NATIVE_P2P_DISPATCH_COMBINE_PASS");
}

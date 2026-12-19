#include <math_constants.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Unmasked H3 attention for contiguous FP16 [3,batch,1797,32,64] QKV.
// The reverse traversal, 128-key groups and order of the lane-local sums
// are part of the numerical contract with PyTorch 2.11 flash SDPA.
namespace {

constexpr int Warps = 4;
constexpr int Length = 1797, Width = 2048;

__device__ __forceinline__ int tile_batch() {
#ifdef H3_FP16_ATTENTION
    return gridDim.z;
#else
    return 4;
#endif
}

__device__ __forceinline__ float exp2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// XOR adjacent 16-byte groups by row to match the ldmatrix bank layout.
__device__ __forceinline__ unsigned sm_address(half* s, int i, int j) {
    return __cvta_generic_to_shared(s + 64 * i + 8 * ((i & 7) ^ j));
}

__device__ __forceinline__ void copy16(unsigned p, const half* x, int b = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(p), "l"(x), "r"(b)
                 : "memory");
}

__device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ uint4 load_matrix(unsigned p) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(p)
                 : "memory");
    return a;
}

__device__ __forceinline__ uint4 load_transposed(unsigned p) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(p)
                 : "memory");
    return a;
}

__device__ __forceinline__ void multiply(float* d, uint4 a, unsigned b, unsigned c) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b), "r"(c));
}

__device__ __forceinline__ unsigned pack_half(float a, float b) {
    unsigned z;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(z) : "f"(a), "f"(b));
    return z;
}

#ifdef H3_FP16_ATTENTION
// Match H3's nan_to_num(0) after rounding to half. Handle overflow as well
// as nonfinite FP32 inputs, and leave finite values (including -0) untouched.
__device__ __forceinline__ unsigned finite_half(unsigned bits) {
    unsigned magnitude = bits & 0x7fff;
    if (magnitude > 0x7c00)
        return 0;
    return magnitude == 0x7c00 ? bits - 1 : bits;
}

__device__ __forceinline__ unsigned pack_output(float a, float b) {
    unsigned bits = pack_half(a, b);
    return finite_half(bits & 0xffff) | (finite_half(bits >> 16) << 16);
}
#else
__device__ __forceinline__ unsigned pack_output(float a, float b) {
    return pack_half(a, b);
}
#endif

__device__ __forceinline__ void stage_tile(half* s, const half* x) {
    int t = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 1024; i += Warps * 32) {
        int r = (i + t) / 8;
        copy16(sm_address(s, r, t % 8), x + r * Width + 8 * (t % 8));
    }
    commit();
}

template <int Keys, int Fragments>
__device__ __forceinline__ void key_tile(half* k, half* v, const half* x, int it, half* sq,
                                         float (&o)[Fragments][8][4], float (&sum)[Fragments][2],
                                         float (&mx)[Fragments][2]) {
    int t = threadIdx.x, l = t % 32;
    float a[Fragments][Keys / 8][4] = {};
    // Each warp owns two 16-row query fragments in full tiles. In the
    // tail only warp zero computes, but all four warps still copy K and V.
    if (Fragments == 2 || t / 32 == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 q[Fragments];
#pragma unroll
            for (int m = 0; m < Fragments; ++m)
                q[m] =
                    load_matrix(sm_address(sq, (m * Warps + t / 32) * 16 + l % 16, 2 * i + l / 16));
#pragma unroll
            for (int j = 0; j < Keys / 16; ++j) {
                auto b = load_matrix(
                    sm_address(k, j * 16 + (l % 8) + 8 * (l / 16), i * 2 + (l / 8) % 2));
#pragma unroll
                for (int m = 0; m < Fragments; ++m) {
                    multiply(a[m][2 * j], q[m], b.x, b.y);
                    if (Keys > 16)
                        multiply(a[m][2 * j + 1], q[m], b.z, b.w);
                }
            }
        }
        if (Keys == 16) {
#pragma unroll
            for (int m = 0; m < Fragments; ++m) {
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    if ((l % 4) * 2 + d % 2 >= 5)
                        a[m][0][d] = -CUDART_INF_F;
                    a[m][1][d] = -CUDART_INF_F;
                }
            }
        }
    }
    // V was in flight during QK. Refill K during softmax and PV.
    if (Keys > 16) {
        wait();
        if (it > 0)
            stage_tile(k, x + tile_batch() * Length * Width + (it - 1) * 128 * Width);
    }
    if (Fragments == 1 && t / 32 != 0)
        return;
    constexpr float sc = .125f * 1.4426950408889634f;
#pragma unroll
    for (int m = 0; m < Fragments; ++m) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float hi = mx[m][r];
#pragma unroll
            for (int j = 0; j < Keys / 8; ++j) {
                hi = fmaxf(hi, fmaxf(a[m][j][2 * r], a[m][j][2 * r + 1]));
            }
            hi = fmaxf(hi, __shfl_xor_sync(~0, hi, 2));
            hi = fmaxf(hi, __shfl_xor_sync(~0, hi, 1));
            // PyTorch contracts the previous sum's rescaling with the first
            // probability addition. Score scaling itself must stay unfused.
            float adj = 1.f;
            if (Keys > 16) {
                adj = exp2_ftz((mx[m][r] - hi) * sc);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[m][j][r * 2] *= adj;
                    o[m][j][r * 2 + 1] *= adj;
                }
            }
            mx[m][r] = hi;
#pragma unroll
            for (int j = 0; j < Keys / 8; ++j) {
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    float h = exp2_ftz(__fmul_rn(a[m][j][2 * r + d], sc) - __fmul_rn(hi, sc));
                    a[m][j][2 * r + d] = h;
                    if (Keys > 16 && j == 0 && d == 0)
                        sum[m][r] = __fmaf_rn(sum[m][r], adj, h);
                    else
                        sum[m][r] += h;
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Keys / 16; ++j) {
        uint4 p[Fragments];
#pragma unroll
        for (int m = 0; m < Fragments; ++m) {
            float *h = a[m][2 * j], *u = a[m][2 * j + 1];
            p[m] = {pack_half(h[0], h[1]), pack_half(h[2], h[3]), pack_half(u[0], u[1]),
                    pack_half(u[2], u[3])};
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto b = load_transposed(sm_address(v, j * 16 + l % 16, i * 2 + l / 16));
#pragma unroll
            for (int m = 0; m < Fragments; ++m) {
                multiply(o[m][i * 2], p[m], b.x, b.y);
                multiply(o[m][i * 2 + 1], p[m], b.z, b.w);
            }
        }
    }
}

template <int Fragments>
__device__ __forceinline__ void query_tile(const half* input, half* y, half* sm, int bi, int h) {
    int t = threadIdx.x, l = t % 32, w = t / 32;
    constexpr int Rows = Fragments == 1 ? 16 : 128;
    int r0 = bi * 128;
    // The projection writes rows in ascending batch order. Start from
    // the most recently written batch to reuse its K/V tiles in L2.
    const int Plane = tile_batch() * Length * Width;
    int base = h * 64 + (tile_batch() - 1 - blockIdx.z) * Length * Width;
    auto x = input + base;
    y += base;

    // Reuse V's 16 KiB for the five valid keys and values in block 14.
    // cp.async zero-fills the remaining rows. Their scores are masked in key_tile.
    auto k = sm, v = k + 128 * 64, kt = v, vt = kt + 16 * 64, sq = v + 128 * 64;
    {
        int r = t / 8;
        copy16(sm_address(kt, r, t % 8), x + Plane + (1792 + r % 5) * Width + 8 * (t % 8),
               r < 5 ? 16 : 0);
        copy16(sm_address(vt, r, t % 8), x + Plane * 2 + (1792 + r % 5) * Width + 8 * (t % 8),
               r < 5 ? 16 : 0);
    }
#pragma unroll
    for (int i = 0; i < Rows; i += Warps * 4) {
        int r = i + t / 8;
        auto g = r + r0;
        copy16(sm_address(sq, r, t % 8), x + (g < Length ? g : 0) * Width + 8 * (t % 8));
    }
    commit();
    wait();
    stage_tile(k, x + Plane + 13 * 128 * Width);

    float o[Fragments][8][4] = {}, sum[Fragments][2] = {}, mx[Fragments][2];
#pragma unroll
    for (int m = 0; m < Fragments; ++m) {
        mx[m][0] = mx[m][1] = -CUDART_INF_F;
    }
    key_tile<16, Fragments>(kt, vt, x, 14, sq, o, sum, mx);
    // Iterate backwards with two shared buffers and Q resident throughout.
#pragma unroll 1
    for (int j = 13; j >= 0; --j) {
        wait();
        stage_tile(v, x + Plane * 2 + j * 128 * Width);
        key_tile<128, Fragments>(k, v, x, j, sq, o, sum, mx);
    }
    if (Fragments == 1 && w != 0)
        return;
#pragma unroll
    for (int m = 0; m < Fragments; ++m) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float s = sum[m][r];
            s += __shfl_xor_sync(~0, s, 2);
            s += __shfl_xor_sync(~0, s, 1);
            float z = (s == 0.f || isnan(s)) ? 1.f : __frcp_rn(s);
            int row = r0 + (m * Warps + w) * 16 + l / 4 + r * 8;
            if (row < Length) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    *reinterpret_cast<unsigned*>(y + row * Width + i * 8 + 2 * (l % 4)) =
                        pack_output(o[m][i][r * 2] * z, o[m][i][r * 2 + 1] * z);
            }
        }
    }
}

__global__ void attention_1797(const half* __restrict__ qkv, half* __restrict__ y) {
    __shared__ __align__(16) half sm[128 * 64 * 3];
    // Adjacent blocks read adjacent heads. Schedule the five-query tail first.
    const int tile = 14 - blockIdx.x / 32;
    const int head = blockIdx.x % 32;
    if (tile == 14)
        query_tile<1>(qkv, y, sm, tile, head);
    else
        query_tile<2>(qkv, y, sm, tile, head);
}
}  // namespace

#ifdef H3_FP16_ATTENTION
cudaError_t launch_h3_fp16_attention(const void* qkv, void* output, int batch, cudaStream_t stream) {
#else
cudaError_t launch_h3_attention(const void* qkv, void* output, cudaStream_t stream) {
    constexpr int batch = 4;
#endif
    attention_1797<<<dim3(15 * 32, 1, batch), 128, 0, stream>>>(
        static_cast<const half*>(qkv), static_cast<half*>(output));
    return cudaGetLastError();
}

// SM120 H3 FP16 or INT8 projection with FP16 Q/K normalization and RoPE.
#include <cuda_fp16.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/gemm.h>

namespace {
using namespace cutlass::gemm;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

constexpr int K = 2048;
constexpr int N = 3 * K;
constexpr int Block = 128;
#ifdef H3_FP16_ATTENTION
using Input = cutlass::half_t;
constexpr int Columns = 256, Depth = 32;
#else
using Input = int8_t;
constexpr int Columns = 128, Depth = 64;
#endif
constexpr int Threads = 32 * (Block / 64) * (Columns / 64);

// Logical result planes are Q, K, V. Load from [32 heads, 3, 64] instead.
// Transpose each group of 16 columns so that one lane owns four consecutive
// values in each quarter of the head, matching the original RMS reduction.
struct HeadLayout {
    CUTLASS_HOST_DEVICE HeadLayout(cutlass::PitchLinearCoord, int64_t) {}

    CUTLASS_HOST_DEVICE int operator()(cutlass::PitchLinearCoord xy) const {
        int n = xy.strided();
        int col = (n % K) / 64 * 192 + n / K * 64 + (n % 64) / 16 * 16
                  + (n % 8) / 2 * 4 + n % 2 + (n / 8 % 2) * 2;
        return col * K + xy.contiguous();
    }
};

using Mma = typename threadblock::DefaultMma<
#ifdef H3_FP16_ATTENTION
    Input, Row, 8, Input, Col, 8, float, Row,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    GemmShape<Block, Columns, Depth>, GemmShape<64, 64, Depth>, GemmShape<16, 8, 16>,
    3, cutlass::arch::OpMultiplyAdd, false, SharedMemoryClearOption::kNone,
#else
    int8_t, Row, 16, int8_t, Col, 16, int, Row,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    GemmShape<Block, Block, 64>, GemmShape<64, 64, 64>, GemmShape<16, 8, 32>,
    3, cutlass::arch::OpMultiplyAddSaturate, false, SharedMemoryClearOption::kNone,
#endif
    false, false, cutlass::layout::NoPermute, HeadLayout>::ThreadblockMma;
using A = Mma::IteratorA;
using B = Mma::IteratorB;
static_assert(Mma::FragmentC::kElements == 128);

__global__ void __launch_bounds__(Threads) qkv_rope(
    Input* x, Input* weight, int rows, const float* scales, const float* gain,
    const half* bias, const half* cosine, const half* sine, half* output,
    A::Params pa, B::Params pb) {
    extern __shared__ __align__(16) unsigned char storage[];
#ifdef H3_FP16_ATTENTION
    const int M = rows;
#else
    constexpr int M = 4 * 1797;
#endif
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int m0 = blockIdx.y * Block, n0 = blockIdx.x * Columns;
    A a(pa, x, {M, K}, tid, {m0, 0});
    B b(pb, weight, {K, N}, tid, {0, n0});
    Mma mma(*reinterpret_cast<Mma::SharedStorage*>(storage), tid, warp, lane);
    Mma::FragmentC frag;
    frag.clear();
    mma(K / Depth, frag, a, b, frag);

    int row0 = m0 + warp % 2 * 64 + lane / 4;
    int head = n0 + warp / 2 * 64;
    int plane = head / K;
    int offset = (lane % 4) * 4;
    // Lanes past the row tail still participate in the warp shuffles.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = row0 + 8 * i;
        bool active = row < M;
#ifndef H3_FP16_ATTENTION
        float scale = active ? scales[row] : 0.f;
#endif
        float sum[4];
        alignas(8) half data[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = (head % K) / 64 * 192 + plane * 64 + offset + 16 * j;
            float ss = 0.f;
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int ix = 16 * (2 * j + d / 2) + 4 * (i / 2) + 2 * (i % 2) + d % 2;
#ifdef H3_FP16_ATTENTION
                float val = frag[ix] + __half2float(bias[col + d]);
#else
                float val = __fmaf_rn(__int2float_rn(frag[ix]) * scale,
                                      gain[col + d], __half2float(bias[col + d]));
#endif
                data[j][d] = __float2half_rn(val);
                float rounded = __half2float(data[j][d]);
                ss = __fadd_rn(ss, __fmul_rn(rounded, rounded));
            }
            sum[j] = ss;
        }
        if (plane != 2) {
            // Reproduce Q/K width-64 reductions in Triton's 8-row kernel.
            float norm = (sum[0] + sum[2]) + (sum[1] + sum[3]);
            norm += __shfl_xor_sync(0xffffffff, norm, 2);
            norm += __shfl_xor_sync(0xffffffff, norm, 1);
            float inv = rsqrtf(__fadd_rn(norm * (1.f / 64.f), 1.e-5f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    data[j][d] = __float2half_rn(__half2float(data[j][d]) * inv);
                }
            }
            // Rotate channels [0,48) by 24, leaving the last 16 untouched.
            #pragma unroll
            for (int d = 0; d < 4; d += 2) {
                half2 other[3];
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int l = (j + 1) % 3, r = (j + 2) % 3;
                    half2 left = __halves2half2(data[l][d], data[l][d + 1]);
                    half2 right = __halves2half2(data[r][d], data[r][d + 1]);
                    other[j] = __shfl_xor_sync(0xffffffff, offset >= 8 ? left : right, 2);
                }
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int channel = 16 * j + offset + d;
                    int idx = (active ? row : 0) * 48 + channel;
                    half2 z = __halves2half2(data[j][d], data[j][d + 1]);
                    half2 rr = channel < 24 ? __hneg2(other[j]) : other[j];
                    half2 value = __hadd2(
                        __hmul2_rn(z, *reinterpret_cast<const half2*>(cosine + idx)),
                        __hmul2_rn(rr, *reinterpret_cast<const half2*>(sine + idx)));
                    data[j][d] = value.x;
                    data[j][d + 1] = value.y;
                }
            }
        }
        if (active) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int idx = plane * M * K + row * K + head % K + offset + 16 * j;
                *reinterpret_cast<uint2*>(output + idx) = *reinterpret_cast<uint2*>(data[j]);
            }
        }
    }
}
}  // namespace

#ifdef H3_FP16_ATTENTION
cudaError_t launch_h3_fp16_qkv(void* x, void* w, const void* bias, const void* cosine,
                               const void* sine, void* output, int M, cudaStream_t stream) {
    const float *scales = nullptr, *gain = nullptr;
#else
cudaError_t launch_h3_qkv(void* x, const void* scales, void* w, const void* gain,
                          const void* bias, const void* cosine, const void* sine,
                          void* output, cudaStream_t stream) {
    constexpr int M = 4 * 1797;
#endif
    constexpr int bytes = sizeof(Mma::SharedStorage);
    auto status = cudaFuncSetAttribute(qkv_rope, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return status;
    dim3 grid(N / Columns, (M + Block - 1) / Block);
    qkv_rope<<<grid, Threads, bytes, stream>>>(
        static_cast<Input*>(x), static_cast<Input*>(w), M,
        static_cast<const float*>(scales), static_cast<const float*>(gain),
        static_cast<const half*>(bias), static_cast<const half*>(cosine),
        static_cast<const half*>(sine), static_cast<half*>(output),
        A::Params{Row(K)}, B::Params{Col(K)});
    return cudaGetLastError();
}

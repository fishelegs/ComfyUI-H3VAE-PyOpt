// Fixed-width H3 FP16 FFN up projection. External CUTLASS headers required.
#include <cuda_fp16.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/gemm.h>

namespace {
using namespace cutlass::gemm;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Half = cutlass::half_t;
constexpr int kInput = 2048;
constexpr int kHidden = 8192;
constexpr int kRows = 128;
constexpr int kCols = 256;
constexpr int kDepth = 32;
constexpr int kThreads = 256;

// Permute only B reads. A warp computes 64 columns, alternating groups of
// eight gate/up columns. Each lane owns four pairs of adjacent outputs.
// Their physical positions are consecutive, allowing a single 128-bit store.
struct GateLayout {
    CUTLASS_HOST_DEVICE
    GateLayout(cutlass::PitchLinearCoord, int64_t) {}

    CUTLASS_HOST_DEVICE
    int operator()(cutlass::PitchLinearCoord xy) const {
        int j = xy.strided();
        int channel = (j / 64) * 32 + ((j % 8) / 2) * 8 + (j % 2) + ((j / 16) % 4) * 2;
        int row = channel + ((j / 8) % 2) * kHidden;
        return row * kInput + xy.contiguous();
    }
};

using Mma = typename threadblock::DefaultMma<
    Half, Row, 8, Half, Col, 8, float, Row,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    GemmShape<kRows, kCols, kDepth>, GemmShape<64, 64, kDepth>,
    GemmShape<16, 8, 16>, 3, cutlass::arch::OpMultiplyAdd,
    false, SharedMemoryClearOption::kNone, false, false,
    cutlass::layout::NoPermute, GateLayout>::ThreadblockMma;

using A = Mma::IteratorA;
using B = Mma::IteratorB;
static_assert(Mma::FragmentC::kElements == 128);

__global__ void __launch_bounds__(kThreads) project(
    Half* x, Half* w, const half* bias, half* out, int rows,
    A::Params pa, B::Params pb) {
    extern __shared__ __align__(16) unsigned char storage[];
    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;
    int m0 = blockIdx.y * kRows;
    int n0 = blockIdx.x * kCols;
    A a(pa, x, {rows, kInput}, tid, {m0, 0});
    B b(pb, w, {kInput, 2 * kHidden}, tid, {0, n0});
    Mma mma(*reinterpret_cast<Mma::SharedStorage*>(storage), tid, warp, lane);
    Mma::FragmentC frag;
    frag.clear();
    mma(kInput / kDepth, frag, a, b, frag);

    // m16n8k16 holds two adjacent columns per lane, in two rows 8 apart.
    // The 64x64 warp uses column-major ordering of these MMA fragments.
    int first_row = m0 + (warp % 2) * 64 + lane / 4;
    int first_col = n0 / 2 + (warp / 2) * 32 + (lane % 4) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = first_row + i * 8;
        if (row < rows) {
            alignas(16) half values[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int col = first_col + j;
                int ix = 32 * (j / 2) + 4 * (i / 2) + 2 * (i % 2) + j % 2;
                // Preserve FP16 rounding after the FP32 linear projection.
                float gate = __half2float(__float2half_rn(frag[ix] + __half2float(bias[col])));
                float up = __half2float(__float2half_rn(frag[ix + 16] + __half2float(bias[col + kHidden])));
                float act;
                asm("div.full.f32 %0, %1, %2;" : "=f"(act) : "f"(gate), "f"(1.f + expf(-gate)));
                values[j] = __float2half_rn(act * up);
            }
            *reinterpret_cast<uint4*>(out + row * kHidden + first_col) =
                *reinterpret_cast<const uint4*>(values);
        }
    }
}
}  // namespace

cudaError_t launch_h3_ffn(void* x, void* w, const void* bias, void* out,
                         int rows, cudaStream_t stream) {
    constexpr int bytes = sizeof(Mma::SharedStorage);
    cudaError_t status = cudaFuncSetAttribute(project, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return status;
    dim3 grid(2 * kHidden / kCols, (rows + kRows - 1) / kRows);
    project<<<grid, kThreads, bytes, stream>>>(
        static_cast<Half*>(x), static_cast<Half*>(w), static_cast<const half*>(bias),
        static_cast<half*>(out), rows, A::Params{Row(kInput)}, B::Params{Col(kInput)});
    return cudaGetLastError();
}

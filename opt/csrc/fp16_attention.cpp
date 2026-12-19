#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

cudaError_t launch_h3_fp16_qkv(void*, void*, const void*, const void*, const void*, void*, int,
                               cudaStream_t);
cudaError_t launch_h3_fp16_attention(const void*, void*, int, cudaStream_t);

namespace {
bool supported_batch(int64_t batch) {
    return batch == 4 || batch == 8 || batch == 16;
}

void check_fp16(const at::Tensor& t, at::Device device, at::IntArrayRef shape) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == at::kHalf && t.sizes() == shape &&
                t.is_contiguous() && !t.is_neg() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "Expected aligned contiguous FP16 ", shape, " on ", device);
}

void check_sm120() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 12 && props->minor == 0, "H3 CUTLASS requires SM120");
}

at::Tensor fp16_qkv(const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias,
                    const at::Tensor& cosine, const at::Tensor& sine) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && supported_batch(x.size(0)),
                "H3 FP16 QKV expects 4, 8 or 16 CUDA tiles");
    auto batch = x.size(0);
    check_fp16(x, x.device(), {batch, 1797, 2048});
    check_fp16(w, x.device(), {6144, 2048});
    check_fp16(bias, x.device(), {6144});
    check_fp16(cosine, x.device(), {batch, 1797, 1, 48});
    check_fp16(sine, x.device(), {batch, 1797, 1, 48});
    const c10::cuda::CUDAGuard guard(x.device());
    check_sm120();
    auto out = at::empty({3, batch, 1797, 32, 64}, x.options());
    C10_CUDA_CHECK(launch_h3_fp16_qkv(x.data_ptr(), w.data_ptr(), bias.data_ptr(), cosine.data_ptr(),
                                     sine.data_ptr(), out.data_ptr(), batch * 1797,
                                     c10::cuda::getCurrentCUDAStream()));
    return out;
}

at::Tensor fp16_attention(const at::Tensor& qkv) {
    TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 5 && supported_batch(qkv.size(1)),
                "H3 FP16 attention expects 4, 8 or 16 CUDA tiles");
    auto batch = qkv.size(1);
    check_fp16(qkv, qkv.device(), {3, batch, 1797, 32, 64});
    const c10::cuda::CUDAGuard guard(qkv.device());
    check_sm120();
    auto out = at::empty({batch, 1797, 32, 64}, qkv.options());
    C10_CUDA_CHECK(launch_h3_fp16_attention(qkv.data_ptr(), out.data_ptr(), batch,
                                           c10::cuda::getCurrentCUDAStream()));
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(h3vae_cutlass, m) {
    m.def("fp16_qkv(Tensor x, Tensor weight, Tensor bias, Tensor cosine, Tensor sine) -> Tensor");
    m.def("fp16_attention(Tensor qkv) -> Tensor");
}
TORCH_LIBRARY_IMPL(h3vae_cutlass, CUDA, m) {
    m.impl("fp16_qkv", &fp16_qkv);
    m.impl("fp16_attention", &fp16_attention);
}

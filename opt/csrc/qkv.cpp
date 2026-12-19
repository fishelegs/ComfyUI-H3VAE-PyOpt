#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

cudaError_t launch_h3_qkv(void*, const void*, void*, const void*, const void*,
                          const void*, const void*, void*, cudaStream_t);

namespace {
at::Tensor qkv(const at::Tensor& x, const at::Tensor& scales, const at::Tensor& w,
               const at::Tensor& gain, const at::Tensor& bias,
               const at::Tensor& cosine, const at::Tensor& sine) {
    TORCH_CHECK(x.is_cuda(), "H3 INT8 QKV requires CUDA");
    auto check = [&](const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type &&
                    t.sizes() == shape && t.is_contiguous() && !t.is_neg() &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                    "Invalid H3 INT8 QKV input, expected aligned contiguous ", type,
                    " tensor of shape ", shape, " on ", x.device());
    };
    check(x, at::kChar, {7188, 2048});
    check(scales, at::kFloat, {7188, 1});
    check(w, at::kChar, {6144, 2048});
    check(gain, at::kFloat, {6144});
    check(bias, at::kHalf, {6144});
    check(cosine, at::kHalf, {4, 1797, 1, 48});
    check(sine, at::kHalf, {4, 1797, 1, 48});
    const c10::cuda::CUDAGuard guard(x.device());
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 12 && props->minor == 0, "H3 INT8 QKV requires SM120");
    auto out = at::empty({3, 4, 1797, 32, 64}, bias.options());
    C10_CUDA_CHECK(launch_h3_qkv(x.data_ptr(), scales.data_ptr(), w.data_ptr(),
                                gain.data_ptr(), bias.data_ptr(), cosine.data_ptr(),
                                sine.data_ptr(), out.data_ptr(), c10::cuda::getCurrentCUDAStream()));
    return out;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(h3vae_cutlass, m) {
    m.def("qkv(Tensor x, Tensor scales, Tensor w, Tensor gain, Tensor bias, "
          "Tensor cosine, Tensor sine) -> Tensor");
}
TORCH_LIBRARY_IMPL(h3vae_cutlass, CUDA, m) {
    m.impl("qkv", &qkv);
}

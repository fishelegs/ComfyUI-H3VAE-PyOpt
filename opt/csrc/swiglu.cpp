#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

cudaError_t launch_h3_ffn(void*, void*, const void*, void*, int, cudaStream_t);

namespace {
at::Tensor project(const at::Tensor& x, const at::Tensor& w, const at::Tensor& bias) {
    TORCH_CHECK(x.is_cuda() && x.dim() >= 2 && x.size(-1) == 2048 && x.numel() > 0,
                "H3 CUTLASS expects nonempty CUDA input with width 2048");
    TORCH_CHECK(w.dim() == 2 && w.size(0) == 16384 && w.size(1) == 2048 &&
                bias.dim() == 1 && bias.size(0) == 16384, "Invalid H3 projection parameters");
    for (const auto* t : {&x, &w, &bias}) {
        TORCH_CHECK(t->device() == x.device() && t->scalar_type() == at::kHalf &&
                    t->is_contiguous() && !t->is_neg() &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                    "H3 CUTLASS requires aligned contiguous FP16 tensors on one device");
    }
    int64_t rows = x.numel() / 2048;
    TORCH_CHECK(rows <= 262144, "H3 projection exceeds int32 output indexing");
    const c10::cuda::CUDAGuard guard(x.device());
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 12 && props->minor == 0, "H3 CUTLASS requires SM120");
    auto shape = x.sizes().vec();
    shape.back() = 8192;
    auto out = at::empty(shape, x.options());
    C10_CUDA_CHECK(launch_h3_ffn(x.data_ptr(), w.data_ptr(), bias.data_ptr(),
                                out.data_ptr(), rows, c10::cuda::getCurrentCUDAStream()));
    return out;
}
}  // namespace

TORCH_LIBRARY(h3vae_cutlass, m) {
    m.def("project(Tensor x, Tensor weight, Tensor bias) -> Tensor");
}
TORCH_LIBRARY_IMPL(h3vae_cutlass, CUDA, m) {
    m.impl("project", &project);
}

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cstdint>

// HIPRTC also compiles this kernel body directly.
__global__ void pairwise_hamming_similarity_kernel(
    const uint64_t* inflow, const uint64_t* outflow, float* output,
    int64_t rows, int64_t cols, int64_t words, int64_t feature_dim, int64_t window_count
) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) {
        return;
    }

    int mismatched_leaves = 0;
    for (int64_t word = 0; word < words; ++word) {
        const uint64_t diff = inflow[row * words + word] ^ outflow[col * words + word];
        // Fold each 3-bit group into its lowest bit, excluding the padding bit.
        const uint64_t mismatches = (diff | (diff >> 1) | (diff >> 2)) & 0x1249249249249249ULL;
        mismatched_leaves += __popcll(mismatches);
    }
    output[row * cols + col] = static_cast<float>(feature_dim)
        - static_cast<float>(2 * mismatched_leaves) / static_cast<float>(window_count);
}

namespace {

torch::Tensor similarity(
    const torch::Tensor& inflow, const torch::Tensor& outflow,
    int64_t feature_dim, int64_t window_count
) {
    TORCH_CHECK(inflow.is_cuda() && inflow.device() == outflow.device(), "Expected codes on the same GPU");
    TORCH_CHECK(inflow.scalar_type() == torch::kUInt64 && outflow.scalar_type() == torch::kUInt64,
                "Expected uint64 code words");
    TORCH_CHECK(inflow.dim() == 2 && outflow.dim() == 2 && inflow.size(1) == outflow.size(1),
                "Expected matching code widths");
    TORCH_CHECK(inflow.is_contiguous() && outflow.is_contiguous(), "Expected contiguous codes");
    TORCH_CHECK(inflow.size(0) > 0 && outflow.size(0) > 0 && feature_dim > 0 && window_count > 0,
                "Expected nonempty codes and positive similarity parameters");
    const c10::cuda::CUDAGuard guard(inflow.device());
    auto result = torch::empty({inflow.size(0), outflow.size(0)}, inflow.options().dtype(torch::kFloat32));
    constexpr unsigned int tile = 16;
    const dim3 block(tile, tile);
    const dim3 grid((outflow.size(0) + tile - 1) / tile, (inflow.size(0) + tile - 1) / tile);
    pairwise_hamming_similarity_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        inflow.data_ptr<uint64_t>(), outflow.data_ptr<uint64_t>(), result.data_ptr<float>(),
        inflow.size(0), outflow.size(0), inflow.size(1), feature_dim, window_count
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("similarity", &similarity);
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <vector>

namespace {

__global__ void pack_bool_to_uint64_kernel(
    const bool* __restrict__ input_ptr,
    uint64_t* __restrict__ output_ptr,
    int64_t rows,
    int64_t bit_dim,
    int64_t packed_words
) {
    const int64_t row_idx = static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(blockDim.y) + static_cast<int64_t>(threadIdx.y);
    const int64_t word_idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
    if (row_idx >= rows || word_idx >= packed_words) {
        return;
    }

    const bool* row_ptr = input_ptr + row_idx * bit_dim;
    uint64_t word = 0;
    const int64_t base = word_idx * 64;
    #pragma unroll
    for (int bit_idx = 0; bit_idx < 64; ++bit_idx) {
        if (row_ptr[base + bit_idx]) {
            word |= (static_cast<uint64_t>(1) << bit_idx);
        }
    }
    output_ptr[row_idx * packed_words + word_idx] = word;
}

__global__ void pairwise_hamming_similarity_kernel(
    const uint64_t* __restrict__ inflow_ptr,
    const uint64_t* __restrict__ outflow_ptr,
    float* __restrict__ output_ptr,
    int64_t rows,
    int64_t cols,
    int64_t packed_words,
    int64_t feature_dim,
    int64_t window_count
) {
    const int64_t row_idx = static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(blockDim.y) + static_cast<int64_t>(threadIdx.y);
    const int64_t col_idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
    if (row_idx >= rows || col_idx >= cols) {
        return;
    }

    const uint64_t* row_ptr = inflow_ptr + row_idx * packed_words;
    const uint64_t* col_ptr = outflow_ptr + col_idx * packed_words;
    int dist = 0;

    for (int64_t word_idx = 0; word_idx < packed_words; ++word_idx) {
        const unsigned long long xor_value = static_cast<unsigned long long>(row_ptr[word_idx] ^ col_ptr[word_idx]);
        dist += __popcll(xor_value);
    }

    output_ptr[row_idx * cols + col_idx] =
        static_cast<float>(feature_dim) - (static_cast<float>(dist) / static_cast<float>(window_count));
}

}  // namespace

torch::Tensor pack_bool_to_uint64_cuda(const torch::Tensor& bits) {
    TORCH_CHECK(bits.is_cuda(), "pack input must be CUDA/HIP tensor");
    TORCH_CHECK(bits.scalar_type() == torch::kBool, "pack input must be bool");
    TORCH_CHECK(bits.dim() >= 1, "pack input must have at least one dimension");
    TORCH_CHECK(bits.size(-1) % 64 == 0, "bit dimension must be divisible by 64");

    const auto input = bits.contiguous();
    c10::cuda::CUDAGuard device_guard(input.device());
    const int64_t bit_dim = input.size(-1);
    const int64_t packed_words = bit_dim / 64;
    const int64_t rows = input.numel() / bit_dim;

    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape.back() = packed_words;
    auto output = torch::zeros(out_shape, torch::TensorOptions().dtype(torch::kUInt64).device(input.device()));

    constexpr int threads_x = 16;
    constexpr int threads_y = 16;
    const dim3 block(threads_x, threads_y);
    const dim3 grid(
        static_cast<unsigned int>((packed_words + threads_x - 1) / threads_x),
        static_cast<unsigned int>((rows + threads_y - 1) / threads_y)
    );

    pack_bool_to_uint64_kernel<<<
        grid,
        block,
        0,
        at::cuda::getDefaultCUDAStream()
    >>>(
        input.data_ptr<bool>(),
        output.data_ptr<uint64_t>(),
        rows,
        bit_dim,
        packed_words
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor pairwise_hamming_similarity_cuda(
    const torch::Tensor& inflow_packed,
    const torch::Tensor& outflow_packed,
    int64_t feature_dim,
    int64_t window_count
) {
    TORCH_CHECK(inflow_packed.is_cuda(), "inflow must be CUDA/HIP tensor");
    TORCH_CHECK(outflow_packed.is_cuda(), "outflow must be CUDA/HIP tensor");
    TORCH_CHECK(inflow_packed.scalar_type() == torch::kUInt64, "packed inflow must be uint64");
    TORCH_CHECK(outflow_packed.scalar_type() == torch::kUInt64, "packed outflow must be uint64");
    TORCH_CHECK(inflow_packed.dim() == 2, "packed inflow must be [rows, packed_words]");
    TORCH_CHECK(outflow_packed.dim() == 2, "packed outflow must be [cols, packed_words]");
    TORCH_CHECK(inflow_packed.size(1) == outflow_packed.size(1), "packed word width mismatch");
    TORCH_CHECK(window_count > 0, "window_count must be positive");

    const auto inflow = inflow_packed.contiguous();
    const auto outflow = outflow_packed.contiguous();
    c10::cuda::CUDAGuard device_guard(inflow.device());

    auto output = torch::empty(
        {inflow.size(0), outflow.size(0)},
        torch::TensorOptions().dtype(torch::kFloat32).device(inflow.device())
    );

    constexpr int threads_x = 16;
    constexpr int threads_y = 16;
    const dim3 block(threads_x, threads_y);
    const dim3 grid(
        static_cast<unsigned int>((outflow.size(0) + threads_x - 1) / threads_x),
        static_cast<unsigned int>((inflow.size(0) + threads_y - 1) / threads_y)
    );

    pairwise_hamming_similarity_kernel<<<
        grid,
        block,
        0,
        at::cuda::getDefaultCUDAStream()
    >>>(
        inflow.data_ptr<uint64_t>(),
        outflow.data_ptr<uint64_t>(),
        output.data_ptr<float>(),
        inflow.size(0),
        outflow.size(0),
        inflow.size(1),
        feature_dim,
        window_count
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

#include <torch/extension.h>

#include <cstdint>
#include <vector>

torch::Tensor pack_bool_to_uint64_cuda(const torch::Tensor& bits);
torch::Tensor pairwise_hamming_similarity_cuda(
    const torch::Tensor& inflow_packed,
    const torch::Tensor& outflow_packed,
    int64_t feature_dim,
    int64_t window_count
);

namespace {

torch::Tensor pack_bool_to_uint64_cpu(const torch::Tensor& bits) {
    TORCH_CHECK(bits.device().is_cpu(), "CPU pack expects input on CPU");
    TORCH_CHECK(bits.scalar_type() == torch::kBool, "pack input must be bool");
    TORCH_CHECK(bits.dim() >= 1, "pack input must have at least one dimension");
    TORCH_CHECK(bits.size(-1) % 64 == 0, "bit dimension must be divisible by 64");

    auto input = bits.contiguous();
    const int64_t bit_dim = input.size(-1);
    const int64_t packed_words = bit_dim / 64;
    const int64_t rows = input.numel() / bit_dim;

    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape.back() = packed_words;
    auto output = torch::zeros(out_shape, torch::TensorOptions().dtype(torch::kUInt64).device(input.device()));

    const bool* input_ptr = input.data_ptr<bool>();
    auto* output_ptr = output.data_ptr<uint64_t>();

    for (int64_t row_idx = 0; row_idx < rows; ++row_idx) {
        const bool* row_ptr = input_ptr + row_idx * bit_dim;
        uint64_t* out_row_ptr = output_ptr + row_idx * packed_words;
        for (int64_t word_idx = 0; word_idx < packed_words; ++word_idx) {
            uint64_t word = 0;
            const int64_t base = word_idx * 64;
            for (int64_t bit_idx = 0; bit_idx < 64; ++bit_idx) {
                if (row_ptr[base + bit_idx]) {
                    word |= (static_cast<uint64_t>(1) << bit_idx);
                }
            }
            out_row_ptr[word_idx] = word;
        }
    }
    return output;
}

torch::Tensor pairwise_hamming_similarity_cpu(
    const torch::Tensor& inflow_packed,
    const torch::Tensor& outflow_packed,
    int64_t feature_dim,
    int64_t window_count
) {
    TORCH_CHECK(inflow_packed.device().is_cpu(), "CPU implementation expects inflow on CPU");
    TORCH_CHECK(outflow_packed.device().is_cpu(), "CPU implementation expects outflow on CPU");
    TORCH_CHECK(inflow_packed.scalar_type() == torch::kUInt64, "packed inflow must be uint64");
    TORCH_CHECK(outflow_packed.scalar_type() == torch::kUInt64, "packed outflow must be uint64");
    TORCH_CHECK(inflow_packed.dim() == 2, "packed inflow must be [rows, packed_words]");
    TORCH_CHECK(outflow_packed.dim() == 2, "packed outflow must be [cols, packed_words]");
    TORCH_CHECK(inflow_packed.size(1) == outflow_packed.size(1), "packed word width mismatch");
    TORCH_CHECK(window_count > 0, "window_count must be positive");

    auto inflow = inflow_packed.contiguous();
    auto outflow = outflow_packed.contiguous();
    auto result = torch::empty({inflow.size(0), outflow.size(0)}, torch::TensorOptions().dtype(torch::kFloat32).device(inflow.device()));

    const auto* inflow_ptr = inflow.data_ptr<uint64_t>();
    const auto* outflow_ptr = outflow.data_ptr<uint64_t>();
    auto* result_ptr = result.data_ptr<float>();
    const int64_t packed_words = inflow.size(1);
    const int64_t rows = inflow.size(0);
    const int64_t cols = outflow.size(0);

    for (int64_t row_idx = 0; row_idx < rows; ++row_idx) {
        const uint64_t* row_ptr = inflow_ptr + row_idx * packed_words;
        for (int64_t col_idx = 0; col_idx < cols; ++col_idx) {
            const uint64_t* col_ptr = outflow_ptr + col_idx * packed_words;
            int64_t dist = 0;
            for (int64_t word_idx = 0; word_idx < packed_words; ++word_idx) {
                dist += static_cast<int64_t>(__builtin_popcountll(row_ptr[word_idx] ^ col_ptr[word_idx]));
            }
            result_ptr[row_idx * cols + col_idx] = static_cast<float>(feature_dim) - (static_cast<float>(dist) / static_cast<float>(window_count));
        }
    }
    return result;
}

}  // namespace

torch::Tensor pack_bool_to_uint64(const torch::Tensor& bits) {
    TORCH_CHECK(bits.scalar_type() == torch::kBool, "pack input must be bool");
    TORCH_CHECK(bits.dim() >= 1, "pack input must have at least one dimension");
    TORCH_CHECK(bits.size(-1) % 64 == 0, "bit dimension must be divisible by 64");
    if (bits.is_cuda()) {
        return pack_bool_to_uint64_cuda(bits);
    }
    return pack_bool_to_uint64_cpu(bits);
}

torch::Tensor pairwise_hamming_similarity(
    const torch::Tensor& inflow_packed,
    const torch::Tensor& outflow_packed,
    int64_t feature_dim,
    int64_t window_count
) {
    TORCH_CHECK(inflow_packed.scalar_type() == torch::kUInt64, "packed inflow must be uint64");
    TORCH_CHECK(outflow_packed.scalar_type() == torch::kUInt64, "packed outflow must be uint64");
    TORCH_CHECK(inflow_packed.dim() == 2, "packed inflow must be [rows, packed_words]");
    TORCH_CHECK(outflow_packed.dim() == 2, "packed outflow must be [cols, packed_words]");
    TORCH_CHECK(inflow_packed.size(1) == outflow_packed.size(1), "packed word width mismatch");
    TORCH_CHECK(feature_dim > 0, "feature_dim must be positive");
    TORCH_CHECK(window_count > 0, "window_count must be positive");
    TORCH_CHECK(inflow_packed.device() == outflow_packed.device(), "packed tensors must be on the same device");

    if (inflow_packed.is_cuda()) {
        return pairwise_hamming_similarity_cuda(inflow_packed, outflow_packed, feature_dim, window_count);
    }
    return pairwise_hamming_similarity_cpu(inflow_packed, outflow_packed, feature_dim, window_count);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_bool_to_uint64", &pack_bool_to_uint64, "Pack bool embeddings into uint64 words");
    m.def(
        "pairwise_hamming_similarity",
        &pairwise_hamming_similarity,
        "Pairwise Hamming similarity for packed uint64 embeddings"
    );
}

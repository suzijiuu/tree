// Two ten-tree gates followed by compacted suffix comparisons in each tile.
__global__ void leaf_id3_prefix_gate(
    const uint64_t* inflow_prefix, const uint64_t* outflow_prefix,
    const uint64_t* inflow_suffix, const uint64_t* outflow_suffix, float* out,
    int64_t rows, int64_t cols, int64_t width, int64_t first_min, int64_t second_min
#if PREFIX_GATE_TOP2
    , uint64_t* row_top, uint64_t* col_top, int64_t row_offset, int64_t col_offset
#endif
) {
    constexpr int tile_rows = 8;
    constexpr int tile_cols = 256;
    constexpr int suffix_words = PREFIX_GATE_SUFFIX_WORDS;
    constexpr uint64_t group_mask = 0x1249249249249249ULL;
    constexpr unsigned prefix_mask = 0x09249249U;
    __shared__ unsigned queue[tile_rows * tile_cols];
    __shared__ unsigned queue_size;
#if PREFIX_GATE_TOP2
    __shared__ unsigned tile[tile_rows * tile_cols];
    __shared__ unsigned wave_best[tile_rows * tile_cols * 2 / 32];
    const int64_t row_base = row_offset;
    const int64_t col_base = col_offset;
#else
    constexpr int64_t row_base = 0, col_base = 0;
#endif

    const unsigned lane = threadIdx.x % warpSize;
    const int64_t start_row = static_cast<int64_t>(blockIdx.y) * tile_rows;
    const int64_t start_col = static_cast<int64_t>(blockIdx.x) * tile_cols;
    const int64_t col = start_col + threadIdx.x;
    const uint64_t col_prefix = col < cols ? outflow_prefix[col_base + col] : 0;
    if (threadIdx.x == 0) queue_size = 0;
    __syncthreads();

    for (int offset = 0; offset < tile_rows; ++offset) {
        const int64_t row = start_row + offset;
        int differences = 0;
        bool keep = false;
        if (row < rows && col < cols) {
            const uint64_t bits = inflow_prefix[row_base + row] ^ col_prefix;
            const unsigned first = static_cast<unsigned>(bits);
            differences = __popc((first | (first >> 1) | (first >> 2)) & prefix_mask);
            if (10 - differences >= first_min) {
                const unsigned second = static_cast<unsigned>(bits >> 32);
                differences += __popc((second | (second >> 1) | (second >> 2)) & prefix_mask);
                keep = 20 - differences >= second_min;
            }
#if !PREFIX_GATE_TOP2
            if (!keep) out[row * cols + col] = -1.0f;
#endif
        }
#if PREFIX_GATE_TOP2
        if (!keep) tile[offset * tile_cols + threadIdx.x] = 0;
#endif

        const unsigned long long votes = __ballot(keep);
        unsigned base = 0;
        if (lane == 0 && votes) base = atomicAdd(&queue_size, __popcll(votes));
        base = __shfl(base, 0);
        if (keep) {
            const unsigned before = __popcll(votes & ((1ULL << lane) - 1));
            const unsigned pair_in_tile = offset * tile_cols + threadIdx.x;
            queue[base + before] = (differences << 11) | pair_in_tile;
        }
    }

    __syncthreads();
    for (unsigned slot = threadIdx.x; slot < queue_size; slot += tile_cols) {
        const unsigned entry = queue[slot];
        const int64_t row = start_row + ((entry >> 8) & 7U);
        const int64_t col = start_col + (entry & 255U);
        int differences = entry >> 11;
        #pragma unroll
        for (int word = 0; word < suffix_words; ++word) {
            const uint64_t bits = inflow_suffix[(row_base + row) * suffix_words + word]
                                ^ outflow_suffix[(col_base + col) * suffix_words + word];
            differences += __popcll((bits | (bits >> 1) | (bits >> 2)) & group_mask);
        }
#if PREFIX_GATE_TOP2
        tile[entry & 2047U] = static_cast<unsigned>(width - 2 * differences + 1);
#else
        out[row * cols + col] = static_cast<float>(width - 2 * differences);
#endif
    }
#if PREFIX_GATE_TOP2
    __syncthreads();

    // The integer key orders by similarity, then by candidate index. The value
    // displaced by each atomic insertion is eligible for second place.
    auto merge = [](uint64_t* dst, uint64_t first, uint64_t second) {
        if (first > __atomic_load_n(dst + 1, __ATOMIC_RELAXED)) {
            const uint64_t previous = atomicMax(dst, first);
            const uint64_t runner_up = previous < first ? previous : first;
            atomicMax(dst + 1, runner_up > second ? runner_up : second);
        }
    };
    if (col < cols) {
        uint64_t first = 0, second = 0;
        for (int rr = 0; rr < tile_rows; ++rr) {
            const uint64_t score = tile[rr * tile_cols + threadIdx.x];
            const uint64_t key = score ? (score << 32) | (row_base + start_row + rr) : 0;
            if (key > first) {
                second = first;
                first = key;
            } else if (key > second) {
                second = key;
            }
        }
        merge(col_top + 2 * (col_base + col), first, second);
    }

    const int waves = tile_cols / warpSize;
    const int wave = threadIdx.x / warpSize;
    for (int rr = 0; rr < tile_rows; ++rr) {
        const unsigned score = tile[rr * tile_cols + threadIdx.x];
        unsigned first = score ? (score << 8) | threadIdx.x : 0;
        unsigned second = 0;
        for (int step = warpSize / 2; step > 0; step /= 2) {
            const unsigned other_first = __shfl_down(first, step);
            const unsigned other_second = __shfl_down(second, step);
            if (lane + step < warpSize) {
                if (other_first > first) {
                    second = first > other_second ? first : other_second;
                    first = other_first;
                } else if (other_first > second) {
                    second = other_first;
                }
            }
        }
        if (lane == 0) {
            wave_best[2 * (rr * waves + wave)] = first;
            wave_best[2 * (rr * waves + wave) + 1] = second;
        }
    }
    __syncthreads();
    if (threadIdx.x < tile_rows && start_row + threadIdx.x < rows) {
        unsigned first = 0, second = 0;
        for (int item = 0; item < 2 * waves; ++item) {
            const unsigned key = wave_best[2 * waves * threadIdx.x + item];
            if (key > first) {
                second = first;
                first = key;
            } else if (key > second) {
                second = key;
            }
        }
        auto global_key = [=](unsigned key) -> uint64_t {
            return key ? (static_cast<uint64_t>(key >> 8) << 32) | (col_base + start_col + (key & 255U)) : 0;
        };
        merge(row_top + 2 * (row_base + start_row + threadIdx.x), global_key(first), global_key(second));
    }
#endif
}

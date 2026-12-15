#include <cstdint>
#include <cstring>
#include <cstddef>

extern "C" void packed_hamming(const uint8_t* a, const uint8_t* b,
                                size_t rows, size_t cols, size_t bytes, int32_t* out) {
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            int32_t count = 0;
            size_t k = 0;
            for (; k + 8 <= bytes; k += 8) {
                uint64_t x, y;
                std::memcpy(&x, a + i * bytes + k, 8);
                std::memcpy(&y, b + j * bytes + k, 8);
                count += __builtin_popcountll(x ^ y);
            }
            for (; k < bytes; ++k) count += __builtin_popcount(a[i * bytes + k] ^ b[j * bytes + k]);
            out[i * cols + j] = count;
        }
    }
}

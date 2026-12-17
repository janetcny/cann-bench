// Ordered BF16 microkernel for the qualified AArch64 OpenBLAS TSV110 ABI.
// Each NEON lane accumulates one output in the original K panel order.
#include <arm_neon.h>
#include <cstdint>
#include <cstring>

using Kernel = int (*)(long, long, long, float, const uint16_t *,
                       const uint16_t *, float *, long);
static Kernel fallback_kernel;
static thread_local uint64_t fast_calls;
static thread_local uint64_t fallback_calls;

extern "C" void original_bf16_kernel(Kernel kernel) {
    fallback_kernel = kernel;
}

extern "C" uint64_t bf16_calls(int fallback) {
    return fallback ? fallback_calls : fast_calls;
}

static uint32_t read_pair(const uint16_t *value) {
    uint32_t pair;
    std::memcpy(&pair, value, sizeof(pair));
    return pair;
}

static float32x4_t expand_pairs(uint32_t low, uint32_t high) {
    const uint64_t bits = low | (uint64_t(high) << 32);
    return vreinterpretq_f32_u32(vshll_n_u16(vcreate_u16(bits), 16));
}

template <int rows>
static void tile(long k, float alpha, const uint16_t *a, const uint16_t *b,
                 float *c, long ldc) {
    auto sum0 = vdupq_n_f32(0.0f);
    auto sum1 = vdupq_n_f32(0.0f);
    const auto *other_rows = a + 2 * k;
    for (long q = 0; q < 2 * k; q += 2) {
        const auto av = expand_pairs(read_pair(a + q), rows == 4 ? read_pair(other_rows + q) : 0);
        const auto bv = expand_pairs(read_pair(b + q), 0);
        sum0 = vfmaq_laneq_f32(sum0, av, bv, 0);
        sum1 = vfmaq_laneq_f32(sum1, av, bv, 1);
    }
    if constexpr (rows == 4) {
        vst1q_f32(c, vfmaq_n_f32(vld1q_f32(c), sum0, alpha));
        vst1q_f32(c + ldc, vfmaq_n_f32(vld1q_f32(c + ldc), sum1, alpha));
    } else {
        vst1_f32(c, vfma_n_f32(vld1_f32(c), vget_low_f32(sum0), alpha));
        vst1_f32(c + ldc, vfma_n_f32(vld1_f32(c + ldc), vget_low_f32(sum1), alpha));
    }
}

extern "C" int ordered_bf16(long m, long n, long k, float alpha, const uint16_t *a,
                             const uint16_t *b, float *c, long ldc) {
    if (m <= 0 || n <= 0 || k <= 0 || m % 2 || n % 2) {
        ++fallback_calls;
        return fallback_kernel(m, n, k, alpha, a, b, c, ldc);
    }
    ++fast_calls;
    for (long j = 0; j < n; j += 2) {
        long i = 0;
        for (; i + 4 <= m; i += 4) {
            tile<4>(k, alpha, a + i * k, b + j * k, c + j * ldc + i, ldc);
        }
        if (i < m) {
            tile<2>(k, alpha, a + i * k, b + j * k, c + j * ldc + i, ldc);
        }
    }
    return 0;
}

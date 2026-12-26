#include "edgequant/model_int8.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace edgequant {

bool is_avx2_enabled() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

namespace detail {

void conv1d_relu_int8_avx2(
    const std::int8_t* input,
    const std::int8_t* weight,
    const std::int32_t* bias,
    const std::int32_t* mult,
    const std::int32_t* shift,
    std::int8_t* output,
    int c_in,
    int c_out,
    int len,
    int kernel_size,
    int padding
) {
#if defined(__AVX2__)
    for (int oc = 0; oc < c_out; ++oc) {
        const std::int32_t b = bias[oc];
        alignas(32) std::int32_t acc[kInputLength];
        for (int t = 0; t < len; ++t) {
            acc[t] = b;
        }

        const std::int8_t* w_oc = weight + static_cast<std::size_t>(oc) * c_in * kernel_size;
        for (int ic = 0; ic < c_in; ++ic) {
            const std::int8_t* in_ic = input + static_cast<std::size_t>(ic) * len;
            const std::int8_t* w_k = w_oc + static_cast<std::size_t>(ic) * kernel_size;

            for (int ki = 0; ki < kernel_size; ++ki) {
                const std::int32_t w_val = static_cast<std::int32_t>(w_k[ki]);
                if (w_val == 0) {
                    continue;
                }

                const int offset  = ki - padding;
                const int t_start = (offset < 0) ? -offset : 0;
                const int t_end   = (offset > 0) ? (len - offset) : len;
                const int count   = t_end - t_start;

                const std::int8_t* in_seg = in_ic + (t_start + offset);
                std::int32_t* acc_seg = acc + t_start;

                const __m256i vw = _mm256_set1_epi32(w_val);
                int i = 0;
                for (; i + 8 <= count; i += 8) {
                    const __m128i vi8   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in_seg + i));
                    const __m256i vi32  = _mm256_cvtepi8_epi32(vi8);
                    const __m256i vprod = _mm256_mullo_epi32(vi32, vw);
                    const __m256i vacc  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_seg + i));
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i*>(acc_seg + i),
                        _mm256_add_epi32(vacc, vprod)
                    );
                }
                for (; i < count; ++i) {
                    acc_seg[i] += static_cast<std::int32_t>(in_seg[i]) * w_val;
                }
            }
        }

        const std::int64_t m = static_cast<std::int64_t>(mult[oc]);
        const int sh = shift[oc];
        const std::int64_t round_offset = (sh > 0) ? (std::int64_t{1} << (sh - 1)) : std::int64_t{0};
        std::int8_t* out_oc = output + static_cast<std::size_t>(oc) * len;

        for (int t = 0; t < len; ++t) {
            const std::int32_t v = acc[t];
            if (v <= 0) {
                out_oc[t] = 0;
            } else {
                const std::int64_t q = (static_cast<std::int64_t>(v) * m + round_offset) >> sh;
                out_oc[t] = static_cast<std::int8_t>(q > 127 ? 127 : q);
            }
        }
    }
#else
    conv1d_relu_int8_opt(input, weight, bias, mult, shift, output, c_in, c_out, len, kernel_size, padding);
#endif
}

}  // namespace detail

}  // namespace edgequant

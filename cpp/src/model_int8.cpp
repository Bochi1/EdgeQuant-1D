#include "edgequant/model_int8.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace edgequant {

namespace {

template <typename T>
bool read_exact(std::ifstream& ifs, T* dst, std::size_t count) {
    const std::streamsize bytes = static_cast<std::streamsize>(count * sizeof(T));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst), bytes));
}

void conv1d_relu_int8_scalar(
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
    for (int oc = 0; oc < c_out; ++oc) {
        const std::int32_t b = bias[oc];
        const std::int64_t m = static_cast<std::int64_t>(mult[oc]);
        const int sh = shift[oc];
        const std::int64_t round_offset = (sh > 0) ? (std::int64_t{1} << (sh - 1)) : std::int64_t{0};

        const std::int8_t* w_oc = weight + static_cast<std::size_t>(oc) * c_in * kernel_size;
        std::int8_t* out_oc = output + static_cast<std::size_t>(oc) * len;

        for (int t = 0; t < len; ++t) {
            std::int32_t acc = b;
            for (int ic = 0; ic < c_in; ++ic) {
                const std::int8_t* in_ic = input + static_cast<std::size_t>(ic) * len;
                const std::int8_t* w_k = w_oc + static_cast<std::size_t>(ic) * kernel_size;
                for (int ki = 0; ki < kernel_size; ++ki) {
                    const int in_pos = t + ki - padding;
                    if (in_pos >= 0 && in_pos < len) {
                        acc += static_cast<std::int32_t>(in_ic[in_pos]) *
                               static_cast<std::int32_t>(w_k[ki]);
                    }
                }
            }

            if (acc <= 0) {
                out_oc[t] = 0;
            } else {
                const std::int64_t prod = static_cast<std::int64_t>(acc) * m;
                const std::int64_t q = (prod + round_offset) >> sh;
                out_oc[t] = static_cast<std::int8_t>(q > 127 ? 127 : q);
            }
        }
    }
}

void max_pool1d_2_int8(const std::int8_t* input, std::int8_t* output, int channels, int in_len) {
    const int out_len = in_len / 2;
    for (int c = 0; c < channels; ++c) {
        const std::int8_t* in_c = input + static_cast<std::size_t>(c) * in_len;
        std::int8_t* out_c = output + static_cast<std::size_t>(c) * out_len;
        for (int t = 0; t < out_len; ++t) {
            out_c[t] = std::max(in_c[2 * t], in_c[2 * t + 1]);
        }
    }
}

void global_avg_pool1d_32_int8(const std::int8_t* input, std::int8_t* output, int channels) {
    constexpr int kLen = 32;
    for (int c = 0; c < channels; ++c) {
        const std::int8_t* in_c = input + static_cast<std::size_t>(c) * kLen;
        std::int32_t sum = 0;
        for (int t = 0; t < kLen; ++t) {
            sum += static_cast<std::int32_t>(in_c[t]);
        }
        const std::int32_t avg = (sum + 16) >> 5;
        output[c] = static_cast<std::int8_t>(avg > 127 ? 127 : (avg < 0 ? 0 : avg));
    }
}

void linear_int8_to_q10(
    const std::int8_t* input,
    const std::int8_t* weight,
    const std::int32_t* bias,
    const std::int32_t* mult,
    const std::int32_t* shift,
    std::int32_t* output,
    int in_features,
    int out_features
) {
    for (int oc = 0; oc < out_features; ++oc) {
        const std::int8_t* w_oc = weight + static_cast<std::size_t>(oc) * in_features;
        std::int32_t acc = bias[oc];
        for (int ic = 0; ic < in_features; ++ic) {
            acc += static_cast<std::int32_t>(input[ic]) * static_cast<std::int32_t>(w_oc[ic]);
        }

        const std::int64_t prod = static_cast<std::int64_t>(acc) * static_cast<std::int64_t>(mult[oc]);
        const int sh = shift[oc];
        const std::int64_t round_offset = (sh > 0) ? (std::int64_t{1} << (sh - 1)) : std::int64_t{0};

        const std::int64_t res = (prod >= 0)
            ? ((prod + round_offset) >> sh)
            : -((-prod + round_offset) >> sh);
        output[oc] = static_cast<std::int32_t>(res);
    }
}

template <typename ConvFn>
void run_int8_pipeline(
    ConvFn conv_fn,
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
) {
    conv_fn(
        input_q, weights.conv1_w.data(), weights.conv1_b.data(),
        weights.conv1_mult.data(), weights.conv1_shift.data(), ws.buf_a.data(),
        kInputChannels, kConv1OutC, kInputLength, kConv1K, kConv1Pad
    );
    max_pool1d_2_int8(ws.buf_a.data(), ws.buf_b.data(), kConv1OutC, kInputLength);

    conv_fn(
        ws.buf_b.data(), weights.conv2_w.data(), weights.conv2_b.data(),
        weights.conv2_mult.data(), weights.conv2_shift.data(), ws.buf_a.data(),
        kConv1OutC, kConv2OutC, kPool1Len, kConv2K, kConv2Pad
    );
    max_pool1d_2_int8(ws.buf_a.data(), ws.buf_b.data(), kConv2OutC, kPool1Len);

    conv_fn(
        ws.buf_b.data(), weights.conv3_w.data(), weights.conv3_b.data(),
        weights.conv3_mult.data(), weights.conv3_shift.data(), ws.buf_a.data(),
        kConv2OutC, kConv3OutC, kPool2Len, kConv3K, kConv3Pad
    );
    global_avg_pool1d_32_int8(ws.buf_a.data(), ws.buf_b.data(), kConv3OutC);

    linear_int8_to_q10(
        ws.buf_b.data(), weights.fc_w.data(), weights.fc_b.data(),
        weights.fc_mult.data(), weights.fc_shift.data(), logits_q10_out,
        kConv3OutC, kNumClasses
    );
}

template <typename ConvFn>
void run_int8_trace_pipeline(
    ConvFn conv_fn,
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
) {
    conv_fn(
        input_q, weights.conv1_w.data(), weights.conv1_b.data(),
        weights.conv1_mult.data(), weights.conv1_shift.data(), ws.buf_a.data(),
        kInputChannels, kConv1OutC, kInputLength, kConv1K, kConv1Pad
    );
    max_pool1d_2_int8(ws.buf_a.data(), ws.buf_b.data(), kConv1OutC, kInputLength);
    std::copy_n(ws.buf_b.data(), kPool1Size, trace.after_pool1.data());

    conv_fn(
        ws.buf_b.data(), weights.conv2_w.data(), weights.conv2_b.data(),
        weights.conv2_mult.data(), weights.conv2_shift.data(), ws.buf_a.data(),
        kConv1OutC, kConv2OutC, kPool1Len, kConv2K, kConv2Pad
    );
    max_pool1d_2_int8(ws.buf_a.data(), ws.buf_b.data(), kConv2OutC, kPool1Len);
    std::copy_n(ws.buf_b.data(), kPool2Size, trace.after_pool2.data());

    conv_fn(
        ws.buf_b.data(), weights.conv3_w.data(), weights.conv3_b.data(),
        weights.conv3_mult.data(), weights.conv3_shift.data(), ws.buf_a.data(),
        kConv2OutC, kConv3OutC, kPool2Len, kConv3K, kConv3Pad
    );
    std::copy_n(ws.buf_a.data(), kConv3ReluSize, trace.after_conv3_relu.data());

    global_avg_pool1d_32_int8(ws.buf_a.data(), ws.buf_b.data(), kConv3OutC);
    std::copy_n(ws.buf_b.data(), kGapSize, trace.after_gap.data());

    linear_int8_to_q10(
        ws.buf_b.data(), weights.fc_w.data(), weights.fc_b.data(),
        weights.fc_mult.data(), weights.fc_shift.data(), trace.logits_q10.data(),
        kConv3OutC, kNumClasses
    );
}

}  // namespace

namespace detail {

void conv1d_relu_int8_opt(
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

                for (int i = 0; i < count; ++i) {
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
}

}  // namespace detail

bool load_weights_int8(const std::string& path, WeightsINT8& weights) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }

    const bool ok =
        read_exact(ifs, &weights.input_scale, 1) &&

        read_exact(ifs, weights.conv1_w.data(), weights.conv1_w.size()) &&
        read_exact(ifs, weights.conv1_b.data(), weights.conv1_b.size()) &&
        read_exact(ifs, weights.conv1_mult.data(), weights.conv1_mult.size()) &&
        read_exact(ifs, weights.conv1_shift.data(), weights.conv1_shift.size()) &&

        read_exact(ifs, weights.conv2_w.data(), weights.conv2_w.size()) &&
        read_exact(ifs, weights.conv2_b.data(), weights.conv2_b.size()) &&
        read_exact(ifs, weights.conv2_mult.data(), weights.conv2_mult.size()) &&
        read_exact(ifs, weights.conv2_shift.data(), weights.conv2_shift.size()) &&

        read_exact(ifs, weights.conv3_w.data(), weights.conv3_w.size()) &&
        read_exact(ifs, weights.conv3_b.data(), weights.conv3_b.size()) &&
        read_exact(ifs, weights.conv3_mult.data(), weights.conv3_mult.size()) &&
        read_exact(ifs, weights.conv3_shift.data(), weights.conv3_shift.size()) &&

        read_exact(ifs, weights.fc_w.data(), weights.fc_w.size()) &&
        read_exact(ifs, weights.fc_b.data(), weights.fc_b.size()) &&
        read_exact(ifs, weights.fc_mult.data(), weights.fc_mult.size()) &&
        read_exact(ifs, weights.fc_shift.data(), weights.fc_shift.size());

    return ok && (ifs.peek() == std::ifstream::traits_type::eof());
}

void quantize_input_fp32_to_int8(
    const float* input_fp32,
    std::int8_t* input_int8,
    std::size_t size,
    float input_scale
) {
    const float inv_scale = 1.0f / input_scale;
    for (std::size_t i = 0; i < size; ++i) {
        const long q = std::lrint(input_fp32[i] * inv_scale);
        const long clamped = (q > 127L) ? 127L : (q < -127L ? -127L : q);
        input_int8[i] = static_cast<std::int8_t>(clamped);
    }
}

void forward_int8(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
) {
    run_int8_pipeline(conv1d_relu_int8_scalar, weights, ws, input_q, logits_q10_out);
}

void forward_int8_with_trace(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
) {
    run_int8_trace_pipeline(conv1d_relu_int8_scalar, weights, ws, input_q, trace);
}

void forward_int8_opt(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
) {
    run_int8_pipeline(detail::conv1d_relu_int8_opt, weights, ws, input_q, logits_q10_out);
}

void forward_int8_opt_with_trace(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
) {
    run_int8_trace_pipeline(detail::conv1d_relu_int8_opt, weights, ws, input_q, trace);
}

void forward_int8_avx2(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
) {
    run_int8_pipeline(detail::conv1d_relu_int8_avx2, weights, ws, input_q, logits_q10_out);
}

void forward_int8_avx2_with_trace(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
) {
    run_int8_trace_pipeline(detail::conv1d_relu_int8_avx2, weights, ws, input_q, trace);
}

int argmax_i32(const std::int32_t* data, int size) {
    int best_idx = 0;
    std::int32_t best_val = data[0];
    for (int i = 1; i < size; ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return best_idx;
}

}  // namespace edgequant

#pragma once

#include "edgequant/model_fp32.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace edgequant {

struct WeightsINT8 {
    float input_scale = 1.0f;

    std::array<std::int8_t,  kConv1OutC * kInputChannels * kConv1K> conv1_w{};
    std::array<std::int32_t, kConv1OutC>                            conv1_b{};
    std::array<std::int32_t, kConv1OutC>                            conv1_mult{};
    std::array<std::int32_t, kConv1OutC>                            conv1_shift{};

    std::array<std::int8_t,  kConv2OutC * kConv1OutC * kConv2K>     conv2_w{};
    std::array<std::int32_t, kConv2OutC>                            conv2_b{};
    std::array<std::int32_t, kConv2OutC>                            conv2_mult{};
    std::array<std::int32_t, kConv2OutC>                            conv2_shift{};

    std::array<std::int8_t,  kConv3OutC * kConv2OutC * kConv3K>     conv3_w{};
    std::array<std::int32_t, kConv3OutC>                            conv3_b{};
    std::array<std::int32_t, kConv3OutC>                            conv3_mult{};
    std::array<std::int32_t, kConv3OutC>                            conv3_shift{};

    std::array<std::int8_t,  kNumClasses * kConv3OutC>              fc_w{};
    std::array<std::int32_t, kNumClasses>                           fc_b{};
    std::array<std::int32_t, kNumClasses>                           fc_mult{};
    std::array<std::int32_t, kNumClasses>                           fc_shift{};
};

struct WorkspaceINT8 {
    static constexpr std::size_t kBufASize = kConv1OutC * kInputLength;  // 4096 bytes
    static constexpr std::size_t kBufBSize = kConv1OutC * kPool1Len;     // 2048 bytes

    std::array<std::int8_t, kBufASize> buf_a{};
    std::array<std::int8_t, kBufBSize> buf_b{};
};

struct TraceINT8 {
    std::array<std::int8_t,  kPool1Size>     after_pool1{};
    std::array<std::int8_t,  kPool2Size>     after_pool2{};
    std::array<std::int8_t,  kConv3ReluSize> after_conv3_relu{};
    std::array<std::int8_t,  kGapSize>       after_gap{};
    std::array<std::int32_t, kNumClasses>    logits_q10{};
};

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
);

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
);

}  // namespace detail

bool load_weights_int8(const std::string& path, WeightsINT8& weights);

void quantize_input_fp32_to_int8(
    const float* input_fp32,
    std::int8_t* input_int8,
    std::size_t size,
    float input_scale
);

void forward_int8(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
);

void forward_int8_with_trace(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
);

void forward_int8_opt(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
);

void forward_int8_opt_with_trace(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
);

bool is_avx2_enabled();

void forward_int8_avx2(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    std::int32_t* logits_q10_out
);

void forward_int8_avx2_with_trace(
    const WeightsINT8& weights,
    WorkspaceINT8& ws,
    const std::int8_t* input_q,
    TraceINT8& trace
);

int argmax_i32(const std::int32_t* data, int size);

}  // namespace edgequant

#include "edgequant/model_fp32.hpp"

#include <algorithm>
#include <fstream>

namespace edgequant {

namespace {

bool read_exact(std::ifstream& ifs, float* dst, std::size_t count) {
    const std::streamsize bytes = static_cast<std::streamsize>(count * sizeof(float));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst), bytes));
}

// 1D 卷积 + 偏置 + ReLU 融合算子
// input:  [c_in, len], weight: [c_out, c_in, k], output: [c_out, len]
void conv1d_relu(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int c_in,
    int c_out,
    int len,
    int kernel_size,
    int padding
) {
    for (int oc = 0; oc < c_out; ++oc) {
        const float b = bias[oc];
        const float* w_oc = weight + static_cast<std::size_t>(oc) * c_in * kernel_size;
        float* out_oc = output + static_cast<std::size_t>(oc) * len;

        for (int t = 0; t < len; ++t) {
            float acc = b;
            for (int ic = 0; ic < c_in; ++ic) {
                const float* in_ic = input + static_cast<std::size_t>(ic) * len;
                const float* w_k = w_oc + static_cast<std::size_t>(ic) * kernel_size;
                for (int ki = 0; ki < kernel_size; ++ki) {
                    const int in_pos = t + ki - padding;
                    if (in_pos >= 0 && in_pos < len) {
                        acc += in_ic[in_pos] * w_k[ki];
                    }
                }
            }
            out_oc[t] = (acc > 0.0f) ? acc : 0.0f;
        }
    }
}

// MaxPool1d (kernel=2, stride=2)
void max_pool1d_2(const float* input, float* output, int channels, int in_len) {
    const int out_len = in_len / 2;
    for (int c = 0; c < channels; ++c) {
        const float* in_c = input + static_cast<std::size_t>(c) * in_len;
        float* out_c = output + static_cast<std::size_t>(c) * out_len;
        for (int t = 0; t < out_len; ++t) {
            out_c[t] = std::max(in_c[2 * t], in_c[2 * t + 1]);
        }
    }
}

// Global Average Pooling: [channels, len] -> [channels]
void global_avg_pool1d(const float* input, float* output, int channels, int len) {
    const float inv_len = 1.0f / static_cast<float>(len);
    for (int c = 0; c < channels; ++c) {
        const float* in_c = input + static_cast<std::size_t>(c) * len;
        float sum = 0.0f;
        for (int t = 0; t < len; ++t) {
            sum += in_c[t];
        }
        output[c] = sum * inv_len;
    }
}

// 全连接层: y = W * x + b
void linear(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_features,
    int out_features
) {
    for (int oc = 0; oc < out_features; ++oc) {
        const float* w_oc = weight + static_cast<std::size_t>(oc) * in_features;
        float acc = bias[oc];
        for (int ic = 0; ic < in_features; ++ic) {
            acc += input[ic] * w_oc[ic];
        }
        output[oc] = acc;
    }
}

}  // namespace

bool load_weights_fp32(const std::string& path, WeightsFP32& weights) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }

    const bool ok =
        read_exact(ifs, weights.conv1_w.data(), weights.conv1_w.size()) &&
        read_exact(ifs, weights.conv1_b.data(), weights.conv1_b.size()) &&
        read_exact(ifs, weights.conv2_w.data(), weights.conv2_w.size()) &&
        read_exact(ifs, weights.conv2_b.data(), weights.conv2_b.size()) &&
        read_exact(ifs, weights.conv3_w.data(), weights.conv3_w.size()) &&
        read_exact(ifs, weights.conv3_b.data(), weights.conv3_b.size()) &&
        read_exact(ifs, weights.fc_w.data(), weights.fc_w.size()) &&
        read_exact(ifs, weights.fc_b.data(), weights.fc_b.size());

    // 确认无多余字节残留
    return ok && (ifs.peek() == std::ifstream::traits_type::eof());
}

void forward_fp32(
    const WeightsFP32& weights,
    WorkspaceFP32& ws,
    const float* input,
    float* logits_out
) {
    // Stage 1: input(9x128) -> buf_a(32x128) -> buf_b(32x64)
    conv1d_relu(
        input, weights.conv1_w.data(), weights.conv1_b.data(), ws.buf_a.data(),
        kInputChannels, kConv1OutC, kInputLength, kConv1K, kConv1Pad
    );
    max_pool1d_2(ws.buf_a.data(), ws.buf_b.data(), kConv1OutC, kInputLength);

    // Stage 2: buf_b(32x64) -> buf_a(48x64) -> buf_b(48x32)
    conv1d_relu(
        ws.buf_b.data(), weights.conv2_w.data(), weights.conv2_b.data(), ws.buf_a.data(),
        kConv1OutC, kConv2OutC, kPool1Len, kConv2K, kConv2Pad
    );
    max_pool1d_2(ws.buf_a.data(), ws.buf_b.data(), kConv2OutC, kPool1Len);

    // Stage 3: buf_b(48x32) -> buf_a(64x32) -> buf_b(64)
    conv1d_relu(
        ws.buf_b.data(), weights.conv3_w.data(), weights.conv3_b.data(), ws.buf_a.data(),
        kConv2OutC, kConv3OutC, kPool2Len, kConv3K, kConv3Pad
    );
    global_avg_pool1d(ws.buf_a.data(), ws.buf_b.data(), kConv3OutC, kConv3Len);

    // Stage 4: buf_b(64) -> logits_out(6)
    linear(
        ws.buf_b.data(), weights.fc_w.data(), weights.fc_b.data(), logits_out,
        kConv3OutC, kNumClasses
    );
}

void forward_fp32_with_trace(
    const WeightsFP32& weights,
    WorkspaceFP32& ws,
    const float* input,
    TraceFP32& trace
) {
    conv1d_relu(
        input, weights.conv1_w.data(), weights.conv1_b.data(), ws.buf_a.data(),
        kInputChannels, kConv1OutC, kInputLength, kConv1K, kConv1Pad
    );
    max_pool1d_2(ws.buf_a.data(), ws.buf_b.data(), kConv1OutC, kInputLength);
    std::copy_n(ws.buf_b.data(), kPool1Size, trace.after_pool1.data());

    conv1d_relu(
        ws.buf_b.data(), weights.conv2_w.data(), weights.conv2_b.data(), ws.buf_a.data(),
        kConv1OutC, kConv2OutC, kPool1Len, kConv2K, kConv2Pad
    );
    max_pool1d_2(ws.buf_a.data(), ws.buf_b.data(), kConv2OutC, kPool1Len);
    std::copy_n(ws.buf_b.data(), kPool2Size, trace.after_pool2.data());

    conv1d_relu(
        ws.buf_b.data(), weights.conv3_w.data(), weights.conv3_b.data(), ws.buf_a.data(),
        kConv2OutC, kConv3OutC, kPool2Len, kConv3K, kConv3Pad
    );
    std::copy_n(ws.buf_a.data(), kConv3ReluSize, trace.after_conv3_relu.data());

    global_avg_pool1d(ws.buf_a.data(), ws.buf_b.data(), kConv3OutC, kConv3Len);
    std::copy_n(ws.buf_b.data(), kGapSize, trace.after_gap.data());

    linear(
        ws.buf_b.data(), weights.fc_w.data(), weights.fc_b.data(), trace.logits.data(),
        kConv3OutC, kNumClasses
    );
}

int argmax_fp32(const float* data, int size) {
    int best_idx = 0;
    float best_val = data[0];
    for (int i = 1; i < size; ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return best_idx;
}

}  // namespace edgequant

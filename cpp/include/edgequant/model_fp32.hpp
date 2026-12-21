#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace edgequant {

// 网络固定拓扑参数（与 PyTorch TinySensorCNN 严格一致）
constexpr int kInputChannels = 9;
constexpr int kInputLength   = 128;

constexpr int kConv1OutC = 32;
constexpr int kConv1K    = 5;
constexpr int kConv1Pad  = 2;
constexpr int kPool1Len  = kInputLength / 2;  // 64

constexpr int kConv2OutC = 48;
constexpr int kConv2K    = 5;
constexpr int kConv2Pad  = 2;
constexpr int kPool2Len  = kPool1Len / 2;     // 32

constexpr int kConv3OutC = 64;
constexpr int kConv3K    = 3;
constexpr int kConv3Pad  = 1;
constexpr int kConv3Len  = kPool2Len;         // 32

constexpr int kNumClasses = 6;

constexpr std::size_t kInputSize     = kInputChannels * kInputLength;  // 1152
constexpr std::size_t kPool1Size     = kConv1OutC * kPool1Len;         // 2048
constexpr std::size_t kPool2Size     = kConv2OutC * kPool2Len;         // 1536
constexpr std::size_t kConv3ReluSize = kConv3OutC * kConv3Len;         // 2048
constexpr std::size_t kGapSize       = kConv3OutC;                     // 64

struct WeightsFP32 {
    std::array<float, kConv1OutC * kInputChannels * kConv1K> conv1_w{};
    std::array<float, kConv1OutC>                            conv1_b{};

    std::array<float, kConv2OutC * kConv1OutC * kConv2K>     conv2_w{};
    std::array<float, kConv2OutC>                            conv2_b{};

    std::array<float, kConv3OutC * kConv2OutC * kConv3K>     conv3_w{};
    std::array<float, kConv3OutC>                            conv3_b{};

    std::array<float, kNumClasses * kConv3OutC>              fc_w{};
    std::array<float, kNumClasses>                           fc_b{};
};

// 静态乒乓激活缓存：总计 (4096 + 2048) * 4B = 24 KB，推理期间 0 次 malloc/new
struct WorkspaceFP32 {
    static constexpr std::size_t kBufASize = kConv1OutC * kInputLength;  // 4096 floats (16 KB)
    static constexpr std::size_t kBufBSize = kConv1OutC * kPool1Len;     // 2048 floats (8 KB)

    std::array<float, kBufASize> buf_a{};
    std::array<float, kBufBSize> buf_b{};
};

// 仅用于逐层单元测试的调试快照
struct TraceFP32 {
    std::array<float, kPool1Size>     after_pool1{};
    std::array<float, kPool2Size>     after_pool2{};
    std::array<float, kConv3ReluSize> after_conv3_relu{};
    std::array<float, kGapSize>       after_gap{};
    std::array<float, kNumClasses>    logits{};
};

bool load_weights_fp32(const std::string& path, WeightsFP32& weights);

void forward_fp32(
    const WeightsFP32& weights,
    WorkspaceFP32& ws,
    const float* input,
    float* logits_out
);

void forward_fp32_with_trace(
    const WeightsFP32& weights,
    WorkspaceFP32& ws,
    const float* input,
    TraceFP32& trace
);

int argmax_fp32(const float* data, int size);

}  // namespace edgequant

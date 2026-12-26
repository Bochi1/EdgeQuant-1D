#include "edgequant/model_fp32.hpp"

#include "edgequant/model_fp32.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

template <typename T>
bool read_pod(std::ifstream& ifs, T& val) {
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(&val), sizeof(T)));
}

bool read_floats(std::ifstream& ifs, std::vector<float>& dst) {
    const std::streamsize bytes = static_cast<std::streamsize>(dst.size() * sizeof(float));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst.data()), bytes));
}

float max_abs_diff(const float* a, const float* b, std::size_t n) {
    float max_err = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float err = std::fabs(a[i] - b[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string weights_path = (argc > 1) ? argv[1] : "artifacts/weights_fp32.bin";
    const std::string golden_path  = (argc > 2) ? argv[2] : "artifacts/golden_fp32.bin";

    edgequant::WeightsFP32 weights;
    if (!edgequant::load_weights_fp32(weights_path, weights)) {
        std::cerr << "[FAIL] 无法加载权重文件: " << weights_path << "\n";
        return 1;
    }

    std::ifstream ifs(golden_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[FAIL] 无法打开黄金参考文件: " << golden_path << "\n";
        return 1;
    }

    std::uint32_t num_samples = 0;
    if (!read_pod(ifs, num_samples) || num_samples == 0) {
        std::cerr << "[FAIL] 黄金参考文件头损坏\n";
        return 1;
    }

    edgequant::WorkspaceFP32 ws;
    edgequant::TraceFP32 trace;

    std::vector<float> input(edgequant::kInputSize);
    std::vector<float> ref_pool1(edgequant::kPool1Size);
    std::vector<float> ref_pool2(edgequant::kPool2Size);
    std::vector<float> ref_conv3(edgequant::kConv3ReluSize);
    std::vector<float> ref_gap(edgequant::kGapSize);
    std::vector<float> ref_logits(edgequant::kNumClasses);

    float err_pool1 = 0.0f;
    float err_pool2 = 0.0f;
    float err_conv3 = 0.0f;
    float err_gap = 0.0f;
    float err_logits = 0.0f;
    int pred_matches = 0;

    for (std::uint32_t i = 0; i < num_samples; ++i) {
        std::int32_t label = 0;
        const bool ok =
            read_pod(ifs, label) &&
            read_floats(ifs, input) &&
            read_floats(ifs, ref_pool1) &&
            read_floats(ifs, ref_pool2) &&
            read_floats(ifs, ref_conv3) &&
            read_floats(ifs, ref_gap) &&
            read_floats(ifs, ref_logits);
        if (!ok) {
            std::cerr << "[FAIL] 读取第 " << i << " 条黄金样本失败\n";
            return 1;
        }

        edgequant::forward_fp32_with_trace(weights, ws, input.data(), trace);

        err_pool1  = std::max(err_pool1,  max_abs_diff(trace.after_pool1.data(), ref_pool1.data(), ref_pool1.size()));
        err_pool2  = std::max(err_pool2,  max_abs_diff(trace.after_pool2.data(), ref_pool2.data(), ref_pool2.size()));
        err_conv3  = std::max(err_conv3,  max_abs_diff(trace.after_conv3_relu.data(), ref_conv3.data(), ref_conv3.size()));
        err_gap    = std::max(err_gap,    max_abs_diff(trace.after_gap.data(), ref_gap.data(), ref_gap.size()));
        err_logits = std::max(err_logits, max_abs_diff(trace.logits.data(), ref_logits.data(), ref_logits.size()));

        const int cpp_pred = edgequant::argmax_fp32(trace.logits.data(), edgequant::kNumClasses);
        const int py_pred  = edgequant::argmax_fp32(ref_logits.data(), edgequant::kNumClasses);
        if (cpp_pred == py_pred) {
            ++pred_matches;
        }
    }

    constexpr float kTol = 1e-5f;
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "=== Layer-wise Golden Verification (" << num_samples << " samples) ===\n";
    std::cout << "  after_pool1      max_abs_err = " << err_pool1  << "\n";
    std::cout << "  after_pool2      max_abs_err = " << err_pool2  << "\n";
    std::cout << "  after_conv3_relu max_abs_err = " << err_conv3  << "\n";
    std::cout << "  after_gap        max_abs_err = " << err_gap    << "\n";
    std::cout << "  logits           max_abs_err = " << err_logits << "\n";
    std::cout << "  Prediction match vs PyTorch  = " << pred_matches << "/" << num_samples << "\n";

    const bool passed =
        (err_pool1 < kTol) && (err_pool2 < kTol) && (err_conv3 < kTol) &&
        (err_gap < kTol) && (err_logits < kTol) && (pred_matches == static_cast<int>(num_samples));

    if (!passed) {
        std::cerr << "[FAIL] 误差超出阈值 (" << kTol << ")，请排查对应层实现！\n";
        return 1;
    }

    std::cout << "[PASS] C++17 FP32 内核逐层输出与 PyTorch 严格对齐！\n";
    return 0;
}

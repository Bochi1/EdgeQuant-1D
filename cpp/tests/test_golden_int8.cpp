#include "edgequant/model_int8.hpp"

#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

template <typename T>
bool read_pod(std::ifstream& ifs, T& val) {
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(&val), sizeof(T)));
}

template <typename T>
bool read_vec(std::ifstream& ifs, std::vector<T>& dst) {
    const std::streamsize bytes = static_cast<std::streamsize>(dst.size() * sizeof(T));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(dst.data()), bytes));
}

template <typename T>
std::int64_t max_abs_diff_int(const T* a, const T* b, std::size_t n) {
    std::int64_t max_err = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::int64_t diff = std::llabs(static_cast<std::int64_t>(a[i]) - static_cast<std::int64_t>(b[i]));
        if (diff > max_err) {
            max_err = diff;
        }
    }
    return max_err;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string weights_path = (argc > 1) ? argv[1] : "artifacts/weights_int8.bin";
    const std::string golden_path  = (argc > 2) ? argv[2] : "artifacts/golden_int8.bin";

    edgequant::WeightsINT8 weights;
    if (!edgequant::load_weights_int8(weights_path, weights)) {
        std::cerr << "[FAIL] 无法加载 INT8 权重文件: " << weights_path << "\n";
        return 1;
    }

    std::ifstream ifs(golden_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[FAIL] 无法打开 INT8 黄金参考文件: " << golden_path << "\n";
        return 1;
    }

    std::uint32_t num_samples = 0;
    if (!read_pod(ifs, num_samples) || num_samples == 0) {
        std::cerr << "[FAIL] 黄金参考文件头损坏\n";
        return 1;
    }

    edgequant::WorkspaceINT8 ws;
    edgequant::TraceINT8 trace;

    std::vector<std::int8_t>  q_input(edgequant::kInputSize);
    std::vector<std::int8_t>  ref_pool1(edgequant::kPool1Size);
    std::vector<std::int8_t>  ref_pool2(edgequant::kPool2Size);
    std::vector<std::int8_t>  ref_conv3(edgequant::kConv3ReluSize);
    std::vector<std::int8_t>  ref_gap(edgequant::kGapSize);
    std::vector<std::int32_t> ref_logits(edgequant::kNumClasses);

    std::int64_t err_pool1 = 0;
    std::int64_t err_pool2 = 0;
    std::int64_t err_conv3 = 0;
    std::int64_t err_gap = 0;
    std::int64_t err_logits = 0;
    int pred_matches = 0;

    for (std::uint32_t i = 0; i < num_samples; ++i) {
        std::int32_t label = 0;
        const bool ok =
            read_pod(ifs, label) &&
            read_vec(ifs, q_input) &&
            read_vec(ifs, ref_pool1) &&
            read_vec(ifs, ref_pool2) &&
            read_vec(ifs, ref_conv3) &&
            read_vec(ifs, ref_gap) &&
            read_vec(ifs, ref_logits);
        if (!ok) {
            std::cerr << "[FAIL] 读取第 " << i << " 条 INT8 黄金样本失败\n";
            return 1;
        }
        (void)label;

        edgequant::forward_int8_with_trace(weights, ws, q_input.data(), trace);

        err_pool1  = std::max(err_pool1,  max_abs_diff_int(trace.after_pool1.data(), ref_pool1.data(), ref_pool1.size()));
        err_pool2  = std::max(err_pool2,  max_abs_diff_int(trace.after_pool2.data(), ref_pool2.data(), ref_pool2.size()));
        err_conv3  = std::max(err_conv3,  max_abs_diff_int(trace.after_conv3_relu.data(), ref_conv3.data(), ref_conv3.size()));
        err_gap    = std::max(err_gap,    max_abs_diff_int(trace.after_gap.data(), ref_gap.data(), ref_gap.size()));
        err_logits = std::max(err_logits, max_abs_diff_int(trace.logits_q10.data(), ref_logits.data(), ref_logits.size()));

        const int cpp_pred = edgequant::argmax_i32(trace.logits_q10.data(), edgequant::kNumClasses);
        const int py_pred  = edgequant::argmax_i32(ref_logits.data(), edgequant::kNumClasses);
        if (cpp_pred == py_pred) {
            ++pred_matches;
        }
    }

    std::cout << "=== Layer-wise Bit-Exact INT8 Verification (" << num_samples << " samples) ===\n";
    std::cout << "  after_pool1      max_abs_err = " << err_pool1  << "\n";
    std::cout << "  after_pool2      max_abs_err = " << err_pool2  << "\n";
    std::cout << "  after_conv3_relu max_abs_err = " << err_conv3  << "\n";
    std::cout << "  after_gap        max_abs_err = " << err_gap    << "\n";
    std::cout << "  logits_q10       max_abs_err = " << err_logits << "\n";
    std::cout << "  Prediction match vs Python   = " << pred_matches << "/" << num_samples << "\n";

    const bool passed =
        (err_pool1 == 0) && (err_pool2 == 0) && (err_conv3 == 0) &&
        (err_gap == 0) && (err_logits == 0) && (pred_matches == static_cast<int>(num_samples));

    if (!passed) {
        std::cerr << "[FAIL] INT8 内核未实现比特级对齐（存在非零误差）！\n";
        return 1;
    }

    std::cout << "[PASS] C++17 纯整数 INT8 内核逐层输出与 Python 仿真完全一致 (Bit-Exact, max_err = 0)！\n";
    return 0;
}

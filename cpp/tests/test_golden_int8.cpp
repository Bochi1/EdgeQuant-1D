#include "edgequant/model_int8.hpp"

#include <algorithm>
#include <array>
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

template <typename T, std::size_t N>
bool read_arr(std::ifstream& ifs, std::array<T, N>& dst) {
    const std::streamsize bytes = static_cast<std::streamsize>(N * sizeof(T));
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

struct GoldenSample {
    std::int32_t label = 0;
    std::array<std::int8_t,  edgequant::kInputSize>     q_input{};
    std::array<std::int8_t,  edgequant::kPool1Size>     ref_pool1{};
    std::array<std::int8_t,  edgequant::kPool2Size>     ref_pool2{};
    std::array<std::int8_t,  edgequant::kConv3ReluSize> ref_conv3{};
    std::array<std::int8_t,  edgequant::kGapSize>       ref_gap{};
    std::array<std::int32_t, edgequant::kNumClasses>    ref_logits{};
};

template <typename TraceFn>
bool verify_backend(
    const std::string& name,
    const edgequant::WeightsINT8& weights,
    const std::vector<GoldenSample>& samples,
    TraceFn fn
) {
    edgequant::WorkspaceINT8 ws;
    edgequant::TraceINT8 trace;

    std::int64_t err_pool1 = 0;
    std::int64_t err_pool2 = 0;
    std::int64_t err_conv3 = 0;
    std::int64_t err_gap = 0;
    std::int64_t err_logits = 0;
    int pred_matches = 0;

    for (const auto& s : samples) {
        fn(weights, ws, s.q_input.data(), trace);

        err_pool1  = std::max(err_pool1,  max_abs_diff_int(trace.after_pool1.data(), s.ref_pool1.data(), s.ref_pool1.size()));
        err_pool2  = std::max(err_pool2,  max_abs_diff_int(trace.after_pool2.data(), s.ref_pool2.data(), s.ref_pool2.size()));
        err_conv3  = std::max(err_conv3,  max_abs_diff_int(trace.after_conv3_relu.data(), s.ref_conv3.data(), s.ref_conv3.size()));
        err_gap    = std::max(err_gap,    max_abs_diff_int(trace.after_gap.data(), s.ref_gap.data(), s.ref_gap.size()));
        err_logits = std::max(err_logits, max_abs_diff_int(trace.logits_q10.data(), s.ref_logits.data(), s.ref_logits.size()));

        const int cpp_pred = edgequant::argmax_i32(trace.logits_q10.data(), edgequant::kNumClasses);
        const int py_pred  = edgequant::argmax_i32(s.ref_logits.data(), edgequant::kNumClasses);
        if (cpp_pred == py_pred) {
            ++pred_matches;
        }
    }

    const bool ok =
        (err_pool1 == 0) && (err_pool2 == 0) && (err_conv3 == 0) &&
        (err_gap == 0) && (err_logits == 0) && (pred_matches == static_cast<int>(samples.size()));

    std::cout << "[" << (ok ? "PASS" : "FAIL") << "] " << name
              << " | max_err(p1/p2/c3/gap/logits) = "
              << err_pool1 << "/" << err_pool2 << "/" << err_conv3 << "/"
              << err_gap << "/" << err_logits
              << " | match = " << pred_matches << "/" << samples.size() << "\n";
    return ok;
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

    std::vector<GoldenSample> samples(num_samples);
    for (std::uint32_t i = 0; i < num_samples; ++i) {
        auto& s = samples[i];
        const bool ok =
            read_pod(ifs, s.label) &&
            read_arr(ifs, s.q_input) &&
            read_arr(ifs, s.ref_pool1) &&
            read_arr(ifs, s.ref_pool2) &&
            read_arr(ifs, s.ref_conv3) &&
            read_arr(ifs, s.ref_gap) &&
            read_arr(ifs, s.ref_logits);
        if (!ok) {
            std::cerr << "[FAIL] 读取第 " << i << " 条 INT8 黄金样本失败\n";
            return 1;
        }
    }

    std::cout << "=== Multi-Backend Bit-Exact INT8 Verification (" << num_samples
              << " samples, AVX2=" << (edgequant::is_avx2_enabled() ? "ON" : "OFF") << ") ===\n";

    const bool ok_scalar = verify_backend("INT8 Scalar     ", weights, samples, edgequant::forward_int8_with_trace);
    const bool ok_opt    = verify_backend("INT8 Opt (C++17)", weights, samples, edgequant::forward_int8_opt_with_trace);
    const bool ok_avx2   = verify_backend("INT8 AVX2 SIMD  ", weights, samples, edgequant::forward_int8_avx2_with_trace);

    if (!ok_scalar || !ok_opt || !ok_avx2) {
        std::cerr << "[FAIL] 存在未通过比特级对齐检查的 INT8 后端！\n";
        return 1;
    }

    std::cout << "[PASS] 全部 3 个 INT8 推理后端均实现 0 误差比特级对齐 (Bit-Exact)！\n";
    return 0;
}

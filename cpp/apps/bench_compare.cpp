#include "edgequant/model_fp32.hpp"
#include "edgequant/model_int8.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct BenchResult {
    std::string name;
    double acc_pct = 0.0;
    double avg_us = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double throughput = 0.0;
    double weights_kb = 0.0;
    double arena_kb = 0.0;
};

template <typename InferFn>
BenchResult run_benchmark(
    const std::string& name,
    std::uint32_t n,
    const std::vector<std::int32_t>& y,
    double weights_kb,
    double arena_kb,
    InferFn infer_pred_fn
) {
    for (int i = 0; i < 300; ++i) {
        volatile int sink = infer_pred_fn(static_cast<std::uint32_t>(i % n));
        (void)sink;
    }

    std::vector<double> lats(n);
    int correct = 0;
    const auto t_start = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int pred = infer_pred_fn(i);
        const auto t1 = std::chrono::steady_clock::now();
        lats[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (pred == y[i]) {
            ++correct;
        }
    }
    const auto t_end = std::chrono::steady_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::sort(lats.begin(), lats.end());

    BenchResult r;
    r.name = name;
    r.acc_pct = 100.0 * static_cast<double>(correct) / static_cast<double>(n);
    r.avg_us = (total_ms * 1000.0) / static_cast<double>(n);
    r.p50_us = lats[n / 2];
    r.p99_us = lats[static_cast<std::size_t>(n * 0.99)];
    r.throughput = static_cast<double>(n) / (total_ms / 1000.0);
    r.weights_kb = weights_kb;
    r.arena_kb = arena_kb;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string fp32_path = (argc > 1) ? argv[1] : "artifacts/weights_fp32.bin";
    const std::string int8_path = (argc > 2) ? argv[2] : "artifacts/weights_int8.bin";
    const std::string test_path = (argc > 3) ? argv[3] : "data/test_set_fp32.bin";

    edgequant::WeightsFP32 w_fp32;
    edgequant::WeightsINT8 w_int8;
    if (!edgequant::load_weights_fp32(fp32_path, w_fp32) ||
        !edgequant::load_weights_int8(int8_path, w_int8)) {
        std::cerr << "[ERROR] 权重文件加载失败\n";
        return 1;
    }

    std::ifstream ifs(test_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[ERROR] 无法打开测试集: " << test_path << "\n";
        return 1;
    }

    std::uint32_t n = 0, c = 0, l = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    ifs.read(reinterpret_cast<char*>(&c), sizeof(c));
    ifs.read(reinterpret_cast<char*>(&l), sizeof(l));
    if (!ifs || c != edgequant::kInputChannels || l != edgequant::kInputLength) {
        std::cerr << "[ERROR] 测试集维度不匹配\n";
        return 1;
    }

    std::vector<float> X_fp32(static_cast<std::size_t>(n) * c * l);
    std::vector<std::int32_t> y(n);
    ifs.read(reinterpret_cast<char*>(X_fp32.data()), static_cast<std::streamsize>(X_fp32.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(std::int32_t)));
    if (!ifs) {
        std::cerr << "[ERROR] 读取测试集失败\n";
        return 1;
    }

    std::vector<std::int8_t> X_int8(X_fp32.size());
    edgequant::quantize_input_fp32_to_int8(X_fp32.data(), X_int8.data(), X_fp32.size(), w_int8.input_scale);

    edgequant::WorkspaceFP32 ws_fp32;
    edgequant::WorkspaceINT8 ws_int8;
    float logits_f32[edgequant::kNumClasses]{};
    std::int32_t logits_i32[edgequant::kNumClasses]{};

    std::vector<BenchResult> results;
    results.push_back(run_benchmark(
        "FP32 (Baseline)", n, y, sizeof(w_fp32) / 1024.0, sizeof(ws_fp32) / 1024.0,
        [&](std::uint32_t idx) {
            edgequant::forward_fp32(w_fp32, ws_fp32, X_fp32.data() + static_cast<std::size_t>(idx) * edgequant::kInputSize, logits_f32);
            return edgequant::argmax_fp32(logits_f32, edgequant::kNumClasses);
        }
    ));
    results.push_back(run_benchmark(
        "INT8 (Scalar)", n, y, sizeof(w_int8) / 1024.0, sizeof(ws_int8) / 1024.0,
        [&](std::uint32_t idx) {
            edgequant::forward_int8(w_int8, ws_int8, X_int8.data() + static_cast<std::size_t>(idx) * edgequant::kInputSize, logits_i32);
            return edgequant::argmax_i32(logits_i32, edgequant::kNumClasses);
        }
    ));
    results.push_back(run_benchmark(
        "INT8 (Opt C++17)", n, y, sizeof(w_int8) / 1024.0, sizeof(ws_int8) / 1024.0,
        [&](std::uint32_t idx) {
            edgequant::forward_int8_opt(w_int8, ws_int8, X_int8.data() + static_cast<std::size_t>(idx) * edgequant::kInputSize, logits_i32);
            return edgequant::argmax_i32(logits_i32, edgequant::kNumClasses);
        }
    ));
    results.push_back(run_benchmark(
        edgequant::is_avx2_enabled() ? "INT8 (AVX2 SIMD)" : "INT8 (Fallback)",
        n, y, sizeof(w_int8) / 1024.0, sizeof(ws_int8) / 1024.0,
        [&](std::uint32_t idx) {
            edgequant::forward_int8_avx2(w_int8, ws_int8, X_int8.data() + static_cast<std::size_t>(idx) * edgequant::kInputSize, logits_i32);
            return edgequant::argmax_i32(logits_i32, edgequant::kNumClasses);
        }
    ));

    const double base_avg = results[0].avg_us;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n================ EdgeQuant-1D Ablation Benchmark (" << n << " samples) ================\n";
    std::cout << std::left  << std::setw(18) << "Backend"
              << std::right << std::setw(7)  << "Acc%"
              << std::setw(9)  << "Avg(us)"
              << std::setw(9)  << "P50(us)"
              << std::setw(9)  << "P99(us)"
              << std::setw(8)  << "Speedup"
              << std::setw(11) << "Samp/s"
              << std::setw(8)  << "W(KB)"
              << std::setw(8)  << "RAM(KB)" << "\n";
    std::cout << "---------------------------------------------------------------------------------------\n";
    for (const auto& r : results) {
        std::cout << std::left  << std::setw(18) << r.name
                  << std::right << std::setw(7)  << r.acc_pct
                  << std::setw(9)  << r.avg_us
                  << std::setw(9)  << r.p50_us
                  << std::setw(9)  << r.p99_us
                  << std::setw(7)  << (base_avg / r.avg_us) << "x"
                  << std::setw(11) << r.throughput
                  << std::setw(8)  << r.weights_kb
                  << std::setw(8)  << r.arena_kb << "\n";
    }
    std::cout << "=======================================================================================\n";
    return 0;
}

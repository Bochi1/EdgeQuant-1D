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
    double acc_pct = 0.0;
    int correct = 0;
    double avg_us = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double throughput = 0.0;
    double weights_kb = 0.0;
    double arena_kb = 0.0;
};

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

    // 预先把测试集量化为 int8（模拟 MCU 传感器端定点输入）
    std::vector<std::int8_t> X_int8(X_fp32.size());
    edgequant::quantize_input_fp32_to_int8(X_fp32.data(), X_int8.data(), X_fp32.size(), w_int8.input_scale);

    // 1. Benchmark FP32
    BenchResult res_fp32;
    {
        edgequant::WorkspaceFP32 ws;
        float logits[edgequant::kNumClasses]{};
        for (int i = 0; i < 200; ++i) {
            edgequant::forward_fp32(w_fp32, ws, X_fp32.data() + static_cast<std::size_t>(i % n) * edgequant::kInputSize, logits);
        }

        std::vector<double> lats(n);
        int correct = 0;
        const auto t_start = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < n; ++i) {
            const float* sample = X_fp32.data() + static_cast<std::size_t>(i) * edgequant::kInputSize;
            const auto t0 = std::chrono::steady_clock::now();
            edgequant::forward_fp32(w_fp32, ws, sample, logits);
            const auto t1 = std::chrono::steady_clock::now();
            lats[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (edgequant::argmax_fp32(logits, edgequant::kNumClasses) == y[i]) {
                ++correct;
            }
        }
        const auto t_end = std::chrono::steady_clock::now();

        const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::sort(lats.begin(), lats.end());
        res_fp32.correct = correct;
        res_fp32.acc_pct = 100.0 * correct / n;
        res_fp32.avg_us = (total_ms * 1000.0) / n;
        res_fp32.p50_us = lats[n / 2];
        res_fp32.p99_us = lats[static_cast<std::size_t>(n * 0.99)];
        res_fp32.throughput = n / (total_ms / 1000.0);
        res_fp32.weights_kb = sizeof(w_fp32) / 1024.0;
        res_fp32.arena_kb = sizeof(ws) / 1024.0;
    }

    // 2. Benchmark INT8（纯整数核心）
    BenchResult res_int8;
    {
        edgequant::WorkspaceINT8 ws;
        std::int32_t logits[edgequant::kNumClasses]{};
        for (int i = 0; i < 200; ++i) {
            edgequant::forward_int8(w_int8, ws, X_int8.data() + static_cast<std::size_t>(i % n) * edgequant::kInputSize, logits);
        }

        std::vector<double> lats(n);
        int correct = 0;
        const auto t_start = std::chrono::steady_clock::now();
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::int8_t* sample = X_int8.data() + static_cast<std::size_t>(i) * edgequant::kInputSize;
            const auto t0 = std::chrono::steady_clock::now();
            edgequant::forward_int8(w_int8, ws, sample, logits);
            const auto t1 = std::chrono::steady_clock::now();
            lats[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (edgequant::argmax_i32(logits, edgequant::kNumClasses) == y[i]) {
                ++correct;
            }
        }
        const auto t_end = std::chrono::steady_clock::now();

        const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::sort(lats.begin(), lats.end());
        res_int8.correct = correct;
        res_int8.acc_pct = 100.0 * correct / n;
        res_int8.avg_us = (total_ms * 1000.0) / n;
        res_int8.p50_us = lats[n / 2];
        res_int8.p99_us = lats[static_cast<std::size_t>(n * 0.99)];
        res_int8.throughput = n / (total_ms / 1000.0);
        res_int8.weights_kb = sizeof(w_int8) / 1024.0;
        res_int8.arena_kb = sizeof(ws) / 1024.0;
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "================ EdgeQuant-1D: FP32 vs INT8 (" << n << " samples) ================\n";
    std::cout << std::left << std::setw(22) << "Metric"
              << std::right << std::setw(16) << "FP32"
              << std::setw(16) << "INT8 (Scalar)"
              << std::setw(18) << "Delta / Ratio" << "\n";
    std::cout << "------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(22) << "Test Accuracy (%)"
              << std::right << std::setw(16) << res_fp32.acc_pct
              << std::setw(16) << res_int8.acc_pct
              << std::setw(17) << (res_int8.acc_pct - res_fp32.acc_pct) << "%\n";
    std::cout << std::left << std::setw(22) << "Avg Latency (us)"
              << std::right << std::setw(16) << res_fp32.avg_us
              << std::setw(16) << res_int8.avg_us
              << std::setw(17) << (res_fp32.avg_us / res_int8.avg_us) << "x\n";
    std::cout << std::left << std::setw(22) << "P50 Latency (us)"
              << std::right << std::setw(16) << res_fp32.p50_us
              << std::setw(16) << res_int8.p50_us
              << std::setw(17) << (res_fp32.p50_us / res_int8.p50_us) << "x\n";
    std::cout << std::left << std::setw(22) << "P99 Latency (us)"
              << std::right << std::setw(16) << res_fp32.p99_us
              << std::setw(16) << res_int8.p99_us
              << std::setw(17) << (res_fp32.p99_us / res_int8.p99_us) << "x\n";
    std::cout << std::left << std::setw(22) << "Throughput (samp/s)"
              << std::right << std::setw(16) << res_fp32.throughput
              << std::setw(16) << res_int8.throughput
              << std::setw(17) << (res_int8.throughput / res_fp32.throughput) << "x\n";
    std::cout << std::left << std::setw(22) << "Weights (KB)"
              << std::right << std::setw(16) << res_fp32.weights_kb
              << std::setw(16) << res_int8.weights_kb
              << std::setw(17) << (res_fp32.weights_kb / res_int8.weights_kb) << "x\n";
    std::cout << std::left << std::setw(22) << "Activation Arena (KB)"
              << std::right << std::setw(16) << res_fp32.arena_kb
              << std::setw(16) << res_int8.arena_kb
              << std::setw(17) << (res_fp32.arena_kb / res_int8.arena_kb) << "x\n";
    std::cout << "========================================================================\n";
    return 0;
}

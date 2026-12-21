#include "edgequant/model_fp32.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string weights_path = (argc > 1) ? argv[1] : "artifacts/weights_fp32.bin";
    const std::string test_path    = (argc > 2) ? argv[2] : "data/test_set_fp32.bin";

    edgequant::WeightsFP32 weights;
    if (!edgequant::load_weights_fp32(weights_path, weights)) {
        std::cerr << "[ERROR] 无法加载权重: " << weights_path << "\n";
        return 1;
    }

    std::ifstream ifs(test_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[ERROR] 无法打开全量测试集: " << test_path << "\n";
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

    std::vector<float> X(static_cast<std::size_t>(n) * c * l);
    std::vector<std::int32_t> y(n);
    ifs.read(reinterpret_cast<char*>(X.data()), static_cast<std::streamsize>(X.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(y.size() * sizeof(std::int32_t)));
    if (!ifs) {
        std::cerr << "[ERROR] 读取测试集数据不完整\n";
        return 1;
    }

    edgequant::WorkspaceFP32 ws;
    float logits[edgequant::kNumClasses]{};

    // 预热 CPU 缓存与睿频
    for (int i = 0; i < 200; ++i) {
        const float* sample = X.data() + static_cast<std::size_t>(i % n) * edgequant::kInputSize;
        edgequant::forward_fp32(weights, ws, sample, logits);
    }

    // 正式评测：全量准确率 + 逐样本延迟统计
    std::vector<double> latencies_us(n);
    int correct = 0;

    const auto t_total_start = std::chrono::steady_clock::now();
    for (std::uint32_t i = 0; i < n; ++i) {
        const float* sample = X.data() + static_cast<std::size_t>(i) * edgequant::kInputSize;

        const auto t0 = std::chrono::steady_clock::now();
        edgequant::forward_fp32(weights, ws, sample, logits);
        const auto t1 = std::chrono::steady_clock::now();

        latencies_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (edgequant::argmax_fp32(logits, edgequant::kNumClasses) == y[i]) {
            ++correct;
        }
    }
    const auto t_total_end = std::chrono::steady_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    const double avg_us = (total_ms * 1000.0) / static_cast<double>(n);
    const double throughput = static_cast<double>(n) / (total_ms / 1000.0);
    const double acc = 100.0 * static_cast<double>(correct) / static_cast<double>(n);

    std::sort(latencies_us.begin(), latencies_us.end());
    const double p50_us = latencies_us[n / 2];
    const double p99_us = latencies_us[static_cast<std::size_t>(n * 0.99)];

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== EdgeQuant-1D C++17 FP32 Benchmark ===\n";
    std::cout << "  Test Samples      : " << n << "\n";
    std::cout << "  Test Accuracy     : " << acc << "% (" << correct << "/" << n << ")\n";
    std::cout << "  Avg Latency       : " << avg_us << " us / sample\n";
    std::cout << "  P50 / P99 Latency : " << p50_us << " us / " << p99_us << " us\n";
    std::cout << "  Throughput        : " << throughput << " samples / sec\n";
    std::cout << "  Weights Footprint : " << (sizeof(weights) / 1024.0) << " KB\n";
    std::cout << "  Activation Arena  : " << (sizeof(ws) / 1024.0) << " KB (Ping-Pong, 0 heap allocs)\n";
    return 0;
}

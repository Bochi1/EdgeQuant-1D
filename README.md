# EdgeQuant-1D

[![C++17 CI](https://github.com/Bochi1/EdgeQuant-1D/actions/workflows/ci.yml/badge.svg)](https://github.com/Bochi1/EdgeQuant-1D/actions/workflows/ci.yml)
![Standard](https://img.shields.io/badge/C%2B%2B-17-blue.svg)
![Dependencies](https://img.shields.io/badge/Runtime%20Dependencies-Zero-brightgreen.svg)

A zero-dependency, embedded-oriented **C++17 1D-CNN inference engine** with **static Per-Channel INT8 post-training quantization (PTQ)**, fixed-point integer-only arithmetic, and deterministic static memory planning for real-time IMU human activity recognition (UCI HAR).

---

## Key Highlights

- **Zero Runtime Dependencies**: Pure C++17 standard library implementation — no PyTorch/LibTorch, ONNX Runtime, or Eigen required at inference time.
- **Zero Heap Allocation on Hot Path**: All intermediate activations reuse a statically allocated **Ping-Pong Scratchpad Arena** (**24 KB** in FP32, compressed **4.00×** to **6 KB** in INT8).
- **Integer-Only Inference Kernel**: Full `int8 × int8 → int32` multiply-accumulate with offline-folded `int32` biases, fused `Conv1D + ReLU + Fixed-Point Requantization`, and division-free bit-shift Global Average Pooling (`(sum + 16) >> 5`).
- **Bit-Exact Verification**: Automated CTest suite validates every intermediate tensor against Python golden references — achieving `< 3e-6` max error in FP32 and **strict `0` error (Bit-Exact)** across all three INT8 backends (Scalar, Loop-Reordered C++17, and AVX2 SIMD).
- **Near-Lossless Compression & Speedup**: Achieves **91.04%** test accuracy (**-0.07%** vs. FP32 baseline) across all 2,947 UCI HAR test samples, while delivering **3.68×** weight compression (**73.71 KB → 20.04 KB**), **4.00×** SRAM reduction (**24 KB → 6 KB**), and **2.88×** speedup (**96.94 µs/sample**, **>10,300 samples/s**).

---

## Architecture & Static Memory Plan

The model processes 9-channel 50 Hz IMU windows `(9 × 128)` into 6 activity classes using **18,870 parameters**. Replacing `Flatten` with Global Average Pooling keeps the classifier compact and hardware-friendly, while two statically allocated buffers (`buf_a`, `buf_b`) alternate roles across layers to bound peak RAM:

```text
Input (9 × 128)
   │
   ▼  Conv1D (9→32, k=5, pad=2) + ReLU [+ Requant]  ──► buf_a: 32×128 (4 KB INT8 / 16 KB FP32)
   ▼  MaxPool1D (k=2, s=2)                          ──► buf_b: 32×64  (2 KB INT8 /  8 KB FP32)
   │
   ▼  Conv1D (32→48, k=5, pad=2) + ReLU [+ Requant] ──► buf_a: 48×64  (3 KB INT8 / 12 KB FP32)
   ▼  MaxPool1D (k=2, s=2)                          ──► buf_b: 48×32  (1.5 KB INT8 / 6 KB FP32)
   │
   ▼  Conv1D (48→64, k=3, pad=1) + ReLU [+ Requant] ──► buf_a: 64×32  (2 KB INT8 /  8 KB FP32)
   ▼  GlobalAvgPool1D (L=32 → >> 5 in INT8)         ──► buf_b: 64     (64 B INT8 / 256 B FP32)
   │
   ▼  Linear (64→6)                                 ──► Logits (6) [Q10 int32 / float32]

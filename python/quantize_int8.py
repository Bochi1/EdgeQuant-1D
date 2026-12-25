import math
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as F

from train import CLASS_NAMES, Config, TinySensorCNN, load_split

LOGITS_SCALE = 1.0 / 1024.0  # FC 输出统一重缩放到 Q10 定点 int32


def float_to_fixed_multiplier(real_mult: float) -> tuple[int, int]:
    """
    将正实数 M 拆解为 M ≈ mult * 2^(-shift)，其中 mult ∈ [2^30, 2^31 - 1]。
    推理时用 (int64(acc) * mult + (1 << (shift - 1))) >> shift 替代浮点乘法。
    """
    if real_mult <= 0.0:
        return 0, 0
    m_frac, exp = math.frexp(real_mult)  # real_mult = m_frac * 2^exp, m_frac ∈ [0.5, 1.0)
    mult = int(round(m_frac * (1 << 31)))
    if mult == (1 << 31):
        mult >>= 1
        exp += 1
    shift = 31 - exp
    assert shift >= 0, f"Multiplier {real_mult} too large for positive shift"
    return mult, shift


def quantize_per_channel(
    weight: np.ndarray,
    bias: np.ndarray,
    s_in: float,
    s_out: float,
) -> dict[str, np.ndarray]:
    """对单层权重做对称 Per-Channel INT8 量化，并预计算 int32 bias 与定点 (mult, shift)。"""
    c_out = weight.shape[0]
    w_flat = weight.reshape(c_out, -1)
    max_abs = np.max(np.abs(w_flat), axis=1)
    s_w = np.maximum(max_abs / 127.0, 1e-8).astype(np.float64)

    # 权重 -> int8 [-127, 127]
    q_w = np.clip(np.round(w_flat / s_w[:, None]), -127, 127).astype(np.int8).reshape(weight.shape)

    # 偏置 -> int32: b / (s_in * s_w[oc])
    eff_scales = float(s_in) * s_w
    q_b = np.round(bias.astype(np.float64) / eff_scales).astype(np.int32)

    # 定点重缩放参数: M[oc] = (s_in * s_w[oc]) / s_out
    mult = np.zeros(c_out, dtype=np.int32)
    shift = np.zeros(c_out, dtype=np.int32)
    for oc in range(c_out):
        mult[oc], shift[oc] = float_to_fixed_multiplier(eff_scales[oc] / float(s_out))

    return {"q_w": q_w, "q_b": q_b, "mult": mult, "shift": shift}


@torch.no_grad()
def calibrate_activation_scales(
    model: TinySensorCNN,
    X_train: np.ndarray,
    num_calib: int = 512,
    percentile: float = 99.99,
) -> dict[str, float]:
    """仅在训练集随机子集上校准各层激活缩放因子（严格避免测试集泄露）。"""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_train), size=min(num_calib, len(X_train)), replace=False)
    x = torch.from_numpy(X_train[idx])

    model.eval()
    h1_conv = F.relu(model.conv1(x))
    h1 = F.max_pool1d(h1_conv, kernel_size=2)
    h2_conv = F.relu(model.conv2(h1))
    h2 = F.max_pool1d(h2_conv, kernel_size=2)
    h3 = F.relu(model.conv3(h2))

    def get_scale(t: torch.Tensor) -> float:
        val = float(np.percentile(np.abs(t.numpy()), percentile))
        return max(val / 127.0, 1e-8)

    return {
        "input": get_scale(x),
        "conv1": get_scale(h1_conv),
        "conv2": get_scale(h2_conv),
        "conv3": get_scale(h3),
    }


# ==========================================
# 与 C++17 逐比特一致（Bit-Exact）的纯整数算子仿真
# ==========================================
def conv1d_relu_int8(
    x: np.ndarray,
    layer: dict[str, np.ndarray],
    padding: int,
) -> np.ndarray:
    """输入/输出: int8 (N, C, L)，累加: int32，重缩放: int64 乘加移位。"""
    q_w, q_b, mult, shift = layer["q_w"], layer["q_b"], layer["mult"], layer["shift"]
    n, c_in, length = x.shape
    c_out, _, k = q_w.shape

    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding)), mode="constant", constant_values=0)
    win = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=k, axis=2)  # (N, C_in, L, K)
    win_2d = np.transpose(win, (0, 2, 1, 3)).reshape(n * length, c_in * k).astype(np.int32)
    w_2d = q_w.reshape(c_out, c_in * k).astype(np.int32)

    acc = (win_2d @ w_2d.T).reshape(n, length, c_out).transpose(0, 2, 1) + q_b[None, :, None]
    acc = np.maximum(acc, 0)  # 融合 ReLU：负值直接清零

    prod = acc.astype(np.int64) * mult[None, :, None].astype(np.int64)
    shift_arr = shift[None, :, None].astype(np.int64)
    safe_shift = np.maximum(shift_arr - 1, 0)
    offset = np.where(shift_arr > 0, np.int64(1) << safe_shift, np.int64(0))
    q = (prod + offset) >> shift_arr
    return np.clip(q, 0, 127).astype(np.int8)


def max_pool1d_2_int8(x: np.ndarray) -> np.ndarray:
    n, c, length = x.shape
    return x.reshape(n, c, length // 2, 2).max(axis=-1)


def global_avg_pool1d_32_int8(x: np.ndarray) -> np.ndarray:
    """长度固定为 32：求和非负 int8 后加 16 右移 5 位（等价四舍五入除以 32）。"""
    assert x.shape[-1] == 32
    s = x.astype(np.int32).sum(axis=-1)
    return np.clip((s + 16) >> 5, 0, 127).astype(np.int8)


def linear_int8_to_q10(x: np.ndarray, layer: dict[str, np.ndarray]) -> np.ndarray:
    """全连接层：输出 Q10 定点 int32 Logits（支持正负对称四舍五入）。"""
    q_w, q_b, mult, shift = layer["q_w"], layer["q_b"], layer["mult"], layer["shift"]
    acc = x.astype(np.int32) @ q_w.astype(np.int32).T + q_b[None, :]

    prod = acc.astype(np.int64) * mult[None, :].astype(np.int64)
    shift_arr = shift[None, :].astype(np.int64)
    safe_shift = np.maximum(shift_arr - 1, 0)
    offset = np.where(shift_arr > 0, np.int64(1) << safe_shift, np.int64(0))

    pos = (prod + offset) >> shift_arr
    neg = -((-prod + offset) >> shift_arr)
    return np.where(prod >= 0, pos, neg).astype(np.int32)


def forward_int8_sim(
    q_x: np.ndarray,
    q_layers: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    h1 = max_pool1d_2_int8(conv1d_relu_int8(q_x, q_layers["conv1"], padding=2))
    h2 = max_pool1d_2_int8(conv1d_relu_int8(h1, q_layers["conv2"], padding=2))
    h3 = conv1d_relu_int8(h2, q_layers["conv3"], padding=1)
    h4 = global_avg_pool1d_32_int8(h3)
    logits_q10 = linear_int8_to_q10(h4, q_layers["fc"])
    return {
        "after_pool1": h1,
        "after_pool2": h2,
        "after_conv3_relu": h3,
        "after_gap": h4,
        "logits_q10": logits_q10,
    }


def export_int8_weights(
    s_in: float,
    q_layers: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """
    二进制格式（小端序）：
      float32 s_in (1)
      依次按 conv1 -> conv2 -> conv3 -> fc 写入：
        int8[]  q_w
        int32[] q_b
        int32[] mult
        int32[] shift
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<f", s_in))
        for name in ("conv1", "conv2", "conv3", "fc"):
            layer = q_layers[name]
            f.write(np.ascontiguousarray(layer["q_w"], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(layer["q_b"], dtype="<i4").tobytes())
            f.write(np.ascontiguousarray(layer["mult"], dtype="<i4").tobytes())
            f.write(np.ascontiguousarray(layer["shift"], dtype="<i4").tobytes())

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[EXPORT] INT8 权重已导出: {out_path} ({out_path.stat().st_size:,} bytes, {size_kb:.2f} KB)")


def export_int8_golden(
    q_x: np.ndarray,
    y_test: np.ndarray,
    q_layers: dict[str, dict[str, np.ndarray]],
    out_path: Path,
    num_samples: int = 10,
) -> None:
    """
    导出前 num_samples 条样本的纯整数逐层黄金参考（C++ 端应实现 max_diff == 0）：
      uint32 num_samples
      每条记录依次为：
        int32 label (1)
        int8  q_input (1152)
        int8  after_pool1 (2048)
        int8  after_pool2 (1536)
        int8  after_conv3_relu (2048)
        int8  after_gap (64)
        int32 logits_q10 (6)
    """
    trace = forward_int8_sim(q_x[:num_samples], q_layers)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", num_samples))
        for i in range(num_samples):
            f.write(struct.pack("<i", int(y_test[i])))
            f.write(np.ascontiguousarray(q_x[i], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(trace["after_pool1"][i], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(trace["after_pool2"][i], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(trace["after_conv3_relu"][i], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(trace["after_gap"][i], dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(trace["logits_q10"][i], dtype="<i4").tobytes())

    preds = trace["logits_q10"].argmax(axis=1).tolist()
    print(f"[EXPORT] INT8 黄金参考已导出: {out_path} ({num_samples} samples, {out_path.stat().st_size:,} bytes)")
    print(f"         前 {num_samples} 条预测标签: {preds} | 真实标签: {y_test[:num_samples].tolist()}")


def main() -> None:
    cfg = Config()
    model = TinySensorCNN()
    model.load_state_dict(torch.load(cfg.save_path, map_location="cpu", weights_only=True))
    model.eval()

    X_train, _ = load_split(cfg.dataset_dir, "train")
    X_test, y_test = load_split(cfg.dataset_dir, "test")

    # 1. FP32 基准精度复核
    with torch.no_grad():
        fp32_logits = model(torch.from_numpy(X_test)).numpy()
        fp32_acc = (fp32_logits.argmax(axis=1) == y_test).mean() * 100.0

    # 2. 仅用训练集子集校准激活尺度
    scales = calibrate_activation_scales(model, X_train, num_calib=512, percentile=99.99)
    print("[CALIB]  激活缩放因子 (s_in -> conv1 -> conv2 -> conv3):")
    for k, v in scales.items():
        print(f"           {k:<6}: {v:.6f} (approx max = {v * 127:.3f})")

    # 3. 逐层 Per-Channel 量化权重 + 定点参数折叠
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    q_layers = {
        "conv1": quantize_per_channel(state["conv1.weight"], state["conv1.bias"], scales["input"], scales["conv1"]),
        "conv2": quantize_per_channel(state["conv2.weight"], state["conv2.bias"], scales["conv1"], scales["conv2"]),
        "conv3": quantize_per_channel(state["conv3.weight"], state["conv3.bias"], scales["conv2"], scales["conv3"]),
        "fc":    quantize_per_channel(state["fc.weight"],    state["fc.bias"],    scales["conv3"], LOGITS_SCALE),
    }

    # 4. 全量测试集纯整数比特级仿真（分批避免内存峰值）
    q_x_test = np.clip(np.round(X_test / scales["input"]), -127, 127).astype(np.int8)
    all_logits_q10 = []
    batch_size = 256
    for start in range(0, len(q_x_test), batch_size):
        out = forward_int8_sim(q_x_test[start : start + batch_size], q_layers)
        all_logits_q10.append(out["logits_q10"])
    logits_q10 = np.concatenate(all_logits_q10, axis=0)

    int8_preds = logits_q10.argmax(axis=1)
    int8_acc = (int8_preds == y_test).mean() * 100.0
    agreement = (int8_preds == fp32_logits.argmax(axis=1)).mean() * 100.0

    print("\n=== PTQ Static INT8 Simulation Summary ===")
    print(f"  FP32 Accuracy      : {fp32_acc:.2f}%")
    print(f"  INT8 Accuracy      : {int8_acc:.2f}% (Drop: {fp32_acc - int8_acc:+.2f}%)")
    print(f"  FP32/INT8 Match    : {agreement:.2f}% predictions identical")
    for c, name in enumerate(CLASS_NAMES):
        cls_acc = (int8_preds[y_test == c] == c).mean() * 100.0
        print(f"    {name:<20}: {cls_acc:.2f}%")

    # 5. 导出给 C++17 使用的 INT8 权重与黄金参考
    export_int8_weights(scales["input"], q_layers, Path("artifacts/weights_int8.bin"))
    export_int8_golden(q_x_test, y_test, q_layers, Path("artifacts/golden_int8.bin"), num_samples=10)


if __name__ == "__main__":
    main()

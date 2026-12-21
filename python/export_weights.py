from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as F

from train import Config, TinySensorCNN, load_split


WEIGHT_KEYS = [
    "conv1.weight", "conv1.bias",
    "conv2.weight", "conv2.bias",
    "conv3.weight", "conv3.bias",
    "fc.weight", "fc.bias",
]


def export_fp32_weights(model: TinySensorCNN, out_path: Path) -> None:
    """按固定顺序把全部权重/偏置打包为小端 float32 二进制文件。"""
    state = model.state_dict()
    arrays = [
        np.ascontiguousarray(state[k].detach().cpu().numpy(), dtype="<f4")
        for k in WEIGHT_KEYS
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for arr in arrays:
            f.write(arr.tobytes())

    total_floats = sum(a.size for a in arrays)
    print(f"[EXPORT] 权重已导出: {out_path} ({total_floats:,} floats, {out_path.stat().st_size:,} bytes)")


def verify_weight_roundtrip(model: TinySensorCNN, bin_path: Path) -> None:
    """自检：把刚导出的二进制文件读回新模型，确认与原权重逐比特一致。"""
    raw = np.fromfile(bin_path, dtype="<f4")
    state = model.state_dict()
    offset = 0
    max_diff = 0.0

    for k in WEIGHT_KEYS:
        ref = state[k].detach().cpu().numpy()
        loaded = raw[offset : offset + ref.size].reshape(ref.shape)
        offset += ref.size
        max_diff = max(max_diff, float(np.max(np.abs(ref - loaded))))

    assert offset == raw.size, f"字节数不匹配：已读 {offset}，文件共有 {raw.size}"
    assert max_diff == 0.0, f"权重校验失败，最大误差 {max_diff}"
    print(f"[VERIFY] 权重回读校验通过 (max_diff = {max_diff:.1e})")


@torch.no_grad()
def export_golden_reference(
    model: TinySensorCNN,
    X_test: np.ndarray,
    y_test: np.ndarray,
    out_path: Path,
    num_samples: int = 10,
) -> None:
    """
    导出前 num_samples 条样本的逐层中间输出，供 C++ 逐层对答案。
    文件格式（小端序）：
      uint32 num_samples
      紧接着 num_samples 条连续记录，每条包含：
        int32   label               (1)
        float32 input               (9 * 128   = 1152)
        float32 after_pool1         (32 * 64   = 2048)
        float32 after_pool2         (48 * 32   = 1536)
        float32 after_conv3_relu    (64 * 32   = 2048)
        float32 after_gap           (64)
        float32 logits              (6)
    """
    model.eval()
    x = torch.from_numpy(X_test[:num_samples])

    h1 = F.max_pool1d(F.relu(model.conv1(x)), kernel_size=2)
    h2 = F.max_pool1d(F.relu(model.conv2(h1)), kernel_size=2)
    h3 = F.relu(model.conv3(h2))
    h4 = h3.mean(dim=-1)
    logits = model.fc(h4)

    # 验证与 model(x) 完整前向输出完全一致
    ref_logits = model(x)
    assert torch.allclose(logits, ref_logits, atol=0.0), "逐层拆解结果与 forward() 不一致"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", num_samples))
        for i in range(num_samples):
            f.write(struct.pack("<i", int(y_test[i])))
            for tensor in (x[i], h1[i], h2[i], h3[i], h4[i], logits[i]):
                arr = np.ascontiguousarray(tensor.cpu().numpy(), dtype="<f4")
                f.write(arr.tobytes())

    preds = logits.argmax(dim=1).numpy()
    print(f"[EXPORT] 黄金参考已导出: {out_path} ({num_samples} samples, {out_path.stat().st_size:,} bytes)")
    print(f"         前 {num_samples} 条预测标签: {preds.tolist()} | 真实标签: {y_test[:num_samples].tolist()}")


def export_full_test_set(X_test: np.ndarray, y_test: np.ndarray, out_path: Path) -> None:
    """导出全量测试集（用于 C++ 端测全量准确率与吞吐）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n, c, l = X_test.shape
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", n, c, l))
        f.write(np.ascontiguousarray(X_test, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(y_test, dtype="<i4").tobytes())

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[EXPORT] 全量测试集已导出: {out_path} ({n} samples, {size_mb:.2f} MB)")


def main() -> None:
    cfg = Config()
    model = TinySensorCNN()
    model.load_state_dict(torch.load(cfg.save_path, map_location="cpu", weights_only=True))
    model.eval()

    X_test, y_test = load_split(cfg.dataset_dir, "test")

    # 复核基准精度
    with torch.no_grad():
        preds = model(torch.from_numpy(X_test)).argmax(dim=1).numpy()
        acc = (preds == y_test).mean() * 100.0
    print(f"[CHECK]  PyTorch FP32 基准测试准确率: {acc:.2f}%")

    weights_bin = Path("artifacts/weights_fp32.bin")
    golden_bin = Path("artifacts/golden_fp32.bin")
    test_bin = cfg.data_dir / "test_set_fp32.bin"

    export_fp32_weights(model, weights_bin)
    verify_weight_roundtrip(model, weights_bin)
    export_golden_reference(model, X_test, y_test, golden_bin, num_samples=10)
    export_full_test_set(X_test, y_test, test_bin)


if __name__ == "__main__":
    main()

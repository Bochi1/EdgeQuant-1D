from dataclasses import dataclass
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ==========================================
# 1. 配置与常量
# ==========================================
@dataclass(frozen=True)
class Config:
    seed: int = 42
    batch_size: int = 64
    epochs: int = 35
    lr: float = 1e-3
    weight_decay: float = 1e-4
    data_dir: Path = Path("data")
    save_path: Path = Path("checkpoints/best_model.pth")

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / "UCI HAR Dataset"


CLASS_NAMES = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
]

SIGNAL_TYPES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

DATASET_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. 数据准备与加载
# ==========================================
def ensure_dataset(cfg: Config) -> None:
    """若本地不存在 UCI HAR 数据集，则自动下载并解压。"""
    if cfg.dataset_dir.exists():
        return

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cfg.data_dir / "uci_har.zip"

    for url in DATASET_URLS:
        try:
            print(f"[INFO] 正在下载数据集：{url}")
            urllib.request.urlretrieve(url, zip_path)
            break
        except Exception as e:
            print(f"[WARN] 下载失败（{e}），尝试备用源...")
    else:
        raise RuntimeError("自动下载失败，请手动下载 UCI HAR Dataset.zip 并解压到 data/ 目录。")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cfg.data_dir)
    zip_path.unlink()

    # 兼容压缩包嵌套一层 zip 的情况
    nested_zip = cfg.data_dir / "UCI HAR Dataset.zip"
    if not cfg.dataset_dir.exists() and nested_zip.exists():
        with zipfile.ZipFile(nested_zip, "r") as zf:
            zf.extractall(cfg.data_dir)
        nested_zip.unlink()


def load_split(dataset_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """读取 9 通道传感器波形，返回 X: (N, 9, 128), y: (N,)。"""
    sig_dir = dataset_dir / split / "Inertial Signals"
    channels = [np.loadtxt(sig_dir / f"{s}_{split}.txt", dtype=np.float32) for s in SIGNAL_TYPES]
    X = np.stack(channels, axis=1)
    y = np.loadtxt(dataset_dir / split / f"y_{split}.txt", dtype=np.int64) - 1
    return X, y


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ==========================================
# 3. 轻量 1D-CNN 模型（仅保留带权重层）
# ==========================================
class TinySensorCNN(nn.Module):
    """硬件友好型 1D-CNN：(B, 9, 128) -> (B, 6)，共 18,870 参数。"""

    def __init__(self, in_channels: int = 9, num_classes: int = 6):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 48, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(48, 64, kernel_size=3, padding=1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool1d(F.relu(self.conv1(x)), kernel_size=2)  # (B, 32, 64)
        x = F.max_pool1d(F.relu(self.conv2(x)), kernel_size=2)  # (B, 48, 32)
        x = F.relu(self.conv3(x))                               # (B, 64, 32)
        x = x.mean(dim=-1)                                      # GlobalAvgPool -> (B, 64)
        x = F.dropout(x, p=0.2, training=self.training)
        return self.fc(x)


# ==========================================
# 4. 训练与评估函数
# ==========================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, list[float]]:
    model.eval()
    preds_all, labels_all = [], []
    for xb, yb in loader:
        preds_all.append(model(xb.to(device)).argmax(dim=1).cpu())
        labels_all.append(yb)

    preds = torch.cat(preds_all)
    labels = torch.cat(labels_all)
    overall = (preds == labels).float().mean().item() * 100.0
    per_class = [
        (preds[labels == c] == c).float().mean().item() * 100.0
        for c in range(len(CLASS_NAMES))
    ]
    return overall, per_class


# ==========================================
# 5. 主入口
# ==========================================
def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dataset(cfg)

    X_train, y_train = load_split(cfg.dataset_dir, "train")
    X_test, y_test = load_split(cfg.dataset_dir, "test")
    train_loader = make_loader(X_train, y_train, cfg.batch_size, shuffle=True)
    test_loader = make_loader(X_test, y_test, cfg.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinySensorCNN().to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Device: {device} | Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"[INFO] Params: {num_params:,} ({num_params * 4 / 1024:.2f} KB FP32)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    cfg.save_path.parent.mkdir(parents=True, exist_ok=True)

    best_acc, best_per_class = 0.0, []
    for epoch in range(1, cfg.epochs + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        acc, per_class = evaluate(model, test_loader, device)

        saved = acc > best_acc
        if saved:
            best_acc, best_per_class = acc, per_class
            torch.save(model.state_dict(), cfg.save_path)

        if saved or epoch == 1 or epoch % 5 == 0:
            tag = " [BEST]" if saved else ""
            print(f"Epoch {epoch:02d}/{cfg.epochs} | Loss: {loss:.4f} | Test Acc: {acc:.2f}%{tag}")

    print(f"\n[DONE] Best Test Acc: {best_acc:.2f}% -> {cfg.save_path}")
    for name, acc in zip(CLASS_NAMES, best_per_class):
        print(f"  {name:<20}: {acc:.2f}%")


if __name__ == "__main__":
    main()

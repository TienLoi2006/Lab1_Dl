"""Engine huấn luyện, đánh giá, suy luận và lưu/tải checkpoint chuẩn `state_dict` cho FashionMLP."""

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models import FashionMLP


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = "adam",
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    """Khởi tạo bộ tối ưu hóa (optimizer) theo tên chuỗi.

    Args:
        model: Mô hình cần cập nhật trọng số.
        optimizer_name: Tên optimizer (`"sgd"`, `"adam"`, `"adamw"`).
        lr: Tốc độ học (learning rate).
        weight_decay: Hệ số phạt L2 regularization.
        momentum: Hệ số quán tính (chỉ áp dụng cho SGD).

    Returns:
        Đối tượng `torch.optim.Optimizer`.

    Raises:
        ValueError: Nếu tên optimizer không được hỗ trợ.
    """
    key = optimizer_name.lower().strip()
    if key == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    if key == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    if key == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    raise ValueError(
        f"Optimizer '{optimizer_name}' không được hỗ trợ. Vui lòng chọn: sgd, adam, adamw."
    )


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Huấn luyện mô hình trong 1 epoch theo đúng quy trình 5 bước chuẩn của PyTorch.

    Args:
        model: Mô hình cần huấn luyện.
        train_loader: DataLoader của tập Train.
        criterion: Hàm mất mát (ví dụ `nn.CrossEntropyLoss()`).
        optimizer: Bộ tối ưu hóa trọng số.
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).

    Returns:
        Cặp `(avg_loss, accuracy)` tính theo từng mẫu trên toàn bộ tập Train.
    """
    model.train()  # Bật chế độ train (Dropout và BatchNorm hoạt động)
    running_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()                 # Bước 1: Xóa gradient tích lũy từ batch trước
        logits = model(images)                # Bước 2: Lan truyền xuôi (forward pass)
        loss = criterion(logits, labels)      # Bước 3: Tính giá trị loss
        loss.backward()                       # Bước 4: Lan truyền ngược tính gradient (autograd)
        optimizer.step()                      # Bước 5: Cập nhật trọng số

        batch_size = labels.size(0)
        # Dùng `.item()` để tách khỏi đồ thị tính toán, tránh rò rỉ bộ nhớ VRAM
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total_samples += batch_size

    avg_loss = running_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Đánh giá mô hình trên tập Validation hoặc Test.

    Args:
        model: Mô hình cần đánh giá.
        data_loader: DataLoader của tập Validation hoặc Test.
        criterion: Hàm mất mát.
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).

    Returns:
        Cặp `(avg_loss, accuracy)` tính theo từng mẫu.
    """
    model.eval()  # Bật chế độ đánh giá (tắt Dropout, cố định running stats của BatchNorm)
    running_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():  # Tắt Autograd để tiết kiệm bộ nhớ và tăng tốc đánh giá
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_samples += batch_size

    avg_loss = running_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy


def save_checkpoint(
    model: FashionMLP,
    filepath: Union[str, Path],
    epoch: int,
    val_acc: float,
    val_loss: float,
    mean: Optional[float] = None,
    std: Optional[float] = None,
    extra_info: Optional[Dict[str, Any]] = None,
) -> Path:
    """Lưu trọng số mô hình (`state_dict`) kèm cấu hình kiến trúc và thống kê chuẩn hóa.

    Toàn bộ metadata chỉ dùng kiểu nguyên thủy Python để luôn tải an toàn với
    `torch.load(..., weights_only=True)` trên PyTorch 2.x.

    Args:
        model: Mô hình `FashionMLP` cần lưu.
        filepath: Đường dẫn file checkpoint `.pth`.
        epoch: Epoch đạt kết quả tốt nhất.
        val_acc: Validation Accuracy tương ứng.
        val_loss: Validation Loss tương ứng.
        mean: Giá trị trung bình pixel của tập Train (nếu có).
        std: Độ lệch chuẩn pixel của tập Train (nếu có).
        extra_info: Thông tin bổ sung dạng dict (tùy chọn).

    Returns:
        Đối tượng `Path` trỏ tới file checkpoint đã lưu.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "epoch": int(epoch),
        "val_acc": float(val_acc),
        "val_loss": float(val_loss),
        "mean": float(mean) if mean is not None else None,
        "std": float(std) if std is not None else None,
        "extra_info": extra_info or {},
    }
    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    filepath: Union[str, Path],
    device: torch.device,
) -> Tuple[FashionMLP, Dict[str, Any]]:
    """Tải checkpoint `.pth`, tự động khởi tạo lại đúng kiến trúc `FashionMLP` và nạp trọng số.

    Args:
        filepath: Đường dẫn file checkpoint `.pth`.
        device: Thiết bị đích (dùng `map_location=device` để tương thích GPU Colab ↔ CPU máy cá nhân).

    Returns:
        Cặp `(model, checkpoint)` với `model` đã ở chế độ `eval()`.
    """
    path = Path(filepath)
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    model = FashionMLP(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def fit(
    model: FashionMLP,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    scheduler: Optional[Any] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    mean: Optional[float] = None,
    std: Optional[float] = None,
    extra_info: Optional[Dict[str, Any]] = None,
    restore_best_weights: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Điều phối toàn bộ quá trình huấn luyện nhiều epoch, ghi lịch sử và lưu Best Checkpoint.

    Args:
        model: Mô hình `FashionMLP` cần huấn luyện.
        train_loader: DataLoader tập Train.
        val_loader: DataLoader tập Validation.
        criterion: Hàm mất mát.
        optimizer: Bộ tối ưu hóa.
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).
        epochs: Tổng số epoch huấn luyện.
        scheduler: Learning rate scheduler (tùy chọn).
        checkpoint_path: Đường dẫn lưu Best Checkpoint `.pth` (tùy chọn).
        mean: Giá trị mean tập Train để lưu kèm checkpoint.
        std: Giá trị std tập Train để lưu kèm checkpoint.
        extra_info: Thông tin bổ sung lưu kèm checkpoint.
        restore_best_weights: Nếu True, khôi phục trọng số tại epoch có `val_acc` cao nhất.
        verbose: Nếu True, in tiến trình từng epoch.

    Returns:
        Dictionary chứa `history`, `best_val_acc`, `best_val_loss`, `best_epoch`,
        `total_time_sec` và `checkpoint_path`.
    """
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_sec": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    saved_path: Optional[str] = None

    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc = evaluate(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_time = time.perf_counter() - epoch_start

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(current_lr)
        history["epoch_time_sec"].append(float(epoch_time))

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = float(val_acc)
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

            if checkpoint_path is not None:
                path_obj = save_checkpoint(
                    model=model,
                    filepath=checkpoint_path,
                    epoch=epoch,
                    val_acc=val_acc,
                    val_loss=val_loss,
                    mean=mean,
                    std=std,
                    extra_info=extra_info,
                )
                saved_path = str(path_obj)

        if verbose:
            marker = " *" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {train_loss:.4f} - Acc: {train_acc * 100:.2f}% | "
                f"Val Loss: {val_loss:.4f} - Acc: {val_acc * 100:.2f}% | "
                f"LR: {current_lr:.6f} | {epoch_time:.2f}s{marker}"
            )

    total_time = time.perf_counter() - total_start

    # Khôi phục trọng số tốt nhất để mô hình trả về khớp 100% với file checkpoint đã lưu
    if restore_best_weights and best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    if verbose:
        print(
            f"Hoàn tất huấn luyện sau {total_time:.2f}s. "
            f"Tốt nhất tại epoch {best_epoch}: "
            f"Val Acc = {best_val_acc * 100:.2f}%, Val Loss = {best_val_loss:.4f}"
        )

    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "total_time_sec": float(total_time),
        "checkpoint_path": saved_path,
    }


def predict_all(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Chạy suy luận trên toàn bộ DataLoader và thu thập ảnh, nhãn thật, nhãn dự đoán & xác suất.

    Args:
        model: Mô hình đã huấn luyện.
        data_loader: DataLoader cần dự đoán (thường là tập Test).
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).

    Returns:
        Dictionary trên CPU chứa:
        - `images`: Tensor ảnh `(N, C, H, W)`
        - `labels`: Tensor nhãn thật `(N,)`
        - `preds`: Tensor nhãn dự đoán `(N,)`
        - `probs`: Tensor độ tự tin cao nhất của lớp dự đoán `(N,)`
        - `all_probs`: Tensor phân phối xác suất đầy đủ `(N, num_classes)`
    """
    model.eval()
    all_images: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_preds: List[torch.Tensor] = []
    all_max_probs: List[torch.Tensor] = []
    all_probs_list: List[torch.Tensor] = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = probs.max(dim=1)

            all_images.append(images.detach().cpu())
            all_labels.append(labels.detach().cpu())
            all_preds.append(preds.detach().cpu())
            all_max_probs.append(max_probs.detach().cpu())
            all_probs_list.append(probs.detach().cpu())

    return {
        "images": torch.cat(all_images, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "preds": torch.cat(all_preds, dim=0),
        "probs": torch.cat(all_max_probs, dim=0),
        "all_probs": torch.cat(all_probs_list, dim=0),
    }

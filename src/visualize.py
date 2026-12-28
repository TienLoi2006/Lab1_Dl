"""Các hàm trực quan hóa dữ liệu, đồ thị huấn luyện, so sánh thí nghiệm và phân tích lỗi cho FashionMNIST."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import Subset

from src.config import CLASS_NAMES
from src.dataset import unnormalize_image


def _to_numpy_1d(values: Union[torch.Tensor, np.ndarray, Sequence[int]]) -> np.ndarray:
    """Chuyển nhãn hoặc dự đoán sang mảng NumPy 1 chiều trên CPU."""
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().ravel()
    return np.asarray(values).ravel()


def _finalize_figure(
    fig: plt.Figure,
    save_path: Optional[Union[str, Path]],
    show: bool,
) -> Optional[plt.Figure]:
    """Lưu file ảnh (nếu có đường dẫn) và quyết định hiển thị hay đóng figure.

    Khi `show=True`, đóng figure sau `plt.show()` và trả về `None` để tránh
    Jupyter Notebook tự động vẽ lặp lại ảnh lần thứ hai ở cuối cell.
    """
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
        plt.close(fig)
        return None

    plt.close(fig)
    return fig


def plot_eda_distributions(
    data_bundle: Dict[str, Any],
    audit_report: Dict[str, Any],
    class_names: Sequence[str] = CLASS_NAMES,
    sample_size: int = 5000,
    seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Vẽ 2 biểu đồ EDA cạnh nhau: phân bố lớp (Train/Val/Test) và phân bố cường độ pixel.

    Args:
        data_bundle: Dictionary trả về từ `get_dataloaders(...)`.
        audit_report: Dictionary trả về từ `audit_dataset_integrity(...)`.
        class_names: Danh sách tên 10 lớp trang phục.
        sample_size: Số lượng ảnh Train lấy mẫu để vẽ histogram pixel nhanh và mượt.
        seed: Hạt giống ngẫu nhiên khi lấy mẫu ảnh Train.
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        `None` khi `show=True`, ngược lại trả về đối tượng `Figure`.
    """
    fig, (ax_cls, ax_pix) = plt.subplots(1, 2, figsize=(16, 5.4))
    fig.suptitle(
        "Phân tích khám phá dữ liệu (EDA) — Phân bố lớp và chuẩn hóa Pixel",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Subplot 1: Phân bố số lượng ảnh theo lớp trên cả 3 tập Train / Validation / Test
    x = np.arange(len(class_names))
    bar_width = 0.26
    train_counts = audit_report["train"]["class_counts"]
    val_counts = audit_report["val"]["class_counts"]
    test_counts = audit_report["test"]["class_counts"]

    ax_cls.bar(x - bar_width, train_counts, width=bar_width, color="steelblue", label=f"Train ({sum(train_counts):,})")
    ax_cls.bar(x, val_counts, width=bar_width, color="darkorange", label=f"Validation ({sum(val_counts):,})")
    ax_cls.bar(x + bar_width, test_counts, width=bar_width, color="forestgreen", label=f"Test ({sum(test_counts):,})")

    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels(class_names, rotation=32, ha="right", fontsize=9)
    ax_cls.set_ylabel("Số lượng ảnh")
    ax_cls.set_title("Phân bố số lượng ảnh theo lớp (Train / Val / Test)", fontsize=11, pad=8)
    ax_cls.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_cls.legend(loc="upper right", fontsize=9)

    if train_counts and val_counts and test_counts:
        if len(set(train_counts)) == 1 and len(set(val_counts)) == 1 and len(set(test_counts)) == 1:
            ax_cls.text(
                0.5,
                0.93,
                f"Cân bằng tuyệt đối: {train_counts[0]:,} Train | {val_counts[0]:,} Val | {test_counts[0]:,} Test / lớp",
                transform=ax_cls.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eef6ee", "edgecolor": "forestgreen"},
            )
            ax_cls.set_ylim(0, max(train_counts) * 1.2)

    # Subplot 2: Phân bố cường độ Pixel trước và sau Normalize
    train_ds = data_bundle["train_dataset"]
    if isinstance(train_ds, Subset):
        raw_train_pixels = train_ds.dataset.data[list(train_ds.indices)]
    else:
        raw_train_pixels = train_ds.data

    total_train = int(raw_train_pixels.shape[0])
    chosen_size = min(sample_size, total_train)
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(total_train, size=chosen_size, replace=False)

    pixels_raw = (raw_train_pixels[chosen_idx].to(torch.float32) / 255.0).numpy().ravel()
    mean = float(data_bundle["mean"])
    std = float(data_bundle["std"])
    pixels_norm = (pixels_raw - mean) / std

    ax_pix.hist(
        pixels_raw,
        bins=50,
        density=True,
        alpha=0.55,
        color="steelblue",
        label=f"Trước Normalize [0, 1] (mean={pixels_raw.mean():.3f}, std={pixels_raw.std():.3f})",
    )
    ax_pix.hist(
        pixels_norm,
        bins=50,
        density=True,
        alpha=0.55,
        color="crimson",
        label=f"Sau Normalize (mean={pixels_norm.mean():.3f}, std={pixels_norm.std():.3f})",
    )
    ax_pix.set_title(f"Phân bố cường độ Pixel (mẫu {chosen_size:,} ảnh Train)", fontsize=11, pad=8)
    ax_pix.set_xlabel("Giá trị pixel")
    ax_pix.set_ylabel("Mật độ (Density)")
    ax_pix.grid(True, linestyle=":", alpha=0.6)
    ax_pix.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return _finalize_figure(fig, save_path, show)


def plot_sample_images(
    dataset: Any,
    mean: float,
    std: float,
    class_names: Sequence[str] = CLASS_NAMES,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Hiển thị lưới 2x5 gồm một ảnh mẫu đại diện cho mỗi lớp trong FashionMNIST.

    Args:
        dataset: PyTorch Dataset (trả về `(image_tensor, label)`).
        mean: Giá trị mean dùng để chuẩn hóa (phục vụ un-normalize khi vẽ).
        std: Giá trị std dùng để chuẩn hóa.
        class_names: Danh sách tên 10 lớp.
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        `None` khi `show=True`, ngược lại trả về đối tượng `Figure`.
    """
    num_classes = len(class_names)
    samples: Dict[int, torch.Tensor] = {}

    for idx in range(len(dataset)):
        img, label = dataset[idx]
        label_int = int(label)
        if label_int not in samples:
            samples[label_int] = img
        if len(samples) == num_classes:
            break

    fig, axes = plt.subplots(2, 5, figsize=(12, 5.8))
    fig.suptitle(
        "Ảnh mẫu đại diện cho 10 lớp trong bộ dữ liệu FashionMNIST",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for cls_idx, ax in enumerate(axes.flat):
        if cls_idx in samples:
            img = unnormalize_image(samples[cls_idx], mean, std).squeeze(0).numpy()
            ax.imshow(img, cmap="gray")
            ax.set_title(f"{cls_idx}: {class_names[cls_idx]}", fontsize=10, pad=6)
        ax.axis("off")

    fig.tight_layout(h_pad=1.8, rect=(0.0, 0.0, 1.0, 0.93))
    return _finalize_figure(fig, save_path, show)


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = "Đồ thị Loss và Accuracy trong quá trình huấn luyện",
    best_epoch: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Vẽ 2 đồ thị cạnh nhau: Train vs Val Loss và Train vs Val Accuracy (%).

    Args:
        history: Dict chứa `train_loss`, `val_loss`, `train_acc`, `val_acc`.
        title: Tiêu đề chung của biểu đồ.
        best_epoch: Epoch đạt kết quả tốt nhất để đánh dấu đường nét đứt (tùy chọn).
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        Đối tượng `matplotlib.figure.Figure`.
    """
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    train_acc_pct = [acc * 100.0 for acc in history["train_acc"]]
    val_acc_pct = [acc * 100.0 for acc in history["val_acc"]]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    # Biểu đồ Loss
    ax_loss.plot(epochs, history["train_loss"], marker="o", markersize=4, label="Train Loss")
    ax_loss.plot(epochs, history["val_loss"], marker="s", markersize=4, label="Validation Loss")
    if best_epoch is not None:
        ax_loss.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Epoch ({best_epoch})",
        )
    ax_loss.set_title("Loss qua các Epoch", fontsize=11)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, linestyle=":", alpha=0.6)
    ax_loss.legend()

    # Biểu đồ Accuracy
    ax_acc.plot(epochs, train_acc_pct, marker="o", markersize=4, label="Train Accuracy")
    ax_acc.plot(epochs, val_acc_pct, marker="s", markersize=4, label="Validation Accuracy")
    if best_epoch is not None:
        ax_acc.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Epoch ({best_epoch})",
        )
    ax_acc.set_title("Accuracy qua các Epoch", fontsize=11)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, linestyle=":", alpha=0.6)
    ax_acc.legend()

    fig.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_experiment_comparison(
    suite_results: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """So sánh kết quả các thí nghiệm trên 3 biểu đồ: Val Loss, Val Acc và xếp hạng Best Val Acc.

    Args:
        suite_results: Dictionary trả về từ `run_experiment_suite(...)`.
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        Đối tượng `matplotlib.figure.Figure`.
    """
    experiments = suite_results.get("experiments", [])
    best_name = suite_results.get("best_experiment_name")

    fig, (ax_loss, ax_acc, ax_bar) = plt.subplots(1, 3, figsize=(18, 5.2))
    fig.suptitle(
        "So sánh hiệu năng giữa các thí nghiệm MLP trên tập Validation",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    names: List[str] = []
    best_accs: List[float] = []
    bar_colors: List[str] = []

    for res in experiments:
        name = res["name"]
        history = res["history"]
        epochs = np.arange(1, len(history["val_loss"]) + 1)
        val_acc_pct = [acc * 100.0 for acc in history["val_acc"]]

        is_best = name == best_name
        linewidth = 2.6 if is_best else 1.7
        ax_loss.plot(epochs, history["val_loss"], linewidth=linewidth, label=name)
        ax_acc.plot(epochs, val_acc_pct, linewidth=linewidth, label=name)

        names.append(name)
        best_accs.append(res["best_val_acc"] * 100.0)
        bar_colors.append("forestgreen" if is_best else "steelblue")

    ax_loss.set_title("Validation Loss qua các Epoch", fontsize=11)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Validation Loss")
    ax_loss.grid(True, linestyle=":", alpha=0.6)
    ax_loss.legend(fontsize=8)

    ax_acc.set_title("Validation Accuracy qua các Epoch", fontsize=11)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation Accuracy (%)")
    ax_acc.grid(True, linestyle=":", alpha=0.6)
    ax_acc.legend(fontsize=8)

    # Biểu đồ cột ngang xếp hạng theo Best Val Accuracy (%)
    order = np.argsort(best_accs)
    sorted_names = [names[i] for i in order]
    sorted_accs = [best_accs[i] for i in order]
    sorted_colors = [bar_colors[i] for i in order]

    y_pos = np.arange(len(sorted_names))
    bars = ax_bar.barh(y_pos, sorted_accs, color=sorted_colors, alpha=0.9)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(sorted_names, fontsize=9)
    ax_bar.set_xlabel("Best Validation Accuracy (%)")
    ax_bar.set_title("Xếp hạng Best Validation Accuracy", fontsize=11)
    if sorted_accs:
        min_acc = max(0.0, min(sorted_accs) - 5.0)
        max_acc = min(100.0, max(sorted_accs) + 3.0)
        ax_bar.set_xlim(min_acc, max_acc)
    ax_bar.grid(True, axis="x", linestyle=":", alpha=0.6)

    for bar, acc_val in zip(bars, sorted_accs):
        ax_bar.text(
            acc_val + 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{acc_val:.2f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_predicted_vs_actual(
    predictions: Dict[str, torch.Tensor],
    mean: float,
    std: float,
    class_names: Sequence[str] = CLASS_NAMES,
    num_images: int = 16,
    seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Hiển thị lưới ảnh tập Test kèm nhãn thật, nhãn dự đoán và độ tự tin (%).

    Tiêu đề màu xanh lá khi dự đoán đúng và màu đỏ khi dự đoán sai.

    Args:
        predictions: Dict trả về từ `predict_all(...)` (`images`, `labels`, `preds`, `probs`).
        mean: Giá trị mean dùng khi chuẩn hóa.
        std: Giá trị std dùng khi chuẩn hóa.
        class_names: Danh sách tên 10 lớp.
        num_images: Số ảnh cần hiển thị.
        seed: Hạt giống ngẫu nhiên để chọn mẫu tái lập.
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        Đối tượng `matplotlib.figure.Figure`.
    """
    images = predictions["images"]
    labels = predictions["labels"]
    preds = predictions["preds"]
    probs = predictions["probs"]

    total = len(labels)
    count = min(num_images, total)
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(total, size=count, replace=False)

    cols = min(4, count)
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.2))
    axes_flat = np.atleast_1d(axes).ravel()

    fig.suptitle(
        "So sánh nhãn dự đoán (Pred) và nhãn thật (True) trên tập Test",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= count:
            ax.axis("off")
            continue

        sample_idx = int(chosen_indices[ax_idx])
        img = unnormalize_image(images[sample_idx], mean, std).squeeze(0).numpy()
        true_cls = int(labels[sample_idx].item())
        pred_cls = int(preds[sample_idx].item())
        conf_pct = float(probs[sample_idx].item()) * 100.0

        is_correct = true_cls == pred_cls
        title_color = "forestgreen" if is_correct else "crimson"

        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Thật: {class_names[true_cls]}\nDự đoán: {class_names[pred_cls]} ({conf_pct:.1f}%)",
            fontsize=9,
            color=title_color,
            fontweight="bold" if not is_correct else "normal",
        )
        ax.axis("off")

    fig.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_misclassified_images(
    predictions: Dict[str, torch.Tensor],
    mean: float,
    std: float,
    class_names: Sequence[str] = CLASS_NAMES,
    num_images: int = 16,
    sort_by_confidence: bool = True,
    seed: int = 42,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Hiển thị các mẫu dự đoán sai trên tập Test để hỗ trợ phân tích nguyên nhân lỗi.

    Args:
        predictions: Dict trả về từ `predict_all(...)`.
        mean: Giá trị mean dùng khi chuẩn hóa.
        std: Giá trị std dùng khi chuẩn hóa.
        class_names: Danh sách tên 10 lớp.
        num_images: Số lượng ảnh sai tối đa cần hiển thị.
        sort_by_confidence: Nếu True, ưu tiên mẫu đoán sai nhưng độ tự tin cao nhất.
        seed: Hạt giống ngẫu nhiên khi `sort_by_confidence=False`.
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        Đối tượng `matplotlib.figure.Figure`.
    """
    images = predictions["images"]
    labels = predictions["labels"]
    preds = predictions["preds"]
    probs = predictions["probs"]

    wrong_indices = torch.where(preds != labels)[0]
    if len(wrong_indices) == 0:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.text(
            0.5,
            0.5,
            "Không có mẫu nào bị dự đoán sai!",
            ha="center",
            va="center",
            fontsize=12,
            color="forestgreen",
            fontweight="bold",
        )
        ax.axis("off")
        return _finalize_figure(fig, save_path, show)

    if sort_by_confidence:
        wrong_probs = probs[wrong_indices]
        sorted_order = torch.argsort(wrong_probs, descending=True)
        selected_indices = wrong_indices[sorted_order][:num_images].tolist()
        subtitle = "(Ưu tiên các mẫu đoán sai với độ tự tin cao nhất)"
    else:
        rng = np.random.default_rng(seed)
        count = min(num_images, len(wrong_indices))
        chosen = rng.choice(wrong_indices.numpy(), size=count, replace=False)
        selected_indices = [int(i) for i in chosen]
        subtitle = "(Chọn ngẫu nhiên)"

    count = len(selected_indices)
    cols = min(4, count)
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.2))
    axes_flat = np.atleast_1d(axes).ravel()

    fig.suptitle(
        f"Phân tích các ảnh dự đoán sai trên tập Test {subtitle}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= count:
            ax.axis("off")
            continue

        sample_idx = selected_indices[ax_idx]
        img = unnormalize_image(images[sample_idx], mean, std).squeeze(0).numpy()
        true_cls = int(labels[sample_idx].item())
        pred_cls = int(preds[sample_idx].item())
        conf_pct = float(probs[sample_idx].item()) * 100.0

        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Thật: {class_names[true_cls]}\nDự đoán: {class_names[pred_cls]} ({conf_pct:.1f}%)",
            fontsize=9,
            color="crimson",
            fontweight="bold",
        )
        ax.axis("off")

    fig.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_confusion_matrix(
    labels: Union[torch.Tensor, np.ndarray, Sequence[int]],
    preds: Union[torch.Tensor, np.ndarray, Sequence[int]],
    class_names: Sequence[str] = CLASS_NAMES,
    normalize: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Vẽ ma trận nhầm lẫn (Confusion Matrix) 10x10 bằng thuần matplotlib.

    Args:
        labels: Nhãn thật.
        preds: Nhãn dự đoán.
        class_names: Danh sách tên 10 lớp.
        normalize: Nếu True, chuẩn hóa theo từng hàng (tỉ lệ %).
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        Đối tượng `matplotlib.figure.Figure`.
    """
    y_true = _to_numpy_1d(labels)
    y_pred = _to_numpy_1d(preds)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        title = "Ma trận nhầm lẫn trên tập Test (chuẩn hóa theo nhãn thật)"
    else:
        display_cm = cm
        title = "Ma trận nhầm lẫn trên tập Test (số lượng mẫu)"

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(display_cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11)
    ax.set_ylabel("Nhãn thật (True Label)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    threshold = display_cm.max() / 2.0 if display_cm.size > 0 else 0.0
    for i in range(display_cm.shape[0]):
        for j in range(display_cm.shape[1]):
            value = display_cm[i, j]
            text = f"{value * 100:.1f}%" if normalize else f"{int(value)}"
            text_color = "white" if value > threshold else "black"
            ax.text(j, i, text, ha="center", va="center", color=text_color, fontsize=8.5)

    fig.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_per_class_accuracy(
    labels: Union[torch.Tensor, np.ndarray, Sequence[int]],
    preds: Union[torch.Tensor, np.ndarray, Sequence[int]],
    class_names: Sequence[str] = CLASS_NAMES,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """Vẽ biểu đồ cột ngang thể hiện độ chính xác (%) riêng cho từng lớp trang phục.

    Args:
        labels: Nhãn thật.
        preds: Nhãn dự đoán.
        class_names: Danh sách tên 10 lớp.
        save_path: Đường dẫn lưu ảnh `.png` (tùy chọn).
        show: Nếu True, hiển thị ngay trên notebook.

    Returns:
        Đối tượng `matplotlib.figure.Figure`.
    """
    y_true = _to_numpy_1d(labels)
    y_pred = _to_numpy_1d(preds)
    overall_acc = float((y_true == y_pred).mean()) * 100.0 if len(y_true) > 0 else 0.0

    class_accs: List[float] = []
    for cls_idx in range(len(class_names)):
        mask = y_true == cls_idx
        if mask.sum() == 0:
            class_accs.append(0.0)
        else:
            class_accs.append(float((y_pred[mask] == cls_idx).mean()) * 100.0)

    order = np.argsort(class_accs)
    sorted_names = [class_names[i] for i in order]
    sorted_accs = [class_accs[i] for i in order]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    y_pos = np.arange(len(sorted_names))
    colors = ["forestgreen" if acc >= overall_acc else "coral" for acc in sorted_accs]
    bars = ax.barh(y_pos, sorted_accs, color=colors, alpha=0.9)

    ax.axvline(
        overall_acc,
        color="navy",
        linestyle="--",
        linewidth=1.5,
        label=f"Trung bình toàn bộ Test: {overall_acc:.2f}%",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=10)
    ax.set_xlabel("Độ chính xác (%)")
    ax.set_xlim(0, 108)
    ax.set_title("Độ chính xác phân loại theo từng lớp trên tập Test", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

    for bar, acc_val in zip(bars, sorted_accs):
        ax.text(
            acc_val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{acc_val:.2f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return _finalize_figure(fig, save_path, show)

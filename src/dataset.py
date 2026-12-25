"""Pipeline xử lý dữ liệu FashionMNIST: tải dữ liệu, chia Stratified Train/Val, tự tính mean/std, Transforms và DataLoader."""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    SEED,
    VAL_SIZE,
)


def get_train_val_indices(
    targets: Union[torch.Tensor, Sequence[int]],
    val_size: int = VAL_SIZE,
    seed: int = SEED,
) -> Tuple[List[int], List[int]]:
    """Chia chỉ số tập Train gốc thành Train và Validation theo phương pháp Stratified Split.

    Việc phân tầng theo nhãn (`stratify`) đảm bảo cả 10 lớp trang phục đều được chia
    đồng đều tuyệt đối (mặc định 5,000 ảnh/lớp cho Train và 1,000 ảnh/lớp cho Validation).

    Args:
        targets: Danh sách hoặc tensor 1D chứa nhãn lớp tương ứng với từng ảnh train gốc.
        val_size: Số lượng mẫu dành cho tập Validation.
        seed: Hạt giống ngẫu nhiên để tái lập phép chia giữa các lần chạy.

    Returns:
        Cặp `(train_indices, val_indices)` là hai danh sách chỉ số không giao nhau.

    Raises:
        ValueError: Nếu `val_size` không nằm trong khoảng hợp lệ `(0, tổng số mẫu)`.
    """
    if isinstance(targets, torch.Tensor):
        targets_np = targets.detach().cpu().numpy()
    else:
        targets_np = np.asarray(targets)

    total_samples = len(targets_np)
    if not (0 < val_size < total_samples):
        raise ValueError(
            f"Giá trị val_size={val_size} không hợp lệ; phải thỏa mãn 0 < val_size < {total_samples}."
        )

    all_indices = np.arange(total_samples)
    train_indices, val_indices = train_test_split(
        all_indices,
        test_size=val_size,
        random_state=seed,
        stratify=targets_np,
    )
    return train_indices.tolist(), val_indices.tolist()


def compute_train_stats(
    raw_train_dataset: datasets.FashionMNIST,
    train_indices: Sequence[int],
) -> Tuple[float, float]:
    """Tự tính giá trị trung bình (mean) và độ lệch chuẩn (std) chỉ trên tập Train.

    Cách làm này tránh hoàn toàn data leakage vì không chạm tới ảnh của tập Validation
    hay Test, đồng thời không phụ thuộc vào con số hardcode bên ngoài.

    Args:
        raw_train_dataset: Đối tượng `FashionMNIST(train=True)` gốc.
        train_indices: Danh sách chỉ số của các mẫu thuộc tập Train.

    Returns:
        Cặp số thực `(mean, std)` tính trên thang giá trị `[0.0, 1.0]`.
    """
    # `raw_train_dataset.data` có shape (60000, 28, 28), kiểu uint8 trong khoảng [0, 255].
    # Chia cho 255.0 để khớp chính xác với thang [0.0, 1.0] của `transforms.ToTensor()`.
    train_pixels = raw_train_dataset.data[list(train_indices)].to(torch.float32) / 255.0
    mean = float(train_pixels.mean().item())
    std = float(train_pixels.std(unbiased=False).item())
    return mean, std


def build_transforms(
    mean: float,
    std: float,
    use_augmentation: bool = False,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Khởi tạo hai bộ biến đổi ảnh riêng biệt cho tập Train và tập Validation/Test.

    Args:
        mean: Giá trị trung bình pixel của tập Train (thang `[0.0, 1.0]`).
        std: Độ lệch chuẩn pixel của tập Train (thang `[0.0, 1.0]`).
        use_augmentation: Nếu True, bật Data Augmentation nhẹ cho tập Train.

    Returns:
        Cặp `(train_transform, eval_transform)`.
    """
    train_ops: List[Any] = []
    if use_augmentation:
        # Chỉ áp dụng phép biến đổi hợp lý với ảnh thời trang (lật ngang, xoay/dịch nhẹ).
        # Không dùng RandomVerticalFlip vì quần áo/giày dép không bị lộn ngược trong thực tế.
        train_ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            ]
        )

    normalize_ops = [
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,)),
    ]
    train_transform = transforms.Compose(train_ops + normalize_ops)

    # Tập Validation và Test tuyệt đối KHÔNG áp dụng augmentation để đánh giá khách quan.
    eval_transform = transforms.Compose(normalize_ops)
    return train_transform, eval_transform


def get_dataloaders(
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_augmentation: bool = False,
    val_size: int = VAL_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = SEED,
    data_dir: Union[str, Path] = DATA_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Tải FashionMNIST, chia Train/Val/Test, chuẩn hóa không rò rỉ dữ liệu và tạo DataLoader.

    Args:
        batch_size: Số lượng ảnh trong mỗi mini-batch.
        use_augmentation: Bật/tắt Data Augmentation cho tập Train.
        val_size: Số lượng ảnh tách ra làm tập Validation (mặc định 10,000).
        num_workers: Số tiến trình CPU tải dữ liệu song song (trên Colab thường dùng 2).
        seed: Hạt giống ngẫu nhiên cho chia tập và xáo trộn batch.
        data_dir: Thư mục lưu dữ liệu FashionMNIST (sẽ tự tạo và tự tải nếu chưa có).
        verbose: Nếu True, in thông tin tóm tắt về dữ liệu và thống kê chuẩn hóa.

    Returns:
        Dictionary chứa: `train_loader`, `val_loader`, `test_loader`, `train_dataset`,
        `val_dataset`, `test_dataset`, `mean`, `std`, `train_size`, `val_size`, `test_size`.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    # Bước 1: Tải (nếu chưa có) bộ dữ liệu Train gốc để lấy nhãn và mảng pixel
    raw_train = datasets.FashionMNIST(root=data_path, train=True, download=True)

    # Bước 2: Chia chỉ số Stratified Train / Validation cố định theo seed
    train_indices, val_indices = get_train_val_indices(
        raw_train.targets,
        val_size=val_size,
        seed=seed,
    )

    # Bước 3: Tự tính mean và std CHỈ trên đúng tập Train
    mean, std = compute_train_stats(raw_train, train_indices)

    # Bước 4: Tạo cặp transforms riêng biệt cho Train và Validation/Test
    train_transform, eval_transform = build_transforms(
        mean=mean,
        std=std,
        use_augmentation=use_augmentation,
    )

    # Bước 5: Tạo HAI đối tượng FashionMNIST riêng biệt cho Train và Val để tránh bẫy
    # của `random_split` (hai Subset dùng chung object sẽ bị dính luôn train_transform vào Val).
    train_base = datasets.FashionMNIST(
        root=data_path,
        train=True,
        download=False,
        transform=train_transform,
    )
    val_base = datasets.FashionMNIST(
        root=data_path,
        train=True,
        download=False,
        transform=eval_transform,
    )

    train_dataset = Subset(train_base, train_indices)
    val_dataset = Subset(val_base, val_indices)
    test_dataset = datasets.FashionMNIST(
        root=data_path,
        train=False,
        download=True,
        transform=eval_transform,
    )

    # Bước 6: Khởi tạo DataLoader (tự động bật pin_memory khi chạy trên GPU CUDA)
    pin_memory = torch.cuda.is_available()
    shuffle_generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=shuffle_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    if verbose:
        aug_status = "BẬT" if use_augmentation else "TẮT"
        print(
            f"Đã sẵn sàng dữ liệu FashionMNIST:\n"
            f"  - Train: {len(train_dataset):,} ảnh | Val: {len(val_dataset):,} ảnh | Test: {len(test_dataset):,} ảnh\n"
            f"  - Thống kê tự tính từ tập Train: mean = {mean:.4f}, std = {std:.4f}\n"
            f"  - batch_size = {batch_size} | Data Augmentation (Train) = {aug_status}"
        )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "mean": mean,
        "std": std,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }


def unnormalize_image(
    img_tensor: torch.Tensor,
    mean: float,
    std: float,
) -> torch.Tensor:
    """Đảo ngược phép chuẩn hóa Normalize để hiển thị ảnh đúng sắc độ bằng matplotlib.

    Args:
        img_tensor: Tensor ảnh đã chuẩn hóa (ví dụ shape `(1, 28, 28)` hoặc `(28, 28)`).
        mean: Giá trị trung bình đã dùng khi chuẩn hóa.
        std: Độ lệch chuẩn đã dùng khi chuẩn hóa.

    Returns:
        Tensor ảnh trên CPU đã khôi phục về thang `[0.0, 1.0]`.
    """
    img = img_tensor.detach().cpu().clone()
    img = img * std + mean
    return torch.clamp(img, 0.0, 1.0)

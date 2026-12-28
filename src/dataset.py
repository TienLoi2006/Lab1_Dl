"""Pipeline xử lý dữ liệu FashionMNIST: tải dữ liệu, chia Stratified Train/Val, tự tính mean/std, Transforms và DataLoader."""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    CLASS_NAMES,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
    TRANSFER_BATCH_SIZE,
    TRANSFER_IMAGE_SIZE,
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
    augmentation_mode: str = "flip_only",
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Khởi tạo hai bộ biến đổi ảnh riêng biệt cho tập Train và tập Validation/Test.

    Args:
        mean: Giá trị trung bình pixel của tập Train (thang `[0.0, 1.0]`).
        std: Độ lệch chuẩn pixel của tập Train (thang `[0.0, 1.0]`).
        use_augmentation: Nếu True, bật Data Augmentation cho tập Train.
        augmentation_mode: Chế độ augmentation khi bật:
            - `"flip_only"` (mặc định tối ưu cho MLP): chỉ lật ngang ngẫu nhiên vì MLP
              không bất biến dịch chuyển như CNN nên xoay/dịch có thể làm lệch vị trí pixel.
            - `"full"`: lật ngang kết hợp xoay/dịch nhẹ (`RandomAffine`).

    Returns:
        Cặp `(train_transform, eval_transform)`.

    Raises:
        ValueError: Nếu `augmentation_mode` không hợp lệ.
    """
    train_ops: List[Any] = []
    if use_augmentation:
        mode = augmentation_mode.lower().strip()
        if mode == "flip_only":
            train_ops.append(transforms.RandomHorizontalFlip(p=0.5))
        elif mode == "full":
            # Không dùng RandomVerticalFlip vì quần áo/giày dép không bị lộn ngược trong thực tế.
            train_ops.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
                ]
            )
        else:
            raise ValueError(
                f"Chế độ augmentation_mode='{augmentation_mode}' không hợp lệ. "
                "Vui lòng chọn: 'flip_only' hoặc 'full'."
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
    augmentation_mode: str = "flip_only",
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
        augmentation_mode: Chế độ augmentation (`"flip_only"` hoặc `"full"`).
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
        augmentation_mode=augmentation_mode,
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
        aug_status = f"BẬT ({augmentation_mode})" if use_augmentation else "TẮT"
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
    mean: Union[float, Sequence[float]],
    std: Union[float, Sequence[float]],
) -> torch.Tensor:
    """Đảo ngược phép chuẩn hóa Normalize để hiển thị ảnh đúng sắc độ bằng matplotlib.

    Hỗ trợ cả ảnh xám 1 kênh (`mean`, `std` dạng `float`) và ảnh 3 kênh RGB ImageNet
    (`mean`, `std` dạng danh sách/tuple 3 phần tử).

    Args:
        img_tensor: Tensor ảnh đã chuẩn hóa (ví dụ `(1, 28, 28)` hoặc `(3, 96, 96)`).
        mean: Giá trị trung bình đã dùng khi chuẩn hóa.
        std: Độ lệch chuẩn đã dùng khi chuẩn hóa.

    Returns:
        Tensor ảnh trên CPU đã khôi phục về thang `[0.0, 1.0]`.
    """
    img = img_tensor.detach().cpu().clone()
    if isinstance(mean, (list, tuple)) or isinstance(std, (list, tuple)):
        mean_t = torch.tensor(mean, dtype=img.dtype).view(-1, 1, 1)
        std_t = torch.tensor(std, dtype=img.dtype).view(-1, 1, 1)
        img = img * std_t + mean_t
    else:
        img = img * float(std) + float(mean)
    return torch.clamp(img, 0.0, 1.0)


def build_transfer_transforms(
    image_size: int = TRANSFER_IMAGE_SIZE,
    use_augmentation: bool = False,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Tạo bộ biến đổi ảnh dành riêng cho nhánh Transfer Learning (`ResNet18` ImageNet).

    Ảnh gốc FashionMNIST có dạng `1 x 28 x 28` (grayscale) nên cần:
    - `Resize((image_size, image_size))` (mặc định `96 x 96`) để phù hợp các tầng pooling của ResNet18.
    - `Grayscale(num_output_channels=3)` nhân bản 1 kênh xám thành 3 kênh RGB.
    - Chuẩn hóa theo thống kê ImageNet (`IMAGENET_MEAN`, `IMAGENET_STD`).

    Args:
        image_size: Kích thước cạnh ảnh đầu vào (mặc định 96).
        use_augmentation: Nếu True, bật augmentation nhẹ cho tập Train.

    Returns:
        Cặp `(train_transform, eval_transform)`.
    """
    train_ops: List[Any] = []
    if use_augmentation:
        train_ops.append(transforms.RandomHorizontalFlip(p=0.5))

    common_ops: List[Any] = [
        transforms.Resize((int(image_size), int(image_size))),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    train_transform = transforms.Compose(train_ops + common_ops)
    eval_transform = transforms.Compose(common_ops)
    return train_transform, eval_transform


def get_transfer_dataloaders(
    batch_size: int = TRANSFER_BATCH_SIZE,
    image_size: int = TRANSFER_IMAGE_SIZE,
    use_augmentation: bool = False,
    val_size: int = VAL_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = SEED,
    data_dir: Union[str, Path] = DATA_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Tạo DataLoader cho nhánh Transfer Learning, dùng CHUNG đúng chỉ số chia tập với MLP.

    Việc tái sử dụng `get_train_val_indices(..., seed=seed)` đảm bảo cả MLP và ResNet18
    đều huấn luyện & kiểm thử trên chính xác cùng 50,000 Train / 10,000 Val / 10,000 Test.

    Args:
        batch_size: Số lượng ảnh trong mỗi mini-batch (mặc định 128).
        image_size: Kích thước ảnh resize (mặc định 96 -> `3 x 96 x 96`).
        use_augmentation: Bật/tắt augmentation nhẹ cho tập Train.
        val_size: Số mẫu tập Validation (mặc định 10,000).
        num_workers: Số tiến trình CPU nạp dữ liệu song song.
        seed: Hạt giống ngẫu nhiên (khớp với nhánh MLP).
        data_dir: Thư mục lưu dữ liệu FashionMNIST.
        verbose: Nếu True, in tóm tắt thông tin DataLoader.

    Returns:
        Dictionary chứa `train_loader`, `val_loader`, `test_loader`, `train_dataset`,
        `val_dataset`, `test_dataset`, `mean`, `std`, `image_size`, `train_size`, `val_size`, `test_size`.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    raw_train = datasets.FashionMNIST(root=data_path, train=True, download=True)
    train_indices, val_indices = get_train_val_indices(
        raw_train.targets,
        val_size=val_size,
        seed=seed,
    )

    train_transform, eval_transform = build_transfer_transforms(
        image_size=image_size,
        use_augmentation=use_augmentation,
    )

    # Tách 2 object FashionMNIST riêng biệt cho Train và Val để tránh dính transform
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
        aug_status = "BẬT (HorizontalFlip)" if use_augmentation else "TẮT"
        print(
            f"Đã sẵn sàng dữ liệu Transfer Learning (FashionMNIST -> 3x{image_size}x{image_size}):\n"
            f"  - Train: {len(train_dataset):,} ảnh | Val: {len(val_dataset):,} ảnh | Test: {len(test_dataset):,} ảnh\n"
            f"  - Chuẩn hóa ImageNet: mean = {list(IMAGENET_MEAN)}, std = {list(IMAGENET_STD)}\n"
            f"  - batch_size = {batch_size} | Data Augmentation (Train) = {aug_status}"
        )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "image_size": int(image_size),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
    }


def _extract_raw_data_and_targets(dataset: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trích xuất tensor ảnh gốc `(N, H, W)` và nhãn `(N,)` từ `Subset` hoặc `FashionMNIST`."""
    if isinstance(dataset, Subset):
        indices = list(dataset.indices)
        raw_images = dataset.dataset.data[indices]
        raw_targets = dataset.dataset.targets[indices]
    else:
        raw_images = dataset.data
        raw_targets = dataset.targets

    if not isinstance(raw_images, torch.Tensor):
        raw_images = torch.as_tensor(raw_images)
    if not isinstance(raw_targets, torch.Tensor):
        raw_targets = torch.as_tensor(raw_targets)

    return raw_images.detach().cpu(), raw_targets.detach().cpu()


def audit_dataset_integrity(
    data_bundle: Dict[str, Any],
    class_names: Sequence[str] = CLASS_NAMES,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Kiểm định tính toàn vẹn dữ liệu ảnh và phân bố lớp trên cả 3 tập Train/Val/Test.

    Các tiêu chí kiểm tra gồm: khớp số lượng ảnh-nhãn, đồng nhất kích thước `(28, 28)`,
    giá trị `NaN`/`Inf` (missing/corrupted), ảnh đen hoàn toàn hoặc không có phương sai,
    dải giá trị pixel gốc `[0, 255]`, đầy đủ nhãn lớp `0..9` và độ cân bằng giữa các lớp.

    Args:
        data_bundle: Dictionary trả về từ `get_dataloaders(...)`.
        class_names: Danh sách tên 10 lớp trang phục.
        verbose: Nếu True, in báo cáo kiểm định chi tiết bằng Tiếng Việt.

    Returns:
        Dictionary chứa kết quả kiểm định từng tập (`train`, `val`, `test`),
        `class_names`, cờ tổng quát `is_clean` và `is_balanced`.
    """
    num_classes = len(class_names)
    expected_labels = list(range(num_classes))
    split_map = (
        ("train", data_bundle["train_dataset"]),
        ("val", data_bundle["val_dataset"]),
        ("test", data_bundle["test_dataset"]),
    )

    report: Dict[str, Any] = {
        "class_names": list(class_names),
    }
    all_clean = True
    all_balanced = True

    for split_name, ds in split_map:
        raw_images, raw_targets = _extract_raw_data_and_targets(ds)
        num_images = int(raw_images.shape[0])
        num_labels = int(raw_targets.shape[0])
        image_label_match = num_images == num_labels

        shape_consistent = (
            raw_images.ndim == 3
            and int(raw_images.shape[1]) == IMAGE_SIZE
            and int(raw_images.shape[2]) == IMAGE_SIZE
        )

        images_float = raw_images.to(torch.float32)
        targets_float = raw_targets.to(torch.float32)

        nan_pixels = int(torch.isnan(images_float).sum().item())
        inf_pixels = int(torch.isinf(images_float).sum().item())
        nan_labels = int((torch.isnan(targets_float) | torch.isinf(targets_float)).sum().item())

        flat_images = images_float.view(num_images, -1)
        blank_images = int((flat_images.sum(dim=1) == 0).sum().item())
        zero_var_images = int((flat_images.std(dim=1, unbiased=False) == 0).sum().item())

        pixel_min = float(images_float.min().item()) if num_images > 0 else float("nan")
        pixel_max = float(images_float.max().item()) if num_images > 0 else float("nan")

        targets_long = raw_targets.to(torch.int64)
        unique_labels = sorted(int(v) for v in torch.unique(targets_long).tolist())
        class_counts = [
            int((targets_long == cls_idx).sum().item()) for cls_idx in range(num_classes)
        ]

        min_count = min(class_counts) if class_counts else 0
        max_count = max(class_counts) if class_counts else 0
        imbalance_ratio = float(max_count / min_count) if min_count > 0 else float("inf")

        split_clean = (
            image_label_match
            and shape_consistent
            and nan_pixels == 0
            and inf_pixels == 0
            and nan_labels == 0
            and blank_images == 0
            and zero_var_images == 0
            and pixel_min >= 0.0
            and pixel_max <= 255.0
            and unique_labels == expected_labels
        )
        split_balanced = imbalance_ratio == 1.0

        all_clean = all_clean and split_clean
        all_balanced = all_balanced and split_balanced

        report[split_name] = {
            "num_images": num_images,
            "num_labels": num_labels,
            "image_label_match": image_label_match,
            "shape_consistent": shape_consistent,
            "nan_pixels": nan_pixels,
            "inf_pixels": inf_pixels,
            "nan_labels": nan_labels,
            "blank_images": blank_images,
            "zero_var_images": zero_var_images,
            "pixel_min": pixel_min,
            "pixel_max": pixel_max,
            "unique_labels": unique_labels,
            "class_counts": class_counts,
            "imbalance_ratio": imbalance_ratio,
        }

    report["is_clean"] = all_clean
    report["is_balanced"] = all_balanced

    if verbose:
        print("=" * 72)
        print("BÁO CÁO KIỂM ĐỊNH TÍNH TOÀN VẸN & PHÂN BỐ LỚP (EDA AUDIT)")
        print("=" * 72)
        for split_name in ("train", "val", "test"):
            info = report[split_name]
            ratio_str = (
                f"{info['imbalance_ratio']:.2f}"
                if np.isfinite(info["imbalance_ratio"])
                else "inf"
            )
            print(
                f"[{split_name.upper():5s}] Số ảnh: {info['num_images']:,} | "
                f"Khớp nhãn: {info['image_label_match']} | "
                f"Đúng shape {IMAGE_SIZE}x{IMAGE_SIZE}: {info['shape_consistent']}\n"
                f"        NaN pixel: {info['nan_pixels']} | Inf pixel: {info['inf_pixels']} | "
                f"NaN/Inf nhãn: {info['nan_labels']} | Ảnh trống: {info['blank_images']} | "
                f"Ảnh phương sai=0: {info['zero_var_images']}\n"
                f"        Dải pixel gốc: [{info['pixel_min']:.0f}, {info['pixel_max']:.0f}] | "
                f"Nhãn: {info['unique_labels']} | Tỉ lệ lệch lớp (max/min): {ratio_str}"
            )
        clean_msg = "ĐẠT (0 giá trị thiếu/lỗi, không có ảnh trống)" if all_clean else "CẢNH BÁO (phát hiện dữ liệu bất thường)"
        balance_msg = "CÂN BẰNG TUYỆT ĐỐI (tỉ lệ 1.00 ở cả 3 tập)" if all_balanced else "CÓ LỆCH LỚP"
        print("-" * 72)
        print(f"Kết luận toàn vẹn: {clean_msg}")
        print(f"Kết luận phân bố lớp: {balance_msg}")
        print("=" * 72)

    return report

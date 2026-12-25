"""Các hàm tiện ích dùng chung: cố định seed, chọn thiết bị, quản lý thư mục, JSON và đếm tham số."""

import json
import os
import random
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch
import torch.nn as nn

from src.config import CHECKPOINT_DIR, DATA_DIR, FIGURES_DIR, OUTPUT_DIR, SEED


def set_seed(seed: int = SEED) -> None:
    """Cố định random seed cho Python, NumPy và PyTorch để đảm bảo kết quả tái lập được.

    Args:
        seed: Giá trị hạt giống ngẫu nhiên (mặc định lấy từ `src.config.SEED`).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Cố định seed cho tất cả GPU CUDA (nếu có)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Thiết lập chế độ tất định cho cuDNN để giảm sai lệch giữa các lần chạy
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(verbose: bool = True) -> torch.device:
    """Tự động phát hiện và trả về thiết bị tính toán tối ưu (`cuda` hoặc `cpu`).

    Args:
        verbose: Nếu True, in ra thiết bị đang được sử dụng.

    Returns:
        Đối tượng `torch.device` tương ứng (`cuda` nếu có GPU, ngược lại `cpu`).
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"Đang sử dụng thiết bị: GPU ({gpu_name})")
    else:
        device = torch.device("cpu")
        if verbose:
            print("Đang sử dụng thiết bị: CPU")

    return device


def ensure_dirs() -> None:
    """Tạo sẵn các thư mục dữ liệu, checkpoint và kết quả nếu chưa tồn tại."""
    for directory in (DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_json(data: Any, filepath: Union[str, Path]) -> Path:
    """Lưu dữ liệu ra file JSON với định dạng dễ đọc (hỗ trợ đầy đủ tiếng Việt/Unicode).

    Args:
        data: Dữ liệu có thể tuần tự hóa sang JSON (dict, list, ...).
        filepath: Đường dẫn file đầu ra.

    Returns:
        Đối tượng `Path` trỏ tới file JSON đã lưu.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return path


def load_json(filepath: Union[str, Path]) -> Any:
    """Đọc và trả về dữ liệu từ một file JSON.

    Args:
        filepath: Đường dẫn tới file JSON cần đọc.

    Returns:
        Dữ liệu đã được phân tích cú pháp từ file JSON.
    """
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Đếm tổng số tham số của một mô hình PyTorch.

    Args:
        model: Mô hình kế thừa từ `nn.Module`.
        trainable_only: Nếu True, chỉ đếm các tham số có `requires_grad=True`.

    Returns:
        Tổng số tham số (kiểu số nguyên).
    """
    if trainable_only:
        return sum(param.numel() for param in model.parameters() if param.requires_grad)
    return sum(param.numel() for param in model.parameters())

"""Kiến trúc mạng nơ-ron đa tầng (MLP) linh hoạt cho bài toán phân loại FashionMNIST."""

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn

from src.config import DEFAULT_HIDDEN_DIMS, INPUT_DIM, NUM_CLASSES

SUPPORTED_ACTIVATIONS = ("relu", "leaky_relu", "gelu", "sigmoid", "tanh")


def get_activation(name: str) -> nn.Module:
    """Khởi tạo lớp hàm kích hoạt (activation) theo tên chuỗi.

    Args:
        name: Tên hàm kích hoạt (`"relu"`, `"leaky_relu"`, `"gelu"`, `"sigmoid"`, `"tanh"`).

    Returns:
        Lớp activation tương ứng của `torch.nn`.

    Raises:
        ValueError: Nếu tên hàm kích hoạt không được hỗ trợ.
    """
    key = name.lower().strip()
    if key == "relu":
        return nn.ReLU()
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    if key == "gelu":
        return nn.GELU()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "tanh":
        return nn.Tanh()

    raise ValueError(
        f"Hàm kích hoạt '{name}' không được hỗ trợ. "
        f"Vui lòng chọn một trong: {', '.join(SUPPORTED_ACTIVATIONS)}."
    )


class FashionMLP(nn.Module):
    """Mạng MLP có thể cấu hình độ sâu, độ rộng, hàm kích hoạt, Dropout và BatchNorm1d.

    Lớp này tự động lưu `self.config` (chỉ gồm kiểu nguyên thủy Python) để khi lưu
    checkpoint `.pth` có thể tái tạo lại chính xác kiến trúc khi nạp lại mô hình.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        num_classes: int = NUM_CLASSES,
        activation: str = "relu",
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ) -> None:
        """Khởi tạo mạng FashionMLP.

        Args:
            input_dim: Số đặc trưng đầu vào sau khi Flatten (mặc định 784 = 1 x 28 x 28).
            hidden_dims: Danh sách số nơ-ron cho từng tầng ẩn (có thể rỗng cho mô hình tuyến tính).
            num_classes: Số lớp đầu ra (mặc định 10 lớp trang phục).
            activation: Tên hàm kích hoạt đặt sau mỗi tầng ẩn.
            dropout: Tỉ lệ Dropout trong khoảng `[0.0, 1.0)` (0.0 nghĩa là tắt).
            use_batchnorm: Nếu True, thêm `nn.BatchNorm1d` sau mỗi lớp `nn.Linear` ở tầng ẩn.

        Raises:
            ValueError: Nếu tham số kích thước hoặc `dropout` không hợp lệ.
        """
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim phải > 0, nhận được {input_dim}.")
        if num_classes <= 0:
            raise ValueError(f"num_classes phải > 0, nhận được {num_classes}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout phải nằm trong [0.0, 1.0), nhận được {dropout}.")

        hidden_dims_list = [int(h) for h in hidden_dims]
        if any(h <= 0 for h in hidden_dims_list):
            raise ValueError(
                f"Mọi kích thước trong hidden_dims phải > 0, nhận được {hidden_dims_list}."
            )

        activation_key = activation.lower().strip()
        # Kiểm tra sớm tên hàm kích hoạt trước khi xây dựng mạng
        _ = get_activation(activation_key)

        # Lưu cấu hình bằng kiểu dữ liệu nguyên thủy Python để tương thích `weights_only=True`
        self.config: Dict[str, Any] = {
            "input_dim": int(input_dim),
            "hidden_dims": hidden_dims_list,
            "num_classes": int(num_classes),
            "activation": activation_key,
            "dropout": float(dropout),
            "use_batchnorm": bool(use_batchnorm),
        }

        layers: List[nn.Module] = [nn.Flatten()]
        prev_dim = int(input_dim)

        for hidden_dim in hidden_dims_list:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(get_activation(activation_key))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev_dim = hidden_dim

        # Lớp đầu ra trả về logits thô (KHÔNG dùng Softmax vì CrossEntropyLoss đã tích hợp sẵn)
        layers.append(nn.Linear(prev_dim, int(num_classes)))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi qua mạng MLP.

        Args:
            x: Tensor ảnh đầu vào shape `(N, 1, 28, 28)` (hoặc `(N, 784)`).

        Returns:
            Tensor logits đầu ra shape `(N, num_classes)`.
        """
        return self.network(x)

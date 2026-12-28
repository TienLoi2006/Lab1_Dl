"""Kiến trúc mô hình phân loại FashionMNIST: mạng thuần MLP (`FashionMLP`) và Transfer Learning (`ResNet18`)."""

from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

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

    model_type: str = "mlp"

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


class FashionTransferResNet18(nn.Module):
    """Mô hình Transfer Learning dùng backbone `ResNet18` (ImageNet) cho FashionMNIST.

    Hỗ trợ cả 2 chiến lược kinh điển:
    - Feature Extraction (`freeze_backbone=True`): đóng băng toàn bộ backbone, chỉ train lớp `fc`.
      Các lớp `BatchNorm2d` bên trong backbone được giữ cố định ở `eval()` để không làm lệch
      running stats pretrained của ImageNet.
    - Fine-Tuning (`freeze_backbone=False`): mở khóa toàn bộ mạng để tinh chỉnh với LR nhỏ.
    """

    model_type: str = "resnet18_transfer"

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.2,
        freeze_backbone: bool = True,
        unfreeze_layers: Optional[Sequence[str]] = None,
        pretrained: bool = True,
    ) -> None:
        """Khởi tạo mô hình Transfer Learning `ResNet18`.

        Args:
            num_classes: Số lớp đầu ra (mặc định 10).
            dropout: Tỉ lệ Dropout đặt trước lớp `Linear` đầu ra.
            freeze_backbone: Nếu True, đóng băng toàn bộ backbone (trừ `fc` và `unfreeze_layers`).
            unfreeze_layers: Danh sách tên tầng con của ResNet18 cần mở khóa (ví dụ `["layer3", "layer4"]`).
            pretrained: Nếu True, tải trọng số pretrained ImageNet mặc định.

        Raises:
            ValueError: Nếu tham số đầu vào không hợp lệ.
        """
        super().__init__()

        if num_classes <= 0:
            raise ValueError(f"num_classes phải > 0, nhận được {num_classes}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout phải nằm trong [0.0, 1.0), nhận được {dropout}.")

        unfreeze_list = [str(name).strip() for name in (unfreeze_layers or []) if str(name).strip()]
        self.freeze_backbone = bool(freeze_backbone)
        self.unfreeze_layers = unfreeze_list

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        if dropout > 0.0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, int(num_classes)),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, int(num_classes))

        if self.freeze_backbone:
            # Đóng băng toàn bộ backbone pretrained
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Luôn mở khóa phần đầu phân loại (fc)
            for param in self.backbone.fc.parameters():
                param.requires_grad = True
            # Mở khóa thêm các tầng được chỉ định (nếu có)
            for layer_name in self.unfreeze_layers:
                if not hasattr(self.backbone, layer_name):
                    raise ValueError(f"ResNet18 không có tầng '{layer_name}'.")
                for param in getattr(self.backbone, layer_name).parameters():
                    param.requires_grad = True
        else:
            # Fine-Tuning toàn mạng
            for param in self.backbone.parameters():
                param.requires_grad = True

        # Lưu cấu hình kiểu nguyên thủy Python để tương thích `weights_only=True`
        self.config: Dict[str, Any] = {
            "num_classes": int(num_classes),
            "dropout": float(dropout),
            "freeze_backbone": self.freeze_backbone,
            "unfreeze_layers": self.unfreeze_layers,
        }

    def train(self, mode: bool = True) -> "FashionTransferResNet18":
        """Giữ nguyên `BatchNorm2d` của backbone ở chế độ `eval()` khi đóng băng hoàn toàn."""
        super().train(mode)
        if mode and self.freeze_backbone and not self.unfreeze_layers:
            self.backbone.eval()
            self.backbone.fc.train(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi qua `ResNet18` và trả về logits thô `(N, num_classes)`."""
        return self.backbone(x)

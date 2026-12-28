"""Cấu hình mặc định và các hằng số dùng chung cho toàn bộ dự án FashionMNIST (MLP)."""

from pathlib import Path

# Đường dẫn gốc dự án được tính động từ vị trí file này
# giúp chạy ổn định trên cả máy cá nhân (Windows/Mac/Linux) lẫn Google Colab (git clone).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Thông số đặc tả của bộ dữ liệu FashionMNIST
# Lưu ý: KHÔNG hardcode MEAN và STD tại đây. Hai giá trị chuẩn hóa này sẽ được
# tự động tính từ tập Train (50,000 ảnh) ở Giai đoạn 3 (src/dataset.py) để tránh data leakage.
IMAGE_CHANNELS = 1
IMAGE_SIZE = 28
INPUT_DIM = IMAGE_CHANNELS * IMAGE_SIZE * IMAGE_SIZE  # 784 đặc trưng sau khi Flatten
NUM_CLASSES = 10

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Cấu hình tái lập kết quả và chia tập dữ liệu (từ 60,000 ảnh train gốc)
SEED = 42
TRAIN_SIZE = 50_000
VAL_SIZE = 10_000

# Hyperparameters mặc định cho mô hình Baseline MLP
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 15
DEFAULT_LR = 1e-3
DEFAULT_HIDDEN_DIMS = [256, 128]
DEFAULT_NUM_WORKERS = 2

# Cấu hình dành riêng cho nhánh mở rộng Transfer Learning (ResNet18 pretrained trên ImageNet)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRANSFER_IMAGE_SIZE = 96
TRANSFER_BATCH_SIZE = 128

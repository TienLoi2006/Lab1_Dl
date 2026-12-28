"""Quản lý và chạy chuỗi 6 thí nghiệm MLP (5 thí nghiệm kiểm soát + 1 cấu hình MLP tối ưu) trên FashionMNIST."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import torch
import torch.nn as nn

from src.config import (
    CHECKPOINT_DIR,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_NUM_WORKERS,
    INPUT_DIM,
    NUM_CLASSES,
    OUTPUT_DIR,
    SEED,
    TRANSFER_BATCH_SIZE,
    TRANSFER_IMAGE_SIZE,
)
from src.dataset import get_dataloaders, get_transfer_dataloaders
from src.engine import create_optimizer, fit
from src.models import FashionMLP, FashionTransferResNet18
from src.utils import count_parameters, ensure_dirs, get_device, save_json, set_seed


def get_default_experiments(
    epochs: int = DEFAULT_EPOCHS,
    optimized_epochs: int = 35,
) -> List[Dict[str, Any]]:
    """Trả về danh sách 6 cấu hình thí nghiệm MLP chuẩn để so sánh có kiểm soát.

    - 5 thí nghiệm đầu (`exp1`..`exp5`) dùng chung `epochs` (mặc định 15) để cô lập
      và phân tích từng yếu tố: Optimizer, Activation, độ sâu/rộng và Regularization.
    - Thí nghiệm thứ 6 (`exp6_optimized_mlp`) áp dụng đầy đủ 5 đòn bẩy tối ưu thuần MLP
      (mạng rộng hơn, `LeakyReLU`, `BatchNorm1d`, `Dropout(0.25)`, `AdamW`, `Label Smoothing`,
      `CosineAnnealingLR`, `RandomHorizontalFlip`, `batch_size=128`) trong `optimized_epochs`.

    Args:
        epochs: Số epoch huấn luyện cho 5 thí nghiệm đối chứng (`exp1`..`exp5`).
        optimized_epochs: Số epoch huấn luyện cho cấu hình tối ưu (`exp6_optimized_mlp`).

    Returns:
        Danh sách gồm 6 dictionary cấu hình thí nghiệm.
    """
    return [
        {
            "name": "exp1_baseline_sgd",
            "description": "Baseline MLP 2 tầng ẩn với SGD + Momentum",
            "hidden_dims": [256, 128],
            "activation": "relu",
            "dropout": 0.0,
            "use_batchnorm": False,
            "optimizer": "sgd",
            "lr": 0.01,
            "momentum": 0.9,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "scheduler": None,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": epochs,
            "use_augmentation": False,
            "augmentation_mode": "flip_only",
        },
        {
            "name": "exp2_adam_baseline",
            "description": "So sánh SGD vs Adam (giữ nguyên kiến trúc MLP 2 tầng ẩn)",
            "hidden_dims": [256, 128],
            "activation": "relu",
            "dropout": 0.0,
            "use_batchnorm": False,
            "optimizer": "adam",
            "lr": 1e-3,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "scheduler": None,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": epochs,
            "use_augmentation": False,
            "augmentation_mode": "flip_only",
        },
        {
            "name": "exp3_sigmoid_compare",
            "description": "So sánh hàm kích hoạt ReLU vs Sigmoid trên cùng kiến trúc",
            "hidden_dims": [256, 128],
            "activation": "sigmoid",
            "dropout": 0.0,
            "use_batchnorm": False,
            "optimizer": "adam",
            "lr": 1e-3,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "scheduler": None,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": epochs,
            "use_augmentation": False,
            "augmentation_mode": "flip_only",
        },
        {
            "name": "exp4_deeper_wider",
            "description": "Tăng độ sâu & độ rộng (3 tầng ẩn) để quan sát hiện tượng Overfitting",
            "hidden_dims": [512, 256, 128],
            "activation": "relu",
            "dropout": 0.0,
            "use_batchnorm": False,
            "optimizer": "adam",
            "lr": 1e-3,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "scheduler": None,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": epochs,
            "use_augmentation": False,
            "augmentation_mode": "flip_only",
        },
        {
            "name": "exp5_regularized_mlp",
            "description": "MLP 3 tầng ẩn kèm BatchNorm1d + Dropout + Weight Decay + ReduceLROnPlateau",
            "hidden_dims": [512, 256, 128],
            "activation": "relu",
            "dropout": 0.3,
            "use_batchnorm": True,
            "optimizer": "adam",
            "lr": 1e-3,
            "momentum": 0.0,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "scheduler": "plateau",
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": epochs,
            "use_augmentation": False,
            "augmentation_mode": "flip_only",
        },
        {
            "name": "exp6_optimized_mlp",
            "description": (
                "MLP tối ưu: 3 tầng rộng (768→384→192), LeakyReLU, BN, Dropout(0.25), "
                "AdamW, CosineLR, Label Smoothing & HorizontalFlip (35 epochs)"
            ),
            "hidden_dims": [768, 384, 192],
            "activation": "leaky_relu",
            "dropout": 0.25,
            "use_batchnorm": True,
            "optimizer": "adamw",
            "lr": 1e-3,
            "momentum": 0.0,
            "weight_decay": 1e-4,
            "label_smoothing": 0.05,
            "scheduler": "cosine",
            "batch_size": 128,
            "epochs": optimized_epochs,
            "use_augmentation": True,
            "augmentation_mode": "flip_only",
        },
    ]


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: Optional[str],
    epochs: int,
) -> Optional[Any]:
    """Khởi tạo bộ điều chỉnh tốc độ học (LR Scheduler) theo tên chuỗi.

    Args:
        optimizer: Bộ tối ưu hóa đang sử dụng.
        scheduler_name: `"plateau"`, `"step"`, `"cosine"`, hoặc `None` nếu không dùng.
        epochs: Tổng số epoch huấn luyện (dùng để cấu hình `StepLR`/`CosineAnnealingLR`).

    Returns:
        Đối tượng LR Scheduler hoặc `None`.

    Raises:
        ValueError: Nếu tên scheduler không được hỗ trợ.
    """
    if scheduler_name is None or str(scheduler_name).strip() == "":
        return None

    key = str(scheduler_name).lower().strip()
    if key == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
        )
    if key == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, epochs // 3),
            gamma=0.5,
        )
    if key == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=1e-5,
        )

    raise ValueError(
        f"Scheduler '{scheduler_name}' không được hỗ trợ. "
        "Vui lòng chọn: plateau, step, cosine hoặc None."
    )


def run_single_experiment(
    exp_config: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: Union[str, Path] = CHECKPOINT_DIR,
    data_dir: Union[str, Path] = DATA_DIR,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = SEED,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Chạy độc lập một thí nghiệm MLP từ bước nạp dữ liệu đến lưu Best Checkpoint.

    Hàm tự cố định `set_seed(seed)` trước mỗi lần chạy để đảm bảo phép so sánh
    giữa các thí nghiệm là hoàn toàn công bằng và tái lập được.

    Args:
        exp_config: Dictionary mô tả cấu hình của thí nghiệm.
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).
        checkpoint_dir: Thư mục lưu file `.pth`.
        data_dir: Thư mục dữ liệu FashionMNIST.
        num_workers: Số tiến trình CPU nạp dữ liệu song song.
        seed: Hạt giống ngẫu nhiên.
        verbose: Nếu True, in tiến trình huấn luyện từng epoch.

    Returns:
        Dictionary JSON-safe chứa cấu hình, metadata và lịch sử huấn luyện của thí nghiệm.
    """
    exp_name = exp_config["name"]
    description = exp_config.get("description", "")

    set_seed(seed)

    if verbose:
        print("\n" + "=" * 72)
        print(f"Bắt đầu thí nghiệm: {exp_name}")
        if description:
            print(f"Mô tả: {description}")
        print("=" * 72)

    aug_enabled = bool(exp_config.get("use_augmentation", False))
    aug_mode = exp_config.get("augmentation_mode", "flip_only")
    batch_size = int(exp_config.get("batch_size", DEFAULT_BATCH_SIZE))
    label_smoothing = float(exp_config.get("label_smoothing", 0.0))

    data = get_dataloaders(
        batch_size=batch_size,
        use_augmentation=aug_enabled,
        augmentation_mode=aug_mode,
        num_workers=num_workers,
        seed=seed,
        data_dir=data_dir,
        verbose=False,
    )

    model = FashionMLP(
        input_dim=INPUT_DIM,
        hidden_dims=exp_config["hidden_dims"],
        num_classes=NUM_CLASSES,
        activation=exp_config.get("activation", "relu"),
        dropout=exp_config.get("dropout", 0.0),
        use_batchnorm=exp_config.get("use_batchnorm", False),
    ).to(device)

    num_params = count_parameters(model)
    # Tách riêng loss huấn luyện (có thể bật label_smoothing) và loss đánh giá (chuẩn 0.0)
    # để Validation Loss của tất cả thí nghiệm so sánh công bằng trên cùng 1 thang đo.
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(
        model=model,
        optimizer_name=exp_config.get("optimizer", "adam"),
        lr=exp_config.get("lr", 1e-3),
        weight_decay=exp_config.get("weight_decay", 0.0),
        momentum=exp_config.get("momentum", 0.9),
    )
    epochs = int(exp_config.get("epochs", DEFAULT_EPOCHS))
    scheduler = create_scheduler(
        optimizer=optimizer,
        scheduler_name=exp_config.get("scheduler", None),
        epochs=epochs,
    )

    if verbose:
        aug_label = f"BẬT ({aug_mode})" if aug_enabled else "TẮT"
        print(
            f"Kiến trúc: {exp_config['hidden_dims']} | Activation: {exp_config.get('activation', 'relu')} | "
            f"BatchNorm: {exp_config.get('use_batchnorm', False)} | Dropout: {exp_config.get('dropout', 0.0)} | "
            f"Tham số: {num_params:,}\n"
            f"Batch Size: {batch_size} | Label Smoothing: {label_smoothing} | Augmentation: {aug_label}"
        )

    checkpoint_path = Path(checkpoint_dir) / f"{exp_name}.pth"
    fit_result = fit(
        model=model,
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        criterion=train_criterion,
        eval_criterion=eval_criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        scheduler=scheduler,
        checkpoint_path=checkpoint_path,
        mean=data["mean"],
        std=data["std"],
        extra_info={"exp_name": exp_name, "description": description},
        restore_best_weights=True,
        verbose=verbose,
    )

    return {
        "name": exp_name,
        "description": description,
        "config": dict(exp_config),
        "num_params": int(num_params),
        "mean": float(data["mean"]),
        "std": float(data["std"]),
        "best_val_acc": float(fit_result["best_val_acc"]),
        "best_val_loss": float(fit_result["best_val_loss"]),
        "best_epoch": int(fit_result["best_epoch"]),
        "total_time_sec": float(fit_result["total_time_sec"]),
        "checkpoint_path": fit_result["checkpoint_path"],
        "history": fit_result["history"],
    }


def run_experiment_suite(
    experiments: Optional[List[Dict[str, Any]]] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: Union[str, Path] = CHECKPOINT_DIR,
    data_dir: Union[str, Path] = DATA_DIR,
    save_path: Union[str, Path] = OUTPUT_DIR / "experiment_results.json",
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = SEED,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Chạy tuần tự toàn bộ chuỗi thí nghiệm MLP, chọn mô hình tốt nhất theo Validation Accuracy.

    Tập Test tuyệt đối KHÔNG được chạm tới trong hàm này để giữ đánh giá cuối cùng khách quan.

    Args:
        experiments: Danh sách cấu hình thí nghiệm (mặc định dùng 5 thí nghiệm chuẩn).
        device: Thiết bị tính toán (nếu None sẽ tự phát hiện GPU/CPU).
        checkpoint_dir: Thư mục lưu checkpoint `.pth` cho từng thí nghiệm.
        data_dir: Thư mục dữ liệu FashionMNIST.
        save_path: Đường dẫn file JSON lưu tổng hợp kết quả.
        num_workers: Số tiến trình CPU nạp dữ liệu song song.
        seed: Hạt giống ngẫu nhiên.
        verbose: Nếu True, in tiến trình chi tiết.

    Returns:
        Dictionary chứa `best_experiment_name`, `best_checkpoint_path`, `best_val_acc`
        và danh sách `experiments`.
    """
    ensure_dirs()
    exp_list = experiments if experiments is not None else get_default_experiments()
    target_device = device if device is not None else get_device(verbose=verbose)

    results_list: List[Dict[str, Any]] = []
    best_result: Optional[Dict[str, Any]] = None

    for exp_config in exp_list:
        res = run_single_experiment(
            exp_config=exp_config,
            device=target_device,
            checkpoint_dir=checkpoint_dir,
            data_dir=data_dir,
            num_workers=num_workers,
            seed=seed,
            verbose=verbose,
        )
        results_list.append(res)

        if best_result is None or res["best_val_acc"] > best_result["best_val_acc"]:
            best_result = res

    suite_results: Dict[str, Any] = {
        "best_experiment_name": best_result["name"] if best_result else None,
        "best_checkpoint_path": best_result["checkpoint_path"] if best_result else None,
        "best_val_acc": best_result["best_val_acc"] if best_result else 0.0,
        "experiments": results_list,
    }

    if save_path is not None:
        json_path = save_json(suite_results, save_path)
        if verbose:
            print(f"\nĐã lưu tổng hợp kết quả thí nghiệm tại: {json_path}")

    if verbose and best_result is not None:
        print(
            f"Mô hình tốt nhất (dựa trên Validation Accuracy): "
            f"{best_result['name']} — {best_result['best_val_acc'] * 100:.2f}% "
            f"(epoch {best_result['best_epoch']})"
        )

    return suite_results


def build_summary_table(suite_results: Dict[str, Any]) -> pd.DataFrame:
    """Tổng hợp kết quả các thí nghiệm thành bảng `pandas.DataFrame` dễ đọc cho báo cáo.

    Args:
        suite_results: Dictionary trả về từ `run_experiment_suite(...)` hoặc đọc từ JSON.

    Returns:
        DataFrame giữ đúng thứ tự tiến triển thí nghiệm 1 → N.
    """
    rows: List[Dict[str, Any]] = []
    for res in suite_results.get("experiments", []):
        cfg = res["config"]
        reg_parts: List[str] = []
        if cfg.get("use_batchnorm", False):
            reg_parts.append("BatchNorm1d")
        if cfg.get("dropout", 0.0) > 0:
            reg_parts.append(f"Dropout({cfg['dropout']})")
        if cfg.get("weight_decay", 0.0) > 0:
            reg_parts.append(f"WD({cfg['weight_decay']})")
        if cfg.get("label_smoothing", 0.0) > 0:
            reg_parts.append(f"LS({cfg['label_smoothing']})")
        if cfg.get("scheduler"):
            reg_parts.append(f"Sched({cfg['scheduler']})")
        if cfg.get("use_augmentation", False):
            aug_tag = "Flip" if cfg.get("augmentation_mode", "flip_only") == "flip_only" else "Aug"
            reg_parts.append(aug_tag)

        rows.append(
            {
                "Thí nghiệm": res["name"],
                "Kiến trúc": "→".join(str(h) for h in cfg["hidden_dims"]),
                "Activation": cfg.get("activation", "relu"),
                "Regularization": ", ".join(reg_parts) if reg_parts else "Không",
                "Optimizer": cfg.get("optimizer", "adam").upper(),
                "LR": cfg.get("lr", 1e-3),
                "Tham số": f"{res['num_params']:,}",
                "Best Epoch": f"{res['best_epoch']}/{cfg['epochs']}",
                "Best Val Loss": round(res["best_val_loss"], 4),
                "Best Val Acc (%)": round(res["best_val_acc"] * 100, 2),
                "Thời gian (s)": round(res["total_time_sec"], 2),
            }
        )

    return pd.DataFrame(rows)


def get_transfer_experiments(
    image_size: int = TRANSFER_IMAGE_SIZE,
    frozen_epochs: int = 6,
    finetune_epochs: int = 8,
) -> List[Dict[str, Any]]:
    """Trả về 2 cấu hình Transfer Learning chuẩn dùng backbone `ResNet18` (ảnh `96x96`).

    - `tl1_resnet18_frozen`: Feature Extraction (đóng băng backbone, chỉ train lớp `fc`).
    - `tl2_resnet18_finetune`: Fine-Tuning toàn mạng với learning rate nhỏ (`1e-4`).

    Args:
        image_size: Kích thước ảnh resize đầu vào (mặc định 96).
        frozen_epochs: Số epoch cho chiến lược đóng băng backbone.
        finetune_epochs: Số epoch cho chiến lược fine-tuning.

    Returns:
        Danh sách gồm 2 dictionary cấu hình thí nghiệm Transfer Learning.
    """
    return [
        {
            "name": "tl1_resnet18_frozen",
            "description": "Transfer Learning ResNet18 — Feature Extraction (đóng băng backbone, chỉ train FC)",
            "backbone": "resnet18",
            "freeze_backbone": True,
            "unfreeze_layers": [],
            "dropout": 0.2,
            "optimizer": "adam",
            "lr": 1e-3,
            "momentum": 0.0,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "scheduler": "cosine",
            "batch_size": TRANSFER_BATCH_SIZE,
            "epochs": int(frozen_epochs),
            "image_size": int(image_size),
            "use_augmentation": False,
        },
        {
            "name": "tl2_resnet18_finetune",
            "description": "Transfer Learning ResNet18 — Fine-Tuning toàn mạng (LR nhỏ + CosineLR + HorizontalFlip)",
            "backbone": "resnet18",
            "freeze_backbone": False,
            "unfreeze_layers": [],
            "dropout": 0.2,
            "optimizer": "adamw",
            "lr": 1e-4,
            "momentum": 0.0,
            "weight_decay": 1e-4,
            "label_smoothing": 0.05,
            "scheduler": "cosine",
            "batch_size": TRANSFER_BATCH_SIZE,
            "epochs": int(finetune_epochs),
            "image_size": int(image_size),
            "use_augmentation": True,
        },
    ]


def run_single_transfer_experiment(
    exp_config: Dict[str, Any],
    device: torch.device,
    checkpoint_dir: Union[str, Path] = CHECKPOINT_DIR,
    data_dir: Union[str, Path] = DATA_DIR,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = SEED,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Chạy độc lập một thí nghiệm Transfer Learning (`ResNet18`) và lưu Best Checkpoint.

    Args:
        exp_config: Dictionary cấu hình thí nghiệm từ `get_transfer_experiments(...)`.
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).
        checkpoint_dir: Thư mục lưu checkpoint `.pth`.
        data_dir: Thư mục lưu dữ liệu FashionMNIST.
        num_workers: Số tiến trình CPU nạp dữ liệu song song.
        seed: Hạt giống ngẫu nhiên (khớp với nhánh MLP).
        verbose: Nếu True, in tiến trình huấn luyện.

    Returns:
        Dictionary JSON-safe chứa cấu hình, số tham số (tổng & train), metadata và lịch sử huấn luyện.
    """
    exp_name = exp_config["name"]
    description = exp_config.get("description", "")
    image_size = int(exp_config.get("image_size", TRANSFER_IMAGE_SIZE))
    batch_size = int(exp_config.get("batch_size", TRANSFER_BATCH_SIZE))
    label_smoothing = float(exp_config.get("label_smoothing", 0.0))
    use_aug = bool(exp_config.get("use_augmentation", False))

    set_seed(seed)

    if verbose:
        print("\n" + "=" * 72)
        print(f"Bắt đầu thí nghiệm Transfer Learning: {exp_name}")
        if description:
            print(f"Mô tả: {description}")
        print("=" * 72)

    data = get_transfer_dataloaders(
        batch_size=batch_size,
        image_size=image_size,
        use_augmentation=use_aug,
        num_workers=num_workers,
        seed=seed,
        data_dir=data_dir,
        verbose=False,
    )

    model = FashionTransferResNet18(
        num_classes=NUM_CLASSES,
        dropout=float(exp_config.get("dropout", 0.2)),
        freeze_backbone=bool(exp_config.get("freeze_backbone", True)),
        unfreeze_layers=exp_config.get("unfreeze_layers", []),
        pretrained=True,
    ).to(device)

    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(
        model=model,
        optimizer_name=exp_config.get("optimizer", "adam"),
        lr=float(exp_config.get("lr", 1e-3)),
        weight_decay=float(exp_config.get("weight_decay", 1e-4)),
        momentum=float(exp_config.get("momentum", 0.9)),
    )
    epochs = int(exp_config.get("epochs", 6))
    scheduler = create_scheduler(
        optimizer=optimizer,
        scheduler_name=exp_config.get("scheduler", "cosine"),
        epochs=epochs,
    )

    if verbose:
        strategy = "Frozen Backbone" if exp_config.get("freeze_backbone", True) else "Fine-Tuning"
        print(
            f"Backbone: ResNet18 ({strategy}) | Ảnh: 3x{image_size}x{image_size} | "
            f"Tổng tham số: {total_params:,} | Trainable: {trainable_params:,}\n"
            f"Batch Size: {batch_size} | Label Smoothing: {label_smoothing} | "
            f"Augmentation: {'BẬT (Flip)' if use_aug else 'TẮT'}"
        )

    checkpoint_path = Path(checkpoint_dir) / f"{exp_name}.pth"
    fit_result = fit(
        model=model,
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        criterion=train_criterion,
        eval_criterion=eval_criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        scheduler=scheduler,
        checkpoint_path=checkpoint_path,
        mean=data["mean"],
        std=data["std"],
        extra_info={"exp_name": exp_name, "description": description, "image_size": image_size},
        restore_best_weights=True,
        verbose=verbose,
    )

    return {
        "name": exp_name,
        "description": description,
        "config": dict(exp_config),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "mean": list(data["mean"]),
        "std": list(data["std"]),
        "best_val_acc": float(fit_result["best_val_acc"]),
        "best_val_loss": float(fit_result["best_val_loss"]),
        "best_epoch": int(fit_result["best_epoch"]),
        "total_time_sec": float(fit_result["total_time_sec"]),
        "checkpoint_path": fit_result["checkpoint_path"],
        "history": fit_result["history"],
    }


def run_transfer_suite(
    experiments: Optional[List[Dict[str, Any]]] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: Union[str, Path] = CHECKPOINT_DIR,
    data_dir: Union[str, Path] = DATA_DIR,
    save_path: Union[str, Path] = OUTPUT_DIR / "transfer_results.json",
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = SEED,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Chạy tuần tự 2 thí nghiệm Transfer Learning (`ResNet18`) và lưu log riêng.

    Không ghi đè kết quả hay checkpoint của nhánh MLP (`experiment_results.json`).

    Args:
        experiments: Danh sách cấu hình (mặc định dùng `get_transfer_experiments()`).
        device: Thiết bị tính toán (`cuda` hoặc `cpu`).
        checkpoint_dir: Thư mục lưu checkpoint `.pth`.
        data_dir: Thư mục lưu dữ liệu FashionMNIST.
        save_path: Đường dẫn file JSON kết quả Transfer Learning.
        num_workers: Số tiến trình CPU nạp dữ liệu song song.
        seed: Hạt giống ngẫu nhiên.
        verbose: Nếu True, in tiến trình chi tiết.

    Returns:
        Dictionary chứa `best_experiment_name`, `best_checkpoint_path`, `best_val_acc`
        và danh sách `experiments`.
    """
    ensure_dirs()
    exp_list = experiments if experiments is not None else get_transfer_experiments()
    target_device = device if device is not None else get_device(verbose=verbose)

    results_list: List[Dict[str, Any]] = []
    best_result: Optional[Dict[str, Any]] = None

    for exp_config in exp_list:
        res = run_single_transfer_experiment(
            exp_config=exp_config,
            device=target_device,
            checkpoint_dir=checkpoint_dir,
            data_dir=data_dir,
            num_workers=num_workers,
            seed=seed,
            verbose=verbose,
        )
        results_list.append(res)

        if best_result is None or res["best_val_acc"] > best_result["best_val_acc"]:
            best_result = res

    transfer_results: Dict[str, Any] = {
        "best_experiment_name": best_result["name"] if best_result else None,
        "best_checkpoint_path": best_result["checkpoint_path"] if best_result else None,
        "best_val_acc": best_result["best_val_acc"] if best_result else 0.0,
        "experiments": results_list,
    }

    if save_path is not None:
        json_path = save_json(transfer_results, save_path)
        if verbose:
            print(f"\nĐã lưu tổng hợp kết quả Transfer Learning tại: {json_path}")

    if verbose and best_result is not None:
        print(
            f"Mô hình Transfer Learning tốt nhất (Validation Accuracy): "
            f"{best_result['name']} — {best_result['best_val_acc'] * 100:.2f}% "
            f"(epoch {best_result['best_epoch']})"
        )

    return transfer_results


def build_transfer_summary_table(transfer_results: Dict[str, Any]) -> pd.DataFrame:
    """Tổng hợp kết quả các thí nghiệm Transfer Learning thành bảng `pandas.DataFrame`."""
    rows: List[Dict[str, Any]] = []
    for res in transfer_results.get("experiments", []):
        cfg = res["config"]
        strategy = "Frozen Backbone" if cfg.get("freeze_backbone", True) else "Fine-Tuning"
        img_sz = cfg.get("image_size", TRANSFER_IMAGE_SIZE)
        rows.append(
            {
                "Thí nghiệm": res["name"],
                "Backbone": cfg.get("backbone", "resnet18").upper(),
                "Chiến lược": strategy,
                "Ảnh": f"3x{img_sz}x{img_sz}",
                "Optimizer": cfg.get("optimizer", "adam").upper(),
                "LR": cfg.get("lr", 1e-3),
                "Tổng tham số": f"{res['total_params']:,}",
                "Tham số train": f"{res['trainable_params']:,}",
                "Best Epoch": f"{res['best_epoch']}/{cfg['epochs']}",
                "Best Val Loss": round(res["best_val_loss"], 4),
                "Best Val Acc (%)": round(res["best_val_acc"] * 100, 2),
                "Thời gian (s)": round(res["total_time_sec"], 2),
            }
        )

    return pd.DataFrame(rows)

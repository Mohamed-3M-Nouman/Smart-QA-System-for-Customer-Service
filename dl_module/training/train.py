from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

try:
    from dl_module.models.factory import create_model
    from dl_module.training.losses import FocalLoss
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from dl_module.models.factory import create_model
    from dl_module.training.losses import FocalLoss

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


def default_output_dir() -> str:
    """Return Colab checkpoint directory when /content exists, else local checkpoints."""
    return (
        "/content/checkpoints"
        if os.path.exists("/content")
        else os.path.join("dl_module", "checkpoints")
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train emotion recognition model.")
    parser.add_argument(
        "--arch",
        type=str,
        default="custom_cnn",
        choices=[
            "custom_cnn",
            "efficientnet_b0",
            "convnext_tiny",
            "hsemotion_b0",
            "hsemotion_b2",
        ],
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Total number of training epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="Learning rate for single-stage training (custom_cnn or non-pretrained).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (defaults to 32 on CUDA, 8 on CPU).",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help=(
            "Use pretrained backbone weights when supported "
            "(e.g. efficientnet_b0, convnext_tiny, hsemotion_b0, hsemotion_b2)."
        ),
    )
    parser.add_argument(
        "--pretrained-weights",
        type=str,
        default=None,
        help="Path to external face-pretrained checkpoint (e.g. HSEmotion .pt file) for fine-tuning.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=(
            "Dataset root directory containing train/ and val/ (or test/). "
            "Defaults to /content/dataset/fer2013_3classes with local fallbacks."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=default_output_dir(),
        help="Directory to save the best emotion_model.pth checkpoint.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Square input image resolution.",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Convert images to 3-channel grayscale (default: False for RGB datasets like RAF-DB).",
    )
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=5,
        help=(
            "Stage-1 epochs with frozen backbone when using --pretrained or "
            "--pretrained-weights (e.g. efficientnet_b0, convnext_tiny, hsemotion_b0, hsemotion_b2)."
        ),
    )
    parser.add_argument(
        "--unfreeze-blocks",
        type=int,
        default=-1,
        help="Final backbone blocks to unfreeze during Stage-2 fine-tuning (<= 0 unfreezes full backbone).",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-4,
        help="Learning rate for Stage-2 fine-tuning.",
    )
    parser.add_argument(
        "--weight-mode",
        type=str,
        default="sqrt",
        choices=["sqrt", "inverse", "none"],
        help="Class weighting strategy: 'sqrt' (1/sqrt(count)), 'inverse' (1/count), or 'none'.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="ce",
        choices=["ce", "focal"],
        help="Training loss function: 'ce' (CrossEntropyLoss) or 'focal' (FocalLoss).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Label smoothing factor for CrossEntropyLoss in [0.0, 1.0).",
    )
    return parser.parse_args(argv)


def _find_split_dirs(root: str) -> Optional[tuple[str, str]]:
    """Return (train_dir, val_dir) under `root` if train/ and (val/ or test/) exist."""
    train_dir = os.path.join(root, "train")
    if not os.path.isdir(train_dir):
        return None
    for split_name in ("val", "test"):
        val_dir = os.path.join(root, split_name)
        if os.path.isdir(val_dir):
            return train_dir, val_dir
    return None


def resolve_dataset_dirs(data_dir: Optional[str] = None) -> tuple[str, str]:
    """Resolve train and validation split directories."""
    if data_dir is not None:
        resolved = _find_split_dirs(data_dir)
        if resolved is None:
            raise FileNotFoundError(
                f"Expected 'train/' and 'val/' (or 'test/') subdirectories inside --data-dir: {data_dir}"
            )
        return resolved

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        "/content/dataset/fer2013_3classes",
        "/content/dataset",
        "fer2013_3classes",
        "../fer2013_3classes",
        "../../fer2013_3classes",
        str(repo_root / "fer2013_3classes"),
    ]
    for candidate in candidates:
        resolved = _find_split_dirs(candidate)
        if resolved is not None:
            return resolved

    raise FileNotFoundError(
        "Could not locate dataset directories (checked: "
        + ", ".join(candidates)
        + "). Pass --data-dir explicitly."
    )


def build_transforms(
    img_size: int = 224,
    grayscale: bool = False,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training (with webcam-realistic augmentation) and validation (clean) transform pipelines."""
    train_steps: list[object] = [
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
    ]
    val_steps: list[object] = [
        transforms.Resize((img_size, img_size)),
    ]

    if grayscale:
        train_steps.append(transforms.Grayscale(num_output_channels=3))
        val_steps.append(transforms.Grayscale(num_output_channels=3))

    common_tail = [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    train_steps.extend(common_tail)
    train_steps.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    val_steps.extend(common_tail)

    return transforms.Compose(train_steps), transforms.Compose(val_steps)


def compute_class_weights(
    targets: Sequence[int],
    num_classes: int,
    mode: str = "sqrt",
) -> Optional[torch.Tensor]:
    """Compute class weights ('sqrt', 'inverse', or 'none') normalized to have mean 1.0."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in ("sqrt", "inverse", "none"):
        raise ValueError(
            f"Unsupported weight mode '{mode}'. Expected 'sqrt', 'inverse', or 'none'."
        )
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")
    if len(targets) == 0:
        raise ValueError("Cannot compute class weights from an empty target sequence.")

    target_tensor = torch.as_tensor(targets, dtype=torch.long)
    if target_tensor.ndim != 1:
        raise ValueError(
            f"targets must be a 1D sequence of class indices, got shape {tuple(target_tensor.shape)}."
        )
    if (target_tensor < 0).any():
        raise ValueError("Target indices must be non-negative.")
    counts = torch.bincount(target_tensor, minlength=num_classes).float()
    if counts.numel() != num_classes:
        raise ValueError(
            f"Target indices exceed num_classes={num_classes} (got {counts.numel()} bins)."
        )
    if (counts == 0).any():
        raise ValueError(
            f"All classes must have at least one sample; got class counts={counts.tolist()}."
        )

    if normalized_mode == "none":
        return None
    if normalized_mode == "sqrt":
        raw_weights = 1.0 / torch.sqrt(counts)
    else:
        raw_weights = 1.0 / counts

    weights = raw_weights / raw_weights.mean()
    return weights


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
) -> dict[str, object]:
    """Compute accuracy, Macro-F1, per-class F1, and confusion matrix using NumPy only."""
    true_arr = np.asarray(y_true, dtype=np.int64)
    pred_arr = np.asarray(y_pred, dtype=np.int64)

    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {true_arr.shape} vs {pred_arr.shape}."
        )
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")

    if true_arr.size == 0:
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class_f1": [0.0] * num_classes,
            "confusion_matrix": cm,
        }

    if np.any((true_arr < 0) | (true_arr >= num_classes)):
        raise ValueError(
            f"y_true contains class indices outside [0, {num_classes - 1}]."
        )
    if np.any((pred_arr < 0) | (pred_arr >= num_classes)):
        raise ValueError(
            f"y_pred contains class indices outside [0, {num_classes - 1}]."
        )

    indices = true_arr * num_classes + pred_arr
    cm = np.bincount(indices, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    per_class_f1 = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)

    total = float(cm.sum())
    accuracy = float(tp.sum() / total) if total > 0.0 else 0.0
    macro_f1 = float(per_class_f1.mean())

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": [float(v) for v in per_class_f1],
        "confusion_matrix": cm,
    }


def format_confusion_matrix(cm: np.ndarray, class_names: Sequence[str]) -> str:
    """Format a confusion matrix as a clean aligned text table."""
    header_label = "True \\ Pred"
    col_width = max(
        len(header_label),
        max((len(name) for name in class_names), default=4),
        max((len(str(int(v))) for v in cm.flatten()), default=1),
    ) + 2

    header = f"{header_label:<{col_width}}" + "".join(
        f"{name:>{col_width}}" for name in class_names
    )
    divider = "-" * len(header)
    rows = [header, divider]
    for row_idx, name in enumerate(class_names):
        row_cells = "".join(
            f"{int(cm[row_idx, col_idx]):>{col_width}}"
            for col_idx in range(len(class_names))
        )
        rows.append(f"{name:<{col_width}}{row_cells}")
    return "\n".join(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}.")
    if args.img_size <= 0:
        raise ValueError(f"--img-size must be positive, got {args.img_size}.")
    if args.freeze_epochs < 0:
        raise ValueError(f"--freeze-epochs must be non-negative, got {args.freeze_epochs}.")
    if not math.isfinite(args.label_smoothing) or not (0.0 <= args.label_smoothing < 1.0):
        raise ValueError(
            f"--label-smoothing must be in [0.0, 1.0), got {args.label_smoothing}."
        )
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}.")
    if (
        not math.isfinite(args.lr)
        or args.lr <= 0
        or not math.isfinite(args.finetune_lr)
        or args.finetune_lr <= 0
    ):
        raise ValueError("Learning rates (--lr, --finetune-lr) must be finite and positive.")
    if args.arch == "custom_cnn" and args.img_size != 224:
        raise ValueError(
            f"custom_cnn requires --img-size 224 due to fixed MLP input dimensions, got {args.img_size}."
        )
    if args.pretrained_weights is not None and not os.path.isfile(args.pretrained_weights):
        raise FileNotFoundError(
            f"Face-pretrained weights file not found: {args.pretrained_weights}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[Training] Using compute device: {device} (AMP enabled: {use_amp})")

    train_transforms, val_transforms = build_transforms(
        img_size=args.img_size,
        grayscale=args.grayscale,
    )

    train_dir, val_dir = resolve_dataset_dirs(args.data_dir)
    print(f"[Training] Train dataset path: {train_dir}")
    print(f"[Training] Validation dataset path: {val_dir}")

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transforms)

    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            f"Train classes {train_dataset.classes} do not match validation classes {val_dataset.classes}."
        )

    class_names = list(train_dataset.classes)
    num_classes = len(class_names)

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (32 if device.type == "cuda" else 8)
    )
    num_workers = 2 if (device.type == "cuda" and os.name != "nt") else 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    class_weights = compute_class_weights(
        train_dataset.targets,
        num_classes=num_classes,
        mode=args.weight_mode,
    )
    if class_weights is not None:
        weights_summary = ", ".join(
            f"{name}={weight:.3f}" for name, weight in zip(class_names, class_weights.tolist())
        )
    else:
        weights_summary = "none (unweighted)"

    print(f"[Training] Classes ({num_classes}): {class_names}")
    print(f"[Training] Class weights ({args.weight_mode}, mean=1.0): {weights_summary}")
    print(
        f"[Training] Training samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}"
    )
    print(
        f"[Training] Architecture: {args.arch} (pretrained={args.pretrained}) | "
        f"Image size: {args.img_size} | Grayscale: {args.grayscale} | Batch size: {batch_size}"
    )

    use_builtin_pretrained = bool(args.pretrained and args.pretrained_weights is None)
    model = create_model(
        args.arch,
        num_classes=num_classes,
        pretrained=use_builtin_pretrained,
    )
    if args.pretrained_weights is not None:
        loader_fn = getattr(model, "load_face_pretrained_weights", None)
        if not callable(loader_fn):
            raise ValueError(
                f"--pretrained-weights is not supported for architecture '{args.arch}'."
            )
        matched, total = loader_fn(args.pretrained_weights)
        print(
            f"[Training] Loaded face-pretrained weights from {args.pretrained_weights} "
            f"({matched}/{total} backbone keys matched)."
        )
    model = model.to(device)

    weight_tensor = class_weights.to(device) if class_weights is not None else None
    if args.loss == "ce":
        criterion: nn.Module = nn.CrossEntropyLoss(
            weight=weight_tensor,
            label_smoothing=args.label_smoothing,
        ).to(device)
        print(f"[Training] Loss: CrossEntropyLoss (label_smoothing={args.label_smoothing})")
    else:
        criterion = FocalLoss(alpha=1.0, gamma=2.0, weight=weight_tensor).to(device)
        print("[Training] Loss: FocalLoss (alpha=1.0, gamma=2.0)")

    num_epochs = args.epochs
    supports_two_stage = callable(getattr(model, "freeze_backbone", None)) and callable(
        getattr(model, "unfreeze_backbone", None)
    )
    use_two_stage = bool(
        (args.pretrained or args.pretrained_weights is not None) and supports_two_stage
    )
    freeze_epochs = min(args.freeze_epochs, num_epochs) if use_two_stage else 0
    unfreeze_desc = (
        "entire backbone"
        if args.unfreeze_blocks <= 0
        else f"last {args.unfreeze_blocks} backbone blocks"
    )

    if use_two_stage and freeze_epochs > 0:
        print(
            f"[Training] Stage 1 (Epochs 1-{freeze_epochs}): "
            "Freezing backbone, training classifier head (AdamW lr=1e-3)."
        )
        model.freeze_backbone()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer: optim.Optimizer = optim.AdamW(
            trainable_params, lr=1e-3, weight_decay=1e-4
        )
        scheduler: Optional[optim.lr_scheduler.LRScheduler] = None
    elif use_two_stage:
        print(
            f"[Training] Stage 2 (Epochs 1-{num_epochs}): "
            f"Unfreezing {unfreeze_desc} "
            f"(AdamW lr={args.finetune_lr}, CosineAnnealingLR)."
        )
        model.unfreeze_backbone(last_n_blocks=args.unfreeze_blocks)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(
            trainable_params, lr=args.finetune_lr, weight_decay=1e-4
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, num_epochs)
        )
    else:
        print(
            f"[Training] Single-stage training (Epochs 1-{num_epochs}): "
            f"AdamW lr={args.lr}, CosineAnnealingLR."
        )
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, num_epochs)
        )

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, "emotion_model.pth")

    best_val_f1: float = -1.0
    best_val_acc: float = 0.0
    best_epoch: int = 0
    best_metrics: Optional[dict[str, object]] = None

    for epoch in range(num_epochs):
        if use_two_stage and freeze_epochs > 0 and epoch == freeze_epochs:
            remaining_epochs = num_epochs - freeze_epochs
            print(
                f"\n[Training] Transitioning to Stage 2 (Epochs {epoch + 1}-{num_epochs}): "
                f"Unfreezing {unfreeze_desc} "
                f"(AdamW lr={args.finetune_lr}, CosineAnnealingLR T_max={remaining_epochs})."
            )
            model.unfreeze_backbone(last_n_blocks=args.unfreeze_blocks)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = optim.AdamW(
                trainable_params, lr=args.finetune_lr, weight_decay=1e-4
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, remaining_epochs)
            )
            scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        optimizer_stepped = False

        progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}] Train")
        for images, labels in progress_bar:
            images = images.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if not use_amp or scaler.get_scale() >= scale_before:
                optimizer_stepped = True

            running_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        if scheduler is not None and optimizer_stepped:
            scheduler.step()

        train_loss = running_loss / max(1, len(train_loader))

        # --- Validation Phase ---
        model.eval()
        val_loss_sum = 0.0
        all_targets: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=use_amp)
                labels = labels.to(device, non_blocking=use_amp)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss_sum += loss.item()
                preds = torch.argmax(outputs, dim=1)
                all_targets.append(labels.cpu().numpy())
                all_preds.append(preds.cpu().numpy())

        y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
        y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)

        val_loss = val_loss_sum / max(1, len(val_loader))
        metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
        val_acc = float(metrics["accuracy"])
        val_f1 = float(metrics["macro_f1"])

        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_metrics = metrics

            checkpoint_payload = {
                "model_state_dict": model.state_dict(),
                "arch": str(args.arch),
                "class_names": list(class_names),
                "img_size": int(args.img_size),
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
                "grayscale": bool(args.grayscale),
                "best_val_f1": float(best_val_f1),
                "best_val_acc": float(best_val_acc),
            }
            torch.save(checkpoint_payload, save_path)

        saved_tag = " *saved*" if improved else ""
        print(
            f"Epoch [{epoch + 1:02d}/{num_epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"Val Macro-F1: {val_f1:.4f}{saved_tag}"
        )

    print("\n" + "=" * 60)
    print(f"[Training] Best Epoch: {best_epoch}/{num_epochs}")
    print(f"[Training] Best Val Accuracy: {best_val_acc * 100:.2f}%")
    print(f"[Training] Best Val Macro-F1: {best_val_f1:.4f}")
    if best_metrics is not None:
        per_class_f1: list[float] = best_metrics["per_class_f1"]  # type: ignore[assignment]
        print("[Training] Per-Class F1:")
        for name, score in zip(class_names, per_class_f1):
            print(f"  - {name}: {score:.4f}")
        cm: np.ndarray = best_metrics["confusion_matrix"]  # type: ignore[assignment]
        print("\n[Training] Confusion Matrix:")
        print(format_confusion_matrix(cm, class_names))
    print("=" * 60)
    if best_metrics is not None:
        print(f"[Training] Best checkpoint saved to: {save_path}")
    else:
        print("[Training] Warning: No checkpoint was saved (no valid validation F1 improvement).")


if __name__ == "__main__":
    main()

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

try:
    from model import CustomEmotionCNN
except ImportError:
    from dl_module.core.model import CustomEmotionCNN

# Hardware device configuration (Google Colab T4 GPU / Local CUDA fallback)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance and noisy labels in classification tasks.
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    Down-weights well-classified (easy) examples and focuses learning on hard, ambiguous examples.
    """
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * ((1.0 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def main():
    print(f"[Training] Using compute device: {device}")

    # Data transformations
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Dataset paths: Tailored for Google Colab Linux environment
    train_dir = "/content/dataset/train"
    val_dir = "/content/dataset/test"

    # Fallback to local paths if running outside Colab
    if not os.path.exists(train_dir):
        local_candidates = [
            "fer2013_3classes/train",
            "../fer2013_3classes/train",
            r"C:\Users\anew3\Desktop\Projects\Smart QA System for Customer Service\fer2013_3classes\train"
        ]
        for candidate in local_candidates:
            if os.path.exists(candidate):
                train_dir = candidate
                val_dir = candidate.replace("train", "test")
                break

    print(f"[Training] Train dataset path: {train_dir}")
    print(f"[Training] Validation dataset path: {val_dir}")

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transforms)

    batch_size = 32 if torch.cuda.is_available() else 8
    num_workers = 2 if torch.cuda.is_available() else 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    print(f"[Training] Classes ({len(train_dataset.classes)}): {train_dataset.classes}")
    print(f"[Training] Training samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}")
    print(f"[Training] Batch size: {batch_size}")

    # Model initialization
    model = CustomEmotionCNN(num_classes=3).to(device)

    # Loss criterion & Optimizer configured to prevent mode collapse & sharpen decision boundaries
    criterion = FocalLoss(alpha=1.0, gamma=2.0)
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.0001,           # Lower learning rate to prevent gradient instability
        weight_decay=1e-4    # L2 regularization to prevent majority class mode collapse
    )

    num_epochs = 15
    scaler = GradScaler()

    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Train")
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            with autocast():
                output = model(images)
                loss = criterion(output, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss = running_loss / len(train_loader)

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        correct_predictions = 0
        total_predictions = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                with autocast():
                    output = model(images)
                    loss = criterion(output, labels)

                val_loss += loss.item()

                _, predicted = torch.max(output.data, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()

        val_accuracy = 100.0 * correct_predictions / total_predictions
        val_loss = val_loss / len(val_loader)

        print(
            f"Epoch [{epoch+1:02d}/{num_epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

    # --- Save Trained Weights ---
    # In Colab, save directly to /content/checkpoints/
    checkpoint_dir = "/content/checkpoints" if os.path.exists("/content") else "../checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_path = os.path.join(checkpoint_dir, "emotion_model.pth")

    torch.save(model.state_dict(), save_path)
    print(f"\n[Training] Training complete! Model weights successfully saved to: {save_path}")


if __name__ == "__main__":
    main()
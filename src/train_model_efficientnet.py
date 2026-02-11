import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from src.data_loader import get_dataloaders
from src.models.model_efficientnet import DeepfakeEfficientNet


def main():
    # ================= DEVICE =================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    torch.backends.cudnn.benchmark = True

    # ================= DATA =================
    train_loader = get_dataloaders(batch_size=32)

    # ================= MODEL =================
    model = DeepfakeEfficientNet().to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    # ================= AMP =================
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    epochs = 3

    # ================= TRAIN LOOP =================
    for epoch in range(epochs):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.float().unsqueeze(1).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()

            # 🔒 Transformer stability
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            preds = (torch.sigmoid(out) > 0.5)
            correct += (preds == y.bool()).sum().item()
            total += y.size(0)

        acc = 100 * correct / total
        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Loss: {loss_sum:.4f} | "
            f"Accuracy: {acc:.2f}%"
        )

    torch.save(model.state_dict(), "efficientnet_model.pth")
    print("✅ EfficientNet + Attention + Transformer model saved")


if __name__ == "__main__":
    main()

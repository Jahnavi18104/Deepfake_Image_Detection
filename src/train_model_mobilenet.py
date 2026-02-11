import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from src.data_loader import get_dataloaders
from src.models.model_mobilenet import DeepfakeMobileNet


def main():
    # ================= DEVICE =================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ================= DATA =================
    train_loader = get_dataloaders(batch_size=32)

    # ================= MODEL =================
    model = DeepfakeMobileNet().to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # ================= AMP =================
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    epochs = 3

    # ================= TRAIN LOOP =================
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.float().unsqueeze(1).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # 🔥 MIXED PRECISION
            with autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            preds = (torch.sigmoid(out) > 0.5)
            correct += (preds == y.bool()).sum().item()
            total += y.size(0)

        acc = 100.0 * correct / total
        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Loss: {loss_sum:.4f} | "
            f"Accuracy: {acc:.2f}%"
        )

    # ================= SAVE =================
    torch.save(model.state_dict(), "mobilenet_amp_model.pth")
    print("✅ MobileNet model saved as mobilenet_amp_model.pth")


if __name__ == "__main__":
    main()

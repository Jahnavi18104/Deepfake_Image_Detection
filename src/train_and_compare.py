import torch
import torch.nn as nn
import json
import gc

from torch.amp import GradScaler, autocast
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.data_loader import get_dataloaders


def train_and_evaluate(model, model_name, epochs=3, lr=1e-4):
    print(f"\n🚀 Training {model_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # ================= DATA =================
    loaders = get_dataloaders(batch_size=32)

    # 🔥 FIX: handle single or multiple dataloaders
    if isinstance(loaders, (list, tuple)):
        train_loader = loaders[0]
        val_loader = loaders[1] if len(loaders) > 1 else loaders[0]
    else:
        train_loader = loaders
        val_loader = loaders

    # ================= OPTIM =================
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    # ================= TRAIN =================
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.float().unsqueeze(1).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

        print(
            f"{model_name} | Epoch {epoch+1}/{epochs} | "
            f"Loss: {epoch_loss:.4f}"
        )

    # ================= EVALUATE =================
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            out = model(x)

            preds = (torch.sigmoid(out) > 0.5).cpu().numpy()
            y_pred.extend(preds.flatten())
            y_true.extend(y.numpy())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\n📊 {model_name} RESULTS")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    # ================= SAVE =================
    metrics = {
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1
    }

    with open(f"results_{model_name}.json", "w") as f:
        json.dump(metrics, f, indent=4)

    torch.save(model.state_dict(), f"{model_name}.pth")
    print(f"✅ {model_name} saved successfully")

    # ================= CLEAN GPU =================
    del model
    torch.cuda.empty_cache()
    gc.collect()

    return metrics

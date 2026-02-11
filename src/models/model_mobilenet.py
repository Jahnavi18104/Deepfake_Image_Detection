import torch
import torch.nn as nn
from torchvision import models

# ================= ATTENTION =================
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.att(x)


# ================= TRANSFORMER =================
class TransformerBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=4,
                batch_first=True
            ),
            num_layers=1
        )

    def forward(self, x):
        return self.encoder(x.unsqueeze(1)).squeeze(1)


# ================= MODEL =================
class DeepfakeMobileNet(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.mobilenet_v2(weights="DEFAULT")
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.att = AttentionBlock(1280)
        self.trans = TransformerBlock(1280)
        self.fc = nn.Linear(1280, 1)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.att(x)
        x = x.view(x.size(0), -1)
        x = self.trans(x)
        return self.fc(x)

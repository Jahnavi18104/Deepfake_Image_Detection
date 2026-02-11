import torch
import torch.nn as nn
from torchvision import models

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


class TransformerBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, nhead=8, batch_first=True),
            num_layers=1
        )

    def forward(self, x):
        return self.encoder(x.unsqueeze(1)).squeeze(1)


class DeepfakeResNet(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.resnet50(weights="DEFAULT")
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.att = AttentionBlock(2048)
        self.trans = TransformerBlock(2048)
        self.fc = nn.Linear(2048, 1)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.att(x)
        x = x.view(x.size(0), -1)
        x = self.trans(x)
        return self.fc(x)

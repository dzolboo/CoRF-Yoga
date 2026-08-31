import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

# =========================================================================
# 1. RGB ENCODER (ResNet18)
# =========================================================================
class RGBEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet18(weights=weights)
        
        self.backbone = nn.Sequential(*list(m.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.output_dim = 512

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        return x.flatten(1)

# =========================================================================
# 2. MOTION ENCODER (TCN)
# =========================================================================

class MotionEncoder(nn.Module):
    def __init__(self, input_channels=192, use_dropout=False):
        super().__init__()
        drop = 0.4 if use_dropout else 0.0

        self.tcn = nn.Sequential(
            # Layer 1
            nn.Conv1d(input_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(drop),

            # Layer 2
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(drop),

            # Layer 3
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(drop),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.output_dim = 512

    def forward(self, x):
        x = self.tcn(x)
        x = self.gap(x)
        return x.flatten(1)

# =========================================================================
# 3. SHARED PROJECTION HEAD
# =========================================================================

class ProjectionHead(nn.Module):
    def __init__(self, d_in, d_mid=256, d_out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_mid, bias=False),
            nn.BatchNorm1d(d_mid),
            nn.ReLU(inplace=True),
            nn.Linear(d_mid, d_mid, bias=False),
            nn.BatchNorm1d(d_mid),
            nn.ReLU(inplace=True),
            nn.Linear(d_mid, d_out, bias=False),
            nn.BatchNorm1d(d_out, affine=False),
        )

    def forward(self, x):
        return self.net(x)  
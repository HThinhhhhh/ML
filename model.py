from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np


nclasses = 43  # GTSRB has 43 classes


class SELayer(nn.Module):
    """
    Squeeze-and-Excitation Layer: Mô hình hóa sự phụ thuộc giữa các kênh,
    giúp mạng chú ý vào các đặc trưng hình thái quan trọng.
    (Hu et al., 2018)
    """
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channel // reduction, 1), channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ModernResidualConvBlock(nn.Module):
    """
    Thay thế các lớp Conv→ReLU→MaxPool thuần túy bằng Residual Block
    có chứa SE-Net và Batch Normalization.
    Stride=2 thay thế MaxPool để giảm kích thước spatial.
    """
    def __init__(self, in_channels, out_channels, stride=2):
        super(ModernResidualConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SELayer(out_channels)

        # Shortcut connection để khớp kích thước khi stride != 1 hoặc channels thay đổi
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)          # Channel Attention
        out += self.shortcut(x)     # Residual Connection
        out = self.relu(out)
        return out


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        # ---- ModernResidualConvBlocks (thay thế Plain CNN + LCN) ----
        # Block 1: 3 → 200 channels, stride=2: 48×48 → 24×24
        self.block1 = ModernResidualConvBlock(3, 200, stride=2)
        # Block 2: 200 → 250 channels, stride=2: 24×24 → 12×12
        self.block2 = ModernResidualConvBlock(200, 250, stride=2)
        # Block 3: 250 → 350 channels, stride=2: 12×12 → 6×6
        self.block3 = ModernResidualConvBlock(250, 350, stride=2)

        # FC: 350 * 6 * 6 = 12600
        self.FC1 = nn.Linear(12600, 400)
        self.FC2 = nn.Linear(400, nclasses)

        # ---- Spatial Transformer Networks (giữ nguyên, Identity Init) ----
        # ST-1: áp dụng trên ảnh gốc 3 @ 48×48
        self.st1 = nn.Sequential(
            nn.MaxPool2d(2, stride=2, ceil_mode=True),
            nn.Conv2d(3, 250, kernel_size=5, stride=1, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True),
            nn.Conv2d(250, 250, kernel_size=5, stride=1, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )
        self.FC1_ = nn.Sequential(
            nn.Linear(9000, 250),
            nn.ReLU(True),
            nn.Linear(250, 6)
        )

        # ST-2: áp dụng sau block1 (200 @ 24×24)
        self.st2 = nn.Sequential(
            nn.MaxPool2d(2, stride=2, ceil_mode=False),
            nn.Conv2d(200, 150, kernel_size=5, stride=1, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, ceil_mode=False),
            nn.Conv2d(150, 200, kernel_size=5, stride=1, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, ceil_mode=False)
        )
        self.FC2_ = nn.Sequential(
            nn.Linear(800, 300),
            nn.ReLU(True),
            nn.Linear(300, 6)
        )

        # ST-3: áp dụng sau block2 (250 @ 12×12)
        self.st3 = nn.Sequential(
            nn.MaxPool2d(2, stride=2, ceil_mode=False),
            nn.Conv2d(250, 150, kernel_size=5, stride=1, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, ceil_mode=False),
            nn.Conv2d(150, 200, kernel_size=5, stride=1, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, ceil_mode=False)
        )
        self.FC3_ = nn.Sequential(
            nn.Linear(200, 300),
            nn.ReLU(True),
            nn.Linear(300, 6)
        )

        # ---- Identity Initialization cho tất cả STN ----
        self.FC1_[2].weight.data.zero_()
        self.FC1_[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        self.FC2_[2].weight.data.zero_()
        self.FC2_[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        self.FC3_[2].weight.data.zero_()
        self.FC3_[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        # ---- ST-1: Biến đổi ảnh đầu vào (3 @ 48×48) ----
        h1 = self.st1(x)
        h1 = h1.view(-1, 9000)
        h1 = self.FC1_(h1)
        theta1 = h1.view(-1, 2, 3)
        grid1 = F.affine_grid(theta1, x.size(), align_corners=False)
        x = F.grid_sample(x, grid1, align_corners=False)

        # ---- Block 1: Residual+SE (3→200, 48×48→24×24) ----
        x = self.block1(x)

        # ---- ST-2: Biến đổi sau block1 (200 @ 24×24) ----
        h2 = self.st2(x)
        h2 = h2.view(-1, 800)
        h2 = self.FC2_(h2)
        theta2 = h2.view(-1, 2, 3)
        grid2 = F.affine_grid(theta2, x.size(), align_corners=False)
        x = F.grid_sample(x, grid2, align_corners=False)

        # ---- Block 2: Residual+SE (200→250, 24×24→12×12) ----
        x = self.block2(x)

        # ---- ST-3: Biến đổi sau block2 (250 @ 12×12) ----
        h3 = self.st3(x)
        h3 = h3.view(-1, 200)
        h3 = self.FC3_(h3)
        theta3 = h3.view(-1, 2, 3)
        grid3 = F.affine_grid(theta3, x.size(), align_corners=False)
        x = F.grid_sample(x, grid3, align_corners=False)

        # ---- Block 3: Residual+SE (250→350, 12×12→6×6) ----
        x = self.block3(x)

        # ---- Fully Connected Layers ----
        # 350 * 6 * 6 = 12600
        y = x.view(-1, 12600)
        y = F.relu(self.FC1(y))
        # Trả về raw logits (không log_softmax) để dùng với FocalLoss
        return self.FC2(y)

"""
1D-2D JCNN (Joint Convolutional Neural Network) — 轴承故障诊断
16层结构: 1×Conv1D + AdaptiveAvgPool1d + 4×(Conv2D+BN+ReLU+MaxPool) + Flatten + 2×Dense
输入: (B, 1200) 一维振动信号 → 输出: (B, num_classes) logits
"""
import torch
import torch.nn as nn


class OneDTwoDJCNN(nn.Module):
    def __init__(self, num_classes=10, signal_length=1200, dropout=0.5):
        super().__init__()
        self.signal_length = signal_length

        # Layer 1: Conv1D — 1D→2D 桥梁
        self.conv1d_1 = nn.Conv1d(
            in_channels=1, out_channels=64,
            kernel_size=64, stride=8
        )
        self.pool1d = nn.AdaptiveAvgPool1d(64)

        # Block 1: Conv2D + BN + ReLU + MaxPool
        self.conv2d_1 = nn.Conv2d(1, 16, kernel_size=5, stride=1, padding=2)
        self.bn_1 = nn.BatchNorm2d(16)
        self.pool_1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2
        self.conv2d_2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn_2 = nn.BatchNorm2d(32)
        self.pool_2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3
        self.conv2d_3 = nn.Conv2d(32, 128, kernel_size=3, stride=1, padding=1)
        self.bn_3 = nn.BatchNorm2d(128)
        self.pool_3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 4
        self.conv2d_4 = nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.bn_4 = nn.BatchNorm2d(64)
        self.pool_4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Flatten → 4×4×64 = 1024
        self.dropout = nn.Dropout(dropout)
        self.fc_1 = nn.Linear(1024, 100)
        self.fc_2 = nn.Linear(100, num_classes)

    def forward(self, x, return_features=False):
        # Layer 1: Conv1D
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv1d_1(x)
        x = self.pool1d(x)
        x = x.view(-1, 1, 64, 64)

        # Block 1
        x = torch.relu(self.conv2d_1(x))
        x = self.bn_1(x)
        x = self.pool_1(x)

        # Block 2
        x = torch.relu(self.conv2d_2(x))
        x = self.bn_2(x)
        x = self.pool_2(x)

        # Block 3
        x = torch.relu(self.conv2d_3(x))
        x = self.bn_3(x)
        x = self.pool_3(x)

        # Block 4
        x = torch.relu(self.conv2d_4(x))
        x = self.bn_4(x)
        x = self.pool_4(x)

        # Flatten
        x = x.view(x.size(0), -1)
        x = self.dropout(x)

        # Dense 1
        features = torch.relu(self.fc_1(x))

        # Dense 2
        logits = self.fc_2(features)

        if return_features:
            return logits, features
        return logits

    def extract_layer_outputs(self, x):
        """
        返回每一层的输出，用于 t-SNE 逐层可视化。
        返回顺序: (raw, conv1d_out, conv2d_1_out, conv2d_2_out,
                     conv2d_3_out, conv2d_4_out, fc_out)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        raw = x.view(x.size(0), -1)

        # (b) 1-D 卷积层输出
        c1 = self.conv1d_1(x)
        c1 = self.pool1d(c1)

        # (c) 2-D 卷积层第一层输出
        c2_in = c1.view(-1, 1, 64, 64)
        c2_1 = torch.relu(self.conv2d_1(c2_in))
        c2_1 = self.bn_1(c2_1)
        c2_1 = self.pool_1(c2_1)

        # (d) 2-D 卷积层第二层输出
        c2_2 = torch.relu(self.conv2d_2(c2_1))
        c2_2 = self.bn_2(c2_2)
        c2_2 = self.pool_2(c2_2)

        # (e) 2-D 卷积层第三层输出
        c2_3 = torch.relu(self.conv2d_3(c2_2))
        c2_3 = self.bn_3(c2_3)
        c2_3 = self.pool_3(c2_3)

        # (f) 2-D 卷积层第四层输出
        c2_4 = torch.relu(self.conv2d_4(c2_3))
        c2_4 = self.bn_4(c2_4)
        c2_4 = self.pool_4(c2_4)

        # Flatten + Dense layers
        flat = c2_4.view(c2_4.size(0), -1)
        flat = self.dropout(flat)
        feat = torch.relu(self.fc_1(flat))
        out = self.fc_2(feat)

        return raw, c1, c2_1, c2_2, c2_3, c2_4, out

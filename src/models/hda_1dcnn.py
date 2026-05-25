# src/models/hda_1dcnn.py
import torch
import torch.nn as nn

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size,
                                   padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.pointwise(self.depthwise(x))))

class DomainProjector(nn.Module):
    def __init__(self, input_dim, shared_dim=64):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.GELU()
        )

    def forward(self, x):
        return self.projection(x)

class HTL_UAV_IDS(nn.Module):
    def __init__(self, input_dim, shared_dim=64, num_classes=2):
        super().__init__()
        self.input_dim = input_dim
        self.shared_dim = shared_dim
        self.num_classes = num_classes

        self.projector = DomainProjector(input_dim, shared_dim)
        self.backbone = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            DepthwiseSeparableConv1d(16, 32, 3, padding=1),
            nn.MaxPool1d(2),
            DepthwiseSeparableConv1d(32, 64, 3, padding=1),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        projected_x = self.projector(x)          # (B, shared_dim)
        cnn_input = projected_x.unsqueeze(1)     # (B, 1, shared_dim)
        features = self.backbone(cnn_input)      # (B, 64, 1)
        features = features.squeeze(-1)          # (B, 64)
        return self.classifier(features)

    def freeze_backbone_for_finetuning(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def replace_classifier(self, new_num_classes):
        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, new_num_classes)
        )
        self.num_classes = new_num_classes


# ===== 消融变体子类（用于 train_ablations.py 和 evaluate_all.py 中严格匹配） =====
class HTL_noProj(HTL_UAV_IDS):
    """移除投影层，直接使用原始特征"""
    def __init__(self, input_dim, shared_dim=64, num_classes=2):
        super().__init__(input_dim, shared_dim, num_classes)
        self.projector = nn.Identity()

class HTL_stdConv(HTL_UAV_IDS):
    """用标准卷积替代深度可分离卷积"""
    def __init__(self, input_dim, shared_dim=64, num_classes=2):
        super().__init__(input_dim, shared_dim, num_classes)
        self.backbone = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

class HTL_UAV_IDS_V2(HTL_UAV_IDS):
    """增强版：深度投影层 + 残差连接 + 更强的分类头"""
    def __init__(self, input_dim, shared_dim=64, num_classes=2):
        super().__init__(input_dim, shared_dim, num_classes)
        # 加深投影层：input_dim → 128 → shared_dim
        self.projector = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.GELU(),
        )
        # 增强分类头：增加一层并加 Dropout
        self.classifier = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
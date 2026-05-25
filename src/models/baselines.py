# ===== src/models/baselines.py =====
import torch
import torch.nn as nn

class VanillaMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class Standard1DCNN(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)          # (B, D) -> (B, 1, D)
        x = self.net(x).squeeze(-1) # (B, 64, 1) -> (B, 64)
        return self.classifier(x)


class LSTMBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_dim, num_layers=2,
                            batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = x.unsqueeze(-1)          # (B, D) -> (B, D, 1)
        out, _ = self.lstm(x)        # (B, D, hidden_dim)
        return self.fc(out[:, -1, :])


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class DANNClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU()
        )
        self.classifier = nn.Linear(64, num_classes)
        self.domain_classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2)
        )

    def forward(self, x, domain=False, alpha=1.0):
        features = self.feature_extractor(x)
        if domain:
            reversed_features = GradientReversal.apply(features, alpha)
            return self.domain_classifier(reversed_features)
        return self.classifier(features)


class MobileNet1DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.depthwise = nn.Conv1d(in_ch, in_ch, 3, stride=stride,
                                   padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pointwise = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x); x = self.bn1(x); x = self.relu(x)
        x = self.pointwise(x); x = self.bn2(x); x = self.relu(x)
        return x


class MobileNet1D(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.model = nn.Sequential(
            MobileNet1DBlock(1, 32, stride=2),
            MobileNet1DBlock(32, 64, stride=2),
            MobileNet1DBlock(64, 128, stride=2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)                     # (B, D) -> (B, 1, D)
        x = self.model(x).view(x.size(0), -1)  # (B, 128)
        return self.classifier(x)


class LightweightTransformer1D(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2,
                 num_classes=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, input_dim, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = x.unsqueeze(-1)                    # (B, D) -> (B, D, 1)
        x = self.embed(x)                      # (B, D, d_model)
        x = x + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer(x)                # (B, D, d_model)
        x = x.mean(dim=1)                      # (B, d_model)
        return self.classifier(x)


# ========= 消融变体（依赖 HTL_UAV_IDS） =========
# 改用绝对导入，避免 scripts/ 运行时相对导入失败
from src.models.hda_1dcnn import HTL_UAV_IDS


class CNNWithoutProjection(HTL_UAV_IDS):
    """移除 DomainProjector，直接使用原始特征"""
    def __init__(self, input_dim, shared_dim=64, num_classes=2):
        super().__init__(input_dim, shared_dim, num_classes)
        self.projector = nn.Identity()


class CNNWithoutMultiScale(HTL_UAV_IDS):
    """用标准卷积替换深度可分离卷积"""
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



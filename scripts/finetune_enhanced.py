# scripts/finetune_enhanced.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.models.hda_1dcnn import HTL_UAV_IDS_V2
from src.training.trainer import EnhancedTrainer

GLOBAL_SEED = RANDOM_SEED
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(GLOBAL_SEED)

def compute_class_weights(y_train, num_classes):
    """根据训练集类别分布计算权重，提升少数类重要性"""
    from collections import Counter
    counter = Counter(y_train)
    weights = []
    for i in range(num_classes):
        if counter[i] == 0:
            weights.append(1.0)
        else:
            weights.append(1.0 / counter[i])
    weight_tensor = torch.tensor(weights, dtype=torch.float)
    return weight_tensor / weight_tensor.sum() * num_classes  # 归一化

def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, class_names = \
        load_target_data_with_val(random_state=GLOBAL_SEED, save_artifacts=True)

    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
                            batch_size=BATCH_SIZE, shuffle=False)

    model = HTL_UAV_IDS_V2(input_dim, 64, num_classes)

    # 加载源域预训练 backbone（保留尺度不变的部分）
    pretrained_path = os.path.join(WEIGHTS_DIR, f"{SOURCE_PRETRAIN_NAME}.pth")
    if os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location='cpu')
        backbone_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items() if k.startswith('backbone.')}
        model.backbone.load_state_dict(backbone_dict, strict=False)
        print("预训练 backbone 已加载（部分解冻）")
    else:
        print("未找到预训练权重，将从头训练所有层")

    # 计算类别权重
    class_weights = compute_class_weights(y_train, num_classes).to(DEVICE)

    trainer = EnhancedTrainer(
        model, "HTL-UAV-IDS-V2",
        head_lr=HEAD_LR,
        backbone_lr=BACKBONE_LR,
        projector_lr=PROJECTOR_LR,
        epochs=FINETUNE_EPOCHS,
        focal_gamma=FOCAL_GAMMA,
        mixup_alpha=MIXUP_ALPHA,
        class_weights=class_weights,
        t_max=T_MAX
    )
    trainer.fit(train_loader, val_loader)
    print("增强微调完成，模型保存为 HTL-UAV-IDS-V2.pth")

if __name__ == "__main__":
    main()
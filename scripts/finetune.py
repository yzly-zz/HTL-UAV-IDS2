# scripts/finetune.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.training.trainer import IDSTrainer

# 固定全局种子
GLOBAL_SEED = RANDOM_SEED
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(GLOBAL_SEED)

def main():
    print("加载目标域 UAV-NIDD 数据（含验证集）...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, class_names = \
        load_target_data_with_val(random_state=GLOBAL_SEED, save_artifacts=True)
    print(f"目标域: input_dim={input_dim}, num_classes={num_classes}")

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
        batch_size=BATCH_SIZE, shuffle=False
    )

    model = HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)

    # 加载源域预训练权重（维度兼容）
    # ---------------- 加载源域预训练权重 ----------------
    pretrained_path = os.path.join(WEIGHTS_DIR, f"{SOURCE_PRETRAIN_NAME}.pth")
    if os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location='cpu')

        # 1. 加载 backbone（与输入维度无关，完全匹配）
        backbone_dict = {k.replace('backbone.', ''): v
                         for k, v in state_dict.items() if k.startswith('backbone.')}
        model.backbone.load_state_dict(backbone_dict, strict=True)
        print("Backbone 预训练权重已加载。")

        # 2. projector 因输入维度不同而跳过，仅做警告
        print(f"注意：源域输入维度为 {state_dict['projector.projection.0.weight'].shape[1]}，"
              f"目标域输入维度为 {input_dim}，投影层将随机初始化（符合异构迁移设计）。")

        # 3. 冻结 backbone
        for param in model.backbone.parameters():
            param.requires_grad = False
    else:
        print("⚠ 未找到预训练权重，将从头训练。")

    # 微调，模型名统一为 TARGET_MODEL_NAME
    trainer = IDSTrainer(model, TARGET_MODEL_NAME, lr=FINETUNE_LR, epochs=FINETUNE_EPOCHS)
    trainer.fit(train_loader, val_loader)
    print(f"微调完成，模型已保存为 {TARGET_MODEL_NAME}.pth。")

if __name__ == "__main__":
    main()
# scripts/pretrain.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader, TensorDataset
from config import *
from src.data_engine.loader import load_source_data
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.training.trainer import IDSTrainer

def main():
    (X_train, y_train), (X_val, y_val), input_dim, num_classes, class_names = load_source_data()

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
        batch_size=BATCH_SIZE, shuffle=False
    )

    model = HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)
    trainer = IDSTrainer(model, "source_pretrained", lr=LR, epochs=EPOCHS)
    trainer.fit(train_loader, val_loader)   # 验证集用于模型保存

if __name__ == "__main__":
    main()
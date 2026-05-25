# scripts/train_dl_baselines.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.models.baselines import (
    VanillaMLP, Standard1DCNN, LSTMBaseline, MobileNet1D, LightweightTransformer1D
)
from src.training.trainer import IDSTrainer

# 固定随机种子
GLOBAL_SEED = 42
torch.manual_seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(GLOBAL_SEED)

def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, class_names = \
        load_target_data_with_val(random_state=GLOBAL_SEED)

    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
                              batch_size=BATCH_SIZE, shuffle=False)

    models = {
        "MLP_baseline":                 VanillaMLP(input_dim, num_classes),
        "Standard1DCNN_baseline":       Standard1DCNN(input_dim, num_classes),
        "LSTM_baseline":                LSTMBaseline(input_dim, 64, num_classes),
        "MobileNet1D_baseline":         MobileNet1D(input_dim, num_classes),
        "LightTransformer_baseline":    LightweightTransformer1D(input_dim, 64, 4, 2, num_classes),
    }

    for name, model in models.items():
        print(f"\n=== 训练 {name} ===")
        trainer = IDSTrainer(model, name, lr=LR, epochs=EPOCHS)
        trainer.fit(train_loader, val_loader)

if __name__ == "__main__":
    main()
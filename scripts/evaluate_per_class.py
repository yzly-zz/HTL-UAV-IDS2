# scripts/evaluate_per_class.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import pandas as pd
import joblib                     # ★ 必须添加！
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.data_engine.dataset import IDSStreamDataset
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.models.baselines import VanillaMLP, LSTMBaseline, MobileNet1D

os.makedirs(RESULTS_DIR, exist_ok=True)

# 加载测试集
(_, _), (_, _), (X_test, y_test), input_dim, num_classes, class_names = \
    load_target_data_with_val(random_state=RANDOM_SEED, save_artifacts=False)
test_loader = DataLoader(IDSStreamDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

device = DEVICE
models = {
    'XGBoost': ('XGBoost_baseline.pkl', 'sklearn'),
    'MLP': ('MLP_baseline.pth', 'torch'),
    'HTL-UAV-IDS': ('HTL-UAV-IDS.pth', 'torch'),
    'HTL-Scratch': ('HTL-Scratch.pth', 'torch'),
}

results = {}
for name, (weight, kind) in models.items():
    if kind == 'sklearn':
        clf = joblib.load(os.path.join(WEIGHTS_DIR, weight))
        preds = clf.predict(X_test)
    else:
        if name == 'MLP':
            model = VanillaMLP(input_dim, num_classes)
        elif name == 'HTL-UAV-IDS':
            model = HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)
        elif name == 'HTL-Scratch':
            model = HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)
        model.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, weight), map_location=device))
        model.to(device)
        model.eval()
        all_preds = []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device).float()
                logits = model(x)
                pred = torch.argmax(logits, dim=1)
                all_preds.extend(pred.cpu().numpy())
        preds = np.array(all_preds)
    per_class_f1 = f1_score(y_test, preds, average=None, zero_division=0)
    results[name] = per_class_f1

df = pd.DataFrame(results, index=class_names).T
df.to_csv(os.path.join(RESULTS_DIR, 'per_class_f1.csv'))
print("每类 F1 表格已保存至 results/per_class_f1.csv")
print(df.round(3).to_string())
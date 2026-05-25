# scripts/evaluate_all.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import pandas as pd
import joblib
import time
from torch.utils.data import DataLoader
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.data_engine.dataset import IDSStreamDataset
from src.models.hda_1dcnn import HTL_UAV_IDS, HTL_noProj, HTL_stdConv
from src.models.baselines import (
    VanillaMLP, Standard1DCNN, LSTMBaseline,
    MobileNet1D, LightweightTransformer1D
)
from src.training.evaluator import IDSEvaluator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_latency(model, test_loader, device, warmup=10):
    model.eval()
    iterator = iter(test_loader)
    for _ in range(warmup):
        try:
            inputs, _ = next(iterator)
        except StopIteration:
            iterator = iter(test_loader)
            inputs, _ = next(iterator)
        inputs = inputs.to(device).float()
        _ = model(inputs)

    timings = []
    for inputs, _ in test_loader:
        inputs = inputs.to(device).float()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        _ = model(inputs)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    return np.mean(timings) * 1000  # ms per batch

def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, class_names = \
        load_target_data_with_val(random_state=42, save_artifacts=False)  # 避免覆盖权重
    test_loader = DataLoader(IDSStreamDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)
    device = DEVICE

    results = []
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 传统机器学习模型
    ml_models = [
        ("RandomForest", "RandomForest_baseline.pkl"),
        ("XGBoost", "XGBoost_baseline.pkl")
    ]
    for name, fname in ml_models:
        path = os.path.join(WEIGHTS_DIR, fname)
        if os.path.exists(path):
            clf = joblib.load(path)
            preds = clf.predict(X_test)
            results.append({
                'Model': name,
                'accuracy': accuracy_score(y_test, preds),
                'precision': precision_score(y_test, preds, average='macro', zero_division=0),
                'recall': recall_score(y_test, preds, average='macro', zero_division=0),
                'f1': f1_score(y_test, preds, average='macro', zero_division=0),
                'auc': 'N/A',
                'params_total': 'N/A',
                'params_trainable': 'N/A',
                'latency_ms': 'N/A'
            })

    # 深度学习模型列表：(显示名, 权重文件名, 模型构建函数)
    dl_models = [
        ("HTL-UAV-IDS (Ours)", "HTL-UAV-IDS.pth",
         lambda: HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
        ("MLP", "MLP_baseline.pth",
         lambda: VanillaMLP(input_dim, num_classes)),
        ("Standard 1D-CNN", "Standard1DCNN_baseline.pth",
         lambda: Standard1DCNN(input_dim, num_classes)),
        ("LSTM", "LSTM_baseline.pth",
         lambda: LSTMBaseline(input_dim, 64, num_classes)),
        ("MobileNet1D", "MobileNet1D_baseline.pth",
         lambda: MobileNet1D(input_dim, num_classes)),
        ("LightTransformer", "LightTransformer_baseline.pth",
         lambda: LightweightTransformer1D(input_dim, 64, 4, 2, num_classes)),
        ("HTL-noProj", "HTL-noProj.pth",
         lambda: HTL_noProj(input_dim, SHARED_DIM, num_classes)),
        ("HTL-noFreeze", "HTL-noFreeze.pth",
         lambda: HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
        ("HTL-stdConv", "HTL-stdConv.pth",
         lambda: HTL_stdConv(input_dim, SHARED_DIM, num_classes)),
        ("HTL-Scratch", "HTL-Scratch.pth",
         lambda: HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
    ]

    for name, weight_name, model_creator in dl_models:
        path = os.path.join(WEIGHTS_DIR, weight_name)
        if not os.path.exists(path):
            print(f"跳过 {name}：权重不存在 ({path})")
            continue
        model = model_creator()
        state_dict = torch.load(path, map_location=device)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            print(f"  {name} 严格加载失败，尝试宽松加载...")
            model.load_state_dict(state_dict, strict=False)
        model.to(device)

        total_p, trainable_p = count_parameters(model)
        lat = measure_latency(model, test_loader, device)
        lat_per_sample = lat / BATCH_SIZE

        evaluator = IDSEvaluator(model, device, num_classes)
        metrics = evaluator.evaluate(test_loader)
        metrics['Model'] = name
        metrics['params_total'] = total_p
        metrics['params_trainable'] = trainable_p
        metrics['latency_ms'] = f"{lat_per_sample:.4f}"
        metrics.pop('confusion_matrix', None)
        results.append(metrics)
        print(f"{name} 评估完成，F1={metrics['f1']:.4f}, Acc={metrics['accuracy']:.4f}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, "full_results.csv"), index=False)
    print("\n===== 综合评估结果（测试集） =====")
    print(df.to_string())

if __name__ == "__main__":
    main()
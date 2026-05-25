# scripts/benchmark_cpu.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import pandas as pd
import joblib
import json
import time
import psutil
from config import *
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.models.baselines import VanillaMLP, Standard1DCNN, LSTMBaseline, MobileNet1D
from src.data_engine.preprocessor import HeterogeneousDataPreprocessor

def benchmark_single(model, X_tensor, device, model_name):
    """测试单个模型的 CPU/GPU 推理性能"""
    model.eval()
    # 预热
    for _ in range(10):
        _ = model(X_tensor[:1])

    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024

    # 单样本延迟
    t0 = time.perf_counter()
    for i in range(len(X_tensor)):
        _ = model(X_tensor[i:i+1])
    total_time = time.perf_counter() - t0
    avg_latency = total_time / len(X_tensor) * 1000  # ms

    # 批量吞吐量（batch=128）
    batch_times = []
    for _ in range(50):
        idx = np.random.randint(0, len(X_tensor), size=128)
        batch = X_tensor[idx]
        t0 = time.perf_counter()
        _ = model(batch)
        batch_times.append(time.perf_counter() - t0)
    throughput = 128 / np.mean(batch_times)  # samples/sec

    mem_after = process.memory_info().rss / 1024 / 1024
    mem_usage = mem_after - mem_before
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'model': model_name,
        'device': str(device),
        'avg_latency_ms': avg_latency,
        'throughput_samples_per_sec': throughput,
        'memory_usage_mb': mem_usage,
        'total_params': total_params,
        'trainable_params': trainable_params
    }

def main():
    # ★ 强制使用 CPU
    device = torch.device('cpu')
    print(f"设备: {device}")

    # 加载 scaler 和类别信息
    scaler = joblib.load(os.path.join(WEIGHTS_DIR, "target_scaler.pkl"))
    input_dim = scaler.mean_.shape[0]

    class_names_path = os.path.join(WEIGHTS_DIR, "target_class_names.json")
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    num_classes = len(class_names)

    # 加载训练特征名，用于数据对齐
    feature_names_path = os.path.join(WEIGHTS_DIR, "target_feature_names.json")
    if os.path.exists(feature_names_path):
        with open(feature_names_path, "r") as f:
            train_feature_names = json.load(f)
    else:
        train_feature_names = None

    # 准备测试数据（使用第一个 UAV CSV）
    test_csv = None
    for f in UAV_FILES:
        if os.path.exists(f):
            test_csv = f
            break
    if test_csv is None:
        print("未找到 UAV 数据文件，使用随机数据。")
        X = np.random.rand(2000, input_dim).astype(np.float32)
    else:
        df = pd.read_csv(test_csv, low_memory=False)
        prep = HeterogeneousDataPreprocessor()
        X_raw, _, csv_feature_names = prep._clean_dataframe(
            df, label_col=None, return_class_names=False,
            keep_features=train_feature_names
        )
        # 手动对齐（冗余保护）
        if train_feature_names is not None and csv_feature_names != train_feature_names:
            aligned = np.zeros((X_raw.shape[0], len(train_feature_names)), dtype=np.float32)
            csv_idx_map = {name: i for i, name in enumerate(csv_feature_names)}
            matched = 0
            for i, feat in enumerate(train_feature_names):
                if feat in csv_idx_map:
                    aligned[:, i] = X_raw[:, csv_idx_map[feat]]
                    matched += 1
            print(f"特征对齐完成：{matched}/{len(train_feature_names)} 列匹配，其余补零")
            X_raw = aligned
        X = scaler.transform(X_raw[:2000])  # 最多2000样品
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

    # 定义要测试的模型列表
    models_to_test = [
        ("HTL-UAV-IDS (Ours)", "HTL-UAV-IDS.pth",
         lambda: HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
        ("MLP", "MLP_baseline.pth",
         lambda: VanillaMLP(input_dim, num_classes)),
        ("LSTM", "LSTM_baseline.pth",
         lambda: LSTMBaseline(input_dim, 64, num_classes)),
        ("MobileNet1D", "MobileNet1D_baseline.pth",
         lambda: MobileNet1D(input_dim, num_classes)),
        ("Standard 1D-CNN", "Standard1DCNN_baseline.pth",
         lambda: Standard1DCNN(input_dim, num_classes)),
    ]

    results = []
    for model_name, weight_file, model_creator in models_to_test:
        weight_path = os.path.join(WEIGHTS_DIR, weight_file)
        if not os.path.exists(weight_path):
            print(f"跳过 {model_name}：权重文件不存在 ({weight_path})")
            continue
        print(f"测试 {model_name}...")
        model = model_creator()
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.to(device)
        res = benchmark_single(model, X_tensor, device, model_name)
        results.append(res)
        print(f"  延迟: {res['avg_latency_ms']:.4f} ms, 吞吐: {res['throughput_samples_per_sec']:.1f} samp/s, "
              f"内存: {res['memory_usage_mb']:.2f} MB, 参数量: {res['total_params']:,}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULTS_DIR, 'edge_benchmark_cpu.csv'), index=False)
    print("\nCPU 边缘推理基准测试完成。结果已保存至 results/edge_benchmark_cpu.csv")
    print(df.to_string())

if __name__ == "__main__":
    main()
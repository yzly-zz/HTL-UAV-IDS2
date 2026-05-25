# scripts/benchmark_edge.py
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
from src.data_engine.preprocessor import HeterogeneousDataPreprocessor

def benchmark(model_path, scaler_path, input_dim, num_classes=2, num_samples=2000, data_csv=None):
    device = DEVICE
    print(f"设备: {device} | 样本数: {num_samples} | 类别数: {num_classes}")

    model = HTL_UAV_IDS(input_dim=input_dim, shared_dim=SHARED_DIM, num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    scaler = joblib.load(scaler_path)
    expected_dim = scaler.mean_.shape[0]
    print(f"Scaler 期望维度: {expected_dim}, 模型输入维度: {input_dim}")
    if input_dim != expected_dim:
        print(f"警告：输入维度不匹配，采用 scaler 维度 {expected_dim}。")
        input_dim = expected_dim

    # ★ 加载训练时保存的特征名列表（保证数据对齐与训练一致）
    feature_names_path = os.path.join(WEIGHTS_DIR, "target_feature_names.json")
    if os.path.exists(feature_names_path):
        with open(feature_names_path, "r") as f:
            train_feature_names = json.load(f)
        print(f"已加载训练特征名列表，共 {len(train_feature_names)} 个特征")
    else:
        train_feature_names = None

    if data_csv and os.path.exists(data_csv):
        print(f"使用真实数据: {data_csv}")
        df = pd.read_csv(data_csv, low_memory=False)
        prep = HeterogeneousDataPreprocessor()

        # ★ 关键修正：传入 keep_features，强制特征对齐
        # 如果 train_feature_names 存在，则使用它；否则由 _clean_dataframe 自行决定（首次运行）
        X_raw, _, csv_feature_names = prep._clean_dataframe(
            df, label_col=None, return_class_names=False,
            keep_features=train_feature_names
        )

        # 降级处理：如果 _clean_dataframe 未使用 keep_features（旧版），则在此处进行手动对齐
        if train_feature_names is not None:
            if csv_feature_names != train_feature_names:
                print(f"特征列不一致，执行手动对齐。训练特征数: {len(train_feature_names)}，当前特征数: {len(csv_feature_names)}")
                aligned = np.zeros((X_raw.shape[0], len(train_feature_names)), dtype=np.float32)
                csv_idx_map = {name: i for i, name in enumerate(csv_feature_names)}
                matched = 0
                for i, feat in enumerate(train_feature_names):
                    if feat in csv_idx_map:
                        aligned[:, i] = X_raw[:, csv_idx_map[feat]]
                        matched += 1
                print(f"手动对齐完成：{matched}/{len(train_feature_names)} 列匹配，其余补零")
                X_raw = aligned
            else:
                print("特征列与训练时完全一致，无需对齐。")
        X = scaler.transform(X_raw[:num_samples])
    else:
        print("使用随机数据（无泄露特征，维度已对齐）")
        X = np.random.rand(num_samples, input_dim)

    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

    # 预热
    for _ in range(20):
        _ = model(X_tensor[:1])

    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024

    is_cuda = (device.type == 'cuda')
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(num_samples):
        _ = model(X_tensor[i:i+1])
    if is_cuda:
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    avg_latency = total_time / num_samples * 1000  # ms

    batch_times = []
    for _ in range(50):
        idx = np.random.randint(0, num_samples, size=128)
        batch = X_tensor[idx]
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(batch)
        if is_cuda:
            torch.cuda.synchronize()
        batch_times.append(time.perf_counter() - t0)
    throughput = 128 / np.mean(batch_times)  # samples/sec

    mem_after = process.memory_info().rss / 1024 / 1024
    mem_usage = mem_after - mem_before
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "="*50)
    print("        边缘推理性能基准测试结果")
    print("="*50)
    print(f"  参数量        : {total_params:,} (可训练: {trainable_params:,})")
    print(f"  平均推理延迟  : {avg_latency:.4f} ms/sample")
    print(f"  吞吐量        : {throughput:.2f} samples/sec")
    print(f"  内存占用      : {mem_usage:.2f} MB")
    print("="*50)

    results = {
        'avg_latency_ms': [avg_latency],
        'throughput_samples_per_sec': [throughput],
        'memory_usage_mb': [mem_usage],
        'total_params': [total_params],
        'trainable_params': [trainable_params]
    }
    pd.DataFrame(results).to_csv(os.path.join(RESULTS_DIR, 'edge_benchmark.csv'), index=False)

if __name__ == "__main__":
    # 从 scaler 动态获取输入维度
    scaler = joblib.load(os.path.join(WEIGHTS_DIR, "target_scaler.pkl"))
    input_dim = scaler.mean_.shape[0]

    class_names_path = os.path.join(WEIGHTS_DIR, "target_class_names.json")
    if os.path.exists(class_names_path):
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        num_classes = len(class_names)
    else:
        num_classes = 5  # fallback

    # 选择一个真实 csv 文件用于测试（若存在）
    test_csv = None
    for f in UAV_FILES:
        if os.path.exists(f):
            test_csv = f
            break

    benchmark(
        model_path=os.path.join(WEIGHTS_DIR, "HTL-UAV-IDS.pth"),   # ★ 注意：权重文件名已统一
        scaler_path=os.path.join(WEIGHTS_DIR, "target_scaler.pkl"),
        input_dim=input_dim,
        num_classes=num_classes,
        num_samples=500,
        data_csv=test_csv
    )
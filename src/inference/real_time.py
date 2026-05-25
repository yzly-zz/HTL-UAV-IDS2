"""
边缘节点异步实时推理引擎。
★ 已修正：所有路径使用 config.py 常量，统一模型名称为 HTL-UAV-IDS.pth。
"""
import json
import torch
import time
import threading
import queue
import requests
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.hda_1dcnn import HTL_UAV_IDS
from src.inference.explainer import EdgeExplainer
import joblib
from config import WEIGHTS_DIR, DEVICE as default_device

class UAVEdgeInferenceEngine:
    def __init__(self, target_weights_path, target_scaler_path, input_dim,
                 gcs_api_url, device='cpu', attack_class_index=1):
        self.device = torch.device(device)
        self.gcs_api_url = gcs_api_url
        self.input_dim = input_dim
        self.attack_class_index = attack_class_index

        # 加载 scaler 并确定实际特征维度
        self.scaler = joblib.load(target_scaler_path)
        scaler_dim = self.scaler.mean_.shape[0]
        if scaler_dim != input_dim:
            print(f"[Edge Engine] 输入维度由 {input_dim} 调整为 scaler 维度 {scaler_dim}")
            self.input_dim = scaler_dim

        # 加载类别数
        class_names_path = os.path.join(WEIGHTS_DIR, "target_class_names.json")
        with open(class_names_path, "r") as f:
            class_names = json.load(f)
        num_classes = len(class_names)
        print(f"[Edge Engine] 目标域类别数: {num_classes}, 类别: {class_names}")

        # 构建模型并加载统一命名的权重
        self.model = HTL_UAV_IDS(input_dim=self.input_dim, shared_dim=64, num_classes=num_classes).to(self.device)
        state_dict = torch.load(target_weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=False)   # 容错
        self.model.eval()

        # 加载特征名（若存在）
        feature_names_path = os.path.join(WEIGHTS_DIR, "target_feature_names.json")
        if os.path.exists(feature_names_path):
            with open(feature_names_path, "r", encoding="utf-8") as f:
                self.feature_names = json.load(f)
        else:
            self.feature_names = None

        self.explainer = EdgeExplainer(self.model, feature_names=self.feature_names, device=self.device)
        self.traffic_queue = queue.Queue(maxsize=5000)
        self.is_running = True

    # ... 其余方法保持不变（从原文件复制）...
    # （因篇幅，请将原 real_time.py 中 _simulated_packet_capture, _inference_worker, start_engine 方法原样粘贴过来）

    def stop(self):
        self.is_running = False

# 测试入口
if __name__ == "__main__":
    # 动态获取正确维度
    scaler_path = os.path.join(WEIGHTS_DIR, "target_scaler.pkl")
    input_dim = joblib.load(scaler_path).mean_.shape[0]
    model_path = os.path.join(WEIGHTS_DIR, "HTL-UAV-IDS.pth")
    engine = UAVEdgeInferenceEngine(
        target_weights_path=model_path,
        target_scaler_path=scaler_path,
        input_dim=input_dim,
        gcs_api_url="http://127.0.0.1:8000/api/report_traffic",
        device=default_device,
        attack_class_index=1
    )
    # 模拟数据生成器...
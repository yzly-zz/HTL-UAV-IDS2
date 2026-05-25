# 文件路径: scripts/evaluate_explanation.py
# 修正 evaluate_explanation.py 的开头部分
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import shap
import numpy as np
import json
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.inference.explainer import EdgeExplainer
from config import WEIGHTS_DIR

def main():
    # 从 scaler 获取实际输入维度
    scaler_path = os.path.join(WEIGHTS_DIR, "target_scaler.pkl")
    import joblib
    scaler = joblib.load(scaler_path)
    input_dim = scaler.mean_.shape[0]

    with open(os.path.join(WEIGHTS_DIR, "target_class_names.json"), "r") as f:
        class_names = json.load(f)
    num_classes = len(class_names)
    model = HTL_UAV_IDS(input_dim=input_dim, shared_dim=64, num_classes=num_classes)
    model.load_state_dict(torch.load(os.path.join(WEIGHTS_DIR, "target_uav_model.pth"), map_location='cpu'))
    model.eval()

    lite_explainer = EdgeExplainer(model, device='cpu')

    # 随机生成 100 个测试样本（实际中请用你的真实测试数据）
    np.random.seed(42)
    test_samples = torch.randn(100, 60)

    overlap_at_5 = 0.0
    # 准备 SHAP 背景数据（用于 DeepExplainer，需要一小批样本）
    background = torch.randn(50, 60)
    e = shap.GradientExplainer(model, background)

    for x in test_samples:
        x_unsq = x.unsqueeze(0)
        lite_res = lite_explainer.explain_instance(x_unsq, top_k=5)
        lite_idx = [r['feature_index'] for r in lite_res]

        shap_values = e.shap_values(x_unsq)
        # 对于二分类，shap_values 可能返回两个类别的 list，取攻击类（1）的
        if isinstance(shap_values, list):
            shap_vals_for_class1 = shap_values[1][0]  # 形状 (60,)
        else:
            shap_vals_for_class1 = shap_values[0]
        shap_importance = np.abs(shap_vals_for_class1)
        shap_top5 = np.argsort(shap_importance)[-5:][::-1]
        overlap = len(set(lite_idx) & set(shap_top5)) / 5.0
        overlap_at_5 += overlap

    avg_overlap = overlap_at_5 / len(test_samples)
    print(f"SHAP-Lite 与 SHAP 的 Top-5 平均重叠率: {avg_overlap:.2%}")

if __name__ == "__main__":
    main()
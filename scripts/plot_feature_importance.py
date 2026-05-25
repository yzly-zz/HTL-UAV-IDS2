# scripts/plot_feature_importance.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from config import WEIGHTS_DIR, RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)

xgb_path = os.path.join(WEIGHTS_DIR, "XGBoost_baseline.pkl")
if not os.path.exists(xgb_path):
    print("错误：未找到 XGBoost_baseline.pkl，请先运行 train_baselines.py")
    sys.exit(1)

xgb = joblib.load(xgb_path)
importance = xgb.feature_importances_

feat_path = os.path.join(WEIGHTS_DIR, "target_feature_names.json")
if not os.path.exists(feat_path):
    print("错误：未找到 target_feature_names.json")
    sys.exit(1)

with open(feat_path, 'r') as f:
    feature_names = json.load(f)

sorted_idx = np.argsort(importance)[-15:]
values = importance[sorted_idx]
names = [feature_names[i] for i in sorted_idx]

plt.figure(figsize=(8, 5))
plt.barh(range(len(values)), values, tick_label=names)
plt.xlabel('Importance')
plt.title('Top-15 Feature Importance from XGBoost')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.pdf'))
plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.png'))
plt.close()
print("特征重要性图已保存至 results/feature_importance.pdf")
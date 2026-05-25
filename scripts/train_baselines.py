# scripts/train_baselines.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
from config import *
from src.data_engine.loader import load_target_data_with_val

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# 加载目标域数据（固定划分）
(X_train, y_train), _, (X_test, y_test), _, num_classes, class_names = \
    load_target_data_with_val(random_state=RANDOM_SEED)

print(f"训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}, 类别数: {num_classes}")

results = []

# 随机森林
rf = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced',
                            random_state=RANDOM_SEED, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
results.append({'Model': 'RandomForest',
                'Accuracy': accuracy_score(y_test, y_pred),
                'F1': f1_score(y_test, y_pred, average='macro')})
print(f"RandomForest - Acc={results[-1]['Accuracy']:.4f}, F1={results[-1]['F1']:.4f}")

# XGBoost
xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    use_label_encoder=False, eval_metric='mlogloss',
                    random_state=RANDOM_SEED, n_jobs=-1)
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_test)
results.append({'Model': 'XGBoost',
                'Accuracy': accuracy_score(y_test, y_pred),
                'F1': f1_score(y_test, y_pred, average='macro')})
print(f"XGBoost - Acc={results[-1]['Accuracy']:.4f}, F1={results[-1]['F1']:.4f}")

# 保存模型（供 evaluate_all 使用）
import joblib
joblib.dump(rf, os.path.join(WEIGHTS_DIR, "RandomForest_baseline.pkl"))
joblib.dump(xgb, os.path.join(WEIGHTS_DIR, "XGBoost_baseline.pkl"))

df = pd.DataFrame(results)
os.makedirs(RESULTS_DIR, exist_ok=True)
df.to_csv(os.path.join(RESULTS_DIR, "traditional_baselines.csv"), index=False)
print("\n传统机器学习基线训练完毕。")
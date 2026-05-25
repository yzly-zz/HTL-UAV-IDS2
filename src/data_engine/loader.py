import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from config import SOURCE_FILE, UAV_FILES, WEIGHTS_DIR, RANDOM_SEED
from src.data_engine.preprocessor import HeterogeneousDataPreprocessor

def load_source_data(val_ratio=0.1, random_state=RANDOM_SEED):
    print("加载源域数据 (ToN‑IoT)...")
    if SOURCE_FILE.endswith('.parquet'):
        df = pd.read_parquet(SOURCE_FILE)
        if len(df) > 500000:
            df = df.sample(frac=0.2, random_state=42)
    else:
        df = pd.read_csv(SOURCE_FILE, encoding='latin1', sep=None, engine='python')

    preprocessor = HeterogeneousDataPreprocessor(scaler_save_dir=WEIGHTS_DIR)
    X_raw, y_encoded, feature_names, class_names, _ = preprocessor._clean_dataframe(
        df, label_col=None, return_class_names=True
    )
    input_dim = X_raw.shape[1]
    num_classes = len(class_names)

    X_train, X_val, y_train, y_val = train_test_split(
        X_raw, y_encoded,
        test_size=val_ratio,
        stratify=y_encoded,
        random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(WEIGHTS_DIR, "source_scaler.pkl"))
    joblib.dump(preprocessor.label_encoder, os.path.join(WEIGHTS_DIR, "source_label_encoder.pkl"))
    with open(os.path.join(WEIGHTS_DIR, "source_class_names.json"), 'w') as f:
        json.dump(class_names, f)
    with open(os.path.join(WEIGHTS_DIR, "source_feature_names.json"), 'w') as f:
        json.dump(feature_names, f)

    return (X_train_scaled, y_train), (X_val_scaled, y_val), input_dim, num_classes, class_names

def load_target_data_with_val(test_ratio=0.2, val_ratio=0.2, random_state=RANDOM_SEED,
                              save_artifacts=True):
    """
    加载目标域数据，返回 (X_train, y_train), (X_val, y_val), (X_test, y_test),
    input_dim, num_classes, class_names。
    ★ 修复：首次运行（save_artifacts=True）后保存特征名列表，后续加载时使用该列表对齐，保证维度恒定。
    """
    print("加载目标域 UAV‑NIDD 数据（含验证集划分）...")
    dfs = []
    for fpath in UAV_FILES:
        df = pd.read_csv(fpath, encoding='latin1', low_memory=False)
        dfs.append(df)
    df_all = pd.concat(dfs, ignore_index=True)

    preprocessor = HeterogeneousDataPreprocessor(scaler_save_dir=WEIGHTS_DIR)

    # 如果之前已保存特征名，则使用它们进行对齐
    saved_feature_path = os.path.join(WEIGHTS_DIR, "target_feature_names.json")
    if os.path.exists(saved_feature_path) and not save_artifacts:
        with open(saved_feature_path, 'r') as f:
            keep_features = json.load(f)
        print(f" [Loader] 使用已保存的 {len(keep_features)} 个特征进行对齐")
    else:
        keep_features = None

    X_raw, y_encoded, feature_names, class_names, _ = preprocessor._clean_dataframe(
        df_all, label_col=None, return_class_names=True, keep_features=keep_features
    )
    input_dim = X_raw.shape[1]
    num_classes = len(class_names)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_raw, y_encoded,
        test_size=test_ratio,
        stratify=y_encoded,
        random_state=random_state
    )

    if val_ratio > 0.0:
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval,
            test_size=val_ratio,
            stratify=y_trainval,
            random_state=random_state
        )
    else:
        X_train, y_train = X_trainval, y_trainval
        X_val, y_val = np.array([]).reshape(0, input_dim), np.array([], dtype=np.int64)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val) if len(X_val) > 0 else X_val
    X_test_scaled  = scaler.transform(X_test)

    if save_artifacts:
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        joblib.dump(scaler, os.path.join(WEIGHTS_DIR, "target_scaler.pkl"))
        with open(os.path.join(WEIGHTS_DIR, "target_class_names.json"), 'w') as f:
            json.dump(class_names, f)
        with open(os.path.join(WEIGHTS_DIR, "target_feature_names.json"), 'w') as f:
            json.dump(feature_names, f)
        print(f" [Loader] 已保存特征名列表（{len(feature_names)} 个特征）")

    return (X_train_scaled, y_train), (X_val_scaled, y_val), (X_test_scaled, y_test), \
           input_dim, num_classes, class_names

# 旧接口兼容，绘图/评估时使用 (不保存产物)
def load_target_data():
    return load_target_data_with_val(test_ratio=0.2, val_ratio=0.0, save_artifacts=False)
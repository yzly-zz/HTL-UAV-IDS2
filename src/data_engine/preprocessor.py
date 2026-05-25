import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import json

class HeterogeneousDataPreprocessor:
    """
    异构数据预处理引擎（多分类版）。
    ★ 核心修复：use_saved_features 参数用于保证测试/绘图时与训练时特征严格一致。
    """
    def __init__(self, scaler_save_dir="weights/"):
        self.scaler = StandardScaler()
        self.scaler_save_dir = scaler_save_dir
        os.makedirs(self.scaler_save_dir, exist_ok=True)
        self.label_encoder = LabelEncoder()

    def _find_label_column(self, df):
        """鲁棒的标签列定位。"""
        # 优先精确匹配 'label'
        for col in df.columns:
            if col.strip().lower() == 'label':
                return col

        # 备选：如果不存在 'label'，但存在 'Normal' 列，则假定其为标签列
        for col in df.columns:
            if col.strip().lower() == 'normal':
                print(f" [警告] 未找到 'label' 列，但发现 'Normal' 列，假定其为标签列。")
                return col

        raise KeyError(
            f"无法定位标签列！DataFrame 中必须包含名为 'label' 或 'Normal' 的列。"
            f"现有列名：{list(df.columns)}"
        )

    def _clean_dataframe(self, df, label_col='label', return_class_names=False,
                         keep_features=None):
        """
        清洗 DataFrame，返回 X_raw, y_encoded, feature_names（以及可选的类别名）。
        ★ 若提供 keep_features 列表，则仅使用这些列，缺失列补零，多余列对齐。
        """
        actual_label_col = self._find_label_column(df)
        print(f" [Data Engine] 定位到标签列: '{actual_label_col}'")

        # --- 移除标签 NaN ---
        y_raw_series = df[actual_label_col]
        nan_mask = y_raw_series.isna()
        if nan_mask.any():
            print(f" [Data Engine] 移除 {nan_mask.sum()} 个空标签行")
            df = df[~nan_mask]
            y_raw_series = df[actual_label_col]

        y_raw_series = y_raw_series.astype(str).str.strip()
        invalid_mask = (y_raw_series.isin(['nan', 'NaN', 'None', '']))
        if invalid_mask.any():
            print(f" [Data Engine] 移除 {invalid_mask.sum()} 个无效标签行（如 'nan'）")
            df = df[~invalid_mask]
            y_raw_series = df[actual_label_col].astype(str).str.strip()

        y_raw = y_raw_series.values
        y_encoded = self.label_encoder.fit_transform(y_raw)
        class_names = list(self.label_encoder.classes_)
        print(f" [Data Engine] 检测到 {len(class_names)} 个类别: {class_names}")

        # --- 特征处理 ---
        X_df = df.drop(columns=[actual_label_col], errors='ignore')
        feature_names_all = X_df.columns.tolist()

        # 如果有已保存的特征列表，则对齐
        if keep_features is not None:
            # 确保使用相同的列顺序
            aligned_cols = []
            for f in keep_features:
                if f in X_df.columns:
                    aligned_cols.append(f)
            missing = set(keep_features) - set(aligned_cols)
            if missing:
                print(f" [Data Engine] 缺失 {len(missing)} 个训练时特征，已补零")
            # 构建对齐后的 DataFrame
            X_aligned = pd.DataFrame(0, index=X_df.index, columns=keep_features)
            for col in aligned_cols:
                # 尝试转为数值，失败则补0
                try:
                    X_aligned[col] = pd.to_numeric(X_df[col], errors='coerce').fillna(0)
                except Exception:
                    X_aligned[col] = 0.0
            X_numeric = X_aligned
        else:
            # 首次训练：转换所有能数值化的列，丢弃完全无法数值化的列
            X_numeric = pd.DataFrame(index=X_df.index)
            dropped_cols = []
            for col in X_df.columns:
                try:
                    converted = pd.to_numeric(X_df[col], errors='coerce')
                    if converted.isna().all():
                        dropped_cols.append(col)
                    else:
                        X_numeric[col] = converted
                except Exception:
                    dropped_cols.append(col)
            if dropped_cols:
                print(f" [Data Engine] 无法转为数值的列（已丢弃）: {dropped_cols}")

        # 填充剩余 NaN 为 0
        X_numeric.replace([np.inf, -np.inf], np.nan, inplace=True)
        X_numeric.fillna(0, inplace=True)

        feature_names = X_numeric.columns.tolist()
        X_raw = X_numeric.values.astype(np.float32)
        print(f" [Data Engine] 最终特征维度: {X_raw.shape[1]}")

        # 保存编码器映射
        label_map_path = os.path.join(self.scaler_save_dir, "label_encoder_classes.json")
        with open(label_map_path, "w", encoding="utf-8") as f:
            json.dump(class_names, f, ensure_ascii=False, indent=2)

        if return_class_names:
            return X_raw, y_encoded, feature_names, class_names, dict(
                zip(range(len(class_names)), class_names))
        return X_raw, y_encoded, feature_names

    # 删除从未使用的 process_domain_data 方法，保持代码整洁
# scripts/check_integrity.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import json
import joblib
import torch
import numpy as np
import pandas as pd
from config import WEIGHTS_DIR, UAV_FILES

print("=" * 60)
print("  实验完整性检查")
print("=" * 60)

# 1. 检查 scaler 维度
scaler_path = os.path.join(WEIGHTS_DIR, "target_scaler.pkl")
if os.path.exists(scaler_path):
    scaler = joblib.load(scaler_path)
    scaler_dim = scaler.mean_.shape[0]
    print(f"\n[1] target_scaler.pkl  维度: {scaler_dim}")
    print(f"    文件修改时间: {pd.Timestamp(os.path.getmtime(scaler_path), unit='s')}")
else:
    print("\n[1] ⚠ target_scaler.pkl 不存在！")
    scaler_dim = None

# 2. 检查特征名文件
feat_path = os.path.join(WEIGHTS_DIR, "target_feature_names.json")
if os.path.exists(feat_path):
    with open(feat_path, 'r') as f:
        feat_names = json.load(f)
    print(f"\n[2] target_feature_names.json  特征数: {len(feat_names)}")
    print(f"    文件修改时间: {pd.Timestamp(os.path.getmtime(feat_path), unit='s')}")
else:
    print("\n[2] target_feature_names.json 不存在（将在下次运行训练脚本时自动生成）")
    feat_names = None

# 3. 检查目标域模型
model_path = os.path.join(WEIGHTS_DIR, "target_uav_model.pth")
if os.path.exists(model_path):
    state_dict = torch.load(model_path, map_location='cpu')
    # 推断 input_dim：找到 projector 第一层权重
    proj_weight = None
    for k, v in state_dict.items():
        if 'projector.projection.0.weight' in k:
            proj_weight = v
            break
    if proj_weight is not None:
        model_input_dim = proj_weight.shape[1]
        print(f"\n[3] target_uav_model.pth  模型输入维度: {model_input_dim}")
        if scaler_dim and model_input_dim != scaler_dim:
            print(f"    ⚠ 维度不匹配！模型期望 {model_input_dim}，但 scaler 是 {scaler_dim}！")
        else:
            print(f"    ✅ 维度匹配 ({model_input_dim})")
    print(f"    文件修改时间: {pd.Timestamp(os.path.getmtime(model_path), unit='s')}")
else:
    print("\n[3] target_uav_model.pth 不存在")

# 4. 检查所有 DL 基线权重
dl_weights = [
    "MLP_baseline.pth",
    "Standard1DCNN_baseline.pth",
    "LSTM_baseline.pth",
    "MobileNet1D_baseline.pth",
    "LightTransformer_baseline.pth",
    "HTL-noProj.pth",
    "HTL-noFreeze.pth",
    "HTL-stdConv.pth",
    "HTL-Scratch.pth",
    "source_pretrained.pth",
]
print("\n[4] 权重文件状态:")
all_ok = True
for w in dl_weights:
    p = os.path.join(WEIGHTS_DIR, w)
    if os.path.exists(p):
        mtime = pd.Timestamp(os.path.getmtime(p), unit='s')
        # 检查是否可以加载
        try:
            sd = torch.load(p, map_location='cpu')
            # 尝试找输入维度
            dim = None
            for k, v in sd.items():
                if ('projector.projection.0.weight' in k or
                    'net.0.weight' in k or
                    'embed.weight' in k or
                    'feature_extractor.0.weight' in k):
                    dim = v.shape[1]
                    break
            if dim and scaler_dim and dim != scaler_dim:
                print(f"  ⚠ {w} 维度={dim} 与 scaler={scaler_dim} 不匹配！")
                all_ok = False
            else:
                print(f"  ✅ {w}  ({mtime.strftime('%Y-%m-%d %H:%M')})")
        except Exception as e:
            print(f"  ⚠ {w} 加载失败: {e}")
            all_ok = False
    else:
        print(f"  - {w} (未生成)")

# 5. 检查传统 ML 基线
ml_weights = ["RandomForest_baseline.pkl", "XGBoost_baseline.pkl"]
print("\n[5] 传统 ML 基线:")
for w in ml_weights:
    p = os.path.join(WEIGHTS_DIR, w)
    if os.path.exists(p):
        print(f"  ✅ {w}")
    else:
        print(f"  - {w} (未生成)")

# 6. 检查结果文件
print("\n[6] 结果文件:")
result_files = [
    "full_results.csv",
    "traditional_baselines.csv",
    "ablation_summary.csv",
    "sample_efficiency.csv",
    "edge_benchmark.csv",
]
results_dir = os.path.join(PROJECT_ROOT, "results")
for f in result_files:
    p = os.path.join(results_dir, f)
    if os.path.exists(p):
        df = pd.read_csv(p)
        print(f"  ✅ {f} ({len(df)} 行)")
    else:
        print(f"  - {f} (未生成)")

# 7. 关键：检查 preprocessor 是否被改动（检查当前 _clean_dataframe 逻辑）
print("\n[7] 检查当前 preprocessor 的特征处理策略:")
import inspect
from src.data_engine.preprocessor import HeterogeneousDataPreprocessor
source = inspect.getsource(HeterogeneousDataPreprocessor._clean_dataframe)
# 检测关键模式
uses_pd_to_numeric = 'pd.to_numeric' in source
uses_select_dtypes = 'select_dtypes' in source
has_threshold = 'threshold' in source.lower() or 'thresh' in source.lower()
print(f"  使用 pd.to_numeric 转换: {uses_pd_to_numeric}")
print(f"  使用 select_dtypes 过滤: {uses_select_dtypes}")
print(f"  包含阈值/阈值参数: {has_threshold}")

# 实际加载数据看维度
print("\n[8] 实际加载 UAV 数据测试当前维度:")
from src.data_engine.preprocessor import HeterogeneousDataPreprocessor
dfs = []
for fp in UAV_FILES:
    if os.path.exists(fp):
        dfs.append(pd.read_csv(fp, encoding='latin1', low_memory=False))
if dfs:
    df_all = pd.concat(dfs, ignore_index=True)
    prep = HeterogeneousDataPreprocessor()
    X_raw, _, feat_names_actual = prep._clean_dataframe(df_all, return_class_names=False)
    actual_dim = X_raw.shape[1]
    print(f"  当前 _clean_dataframe 产生维度: {actual_dim}")
    if scaler_dim and actual_dim != scaler_dim:
        print(f"  ⚠ 当前代码产生 {actual_dim} 维，但 scaler 是 {scaler_dim} 维！")
        print(f"  → 说明 preprocessor 在 finetune.py 运行后被改动了！")
        all_ok = False
    else:
        print(f"  ✅ 维度一致 ({actual_dim})")
else:
    print("  ⚠ 找不到 UAV 数据文件，跳过")

# 最终结论
print("\n" + "=" * 60)
if all_ok:
    print("  ✅ 结论：实验完整性正常，finetune.py 重跑未造成破坏。")
    print("  您可以放心继续后续实验。")
else:
    print("  ⚠ 结论：发现不一致！请根据上述标记的 ⚠ 项进行修复。")
    print("  常见解决方案：")
    print("  1. 回退 preprocessor.py 到原来的 _clean_dataframe 逻辑")
    print("  2. 重新运行 python scripts/finetune.py 生成匹配的 scaler")
    print("  3. 若维度变化，基线实验需要重跑")
print("=" * 60)
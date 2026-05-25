# scripts/plot_results.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, f1_score
from sklearn.preprocessing import label_binarize
from config import *
from src.data_engine.loader import load_target_data
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.models.baselines import VanillaMLP, Standard1DCNN, LSTMBaseline

plt.rcParams['font.family'] = 'DejaVu Sans'

def load_unified_test_data():
    # load_target_data 返回: (X_train,y_train), (X_val,y_val), (X_test,y_test), input_dim, num_classes, class_names
    (_, _), (_, _), (X_test, y_test), input_dim, num_classes, class_names = load_target_data()
    return X_test, y_test, input_dim, num_classes, class_names

def get_predictions(model, X_test, device='cpu'):   # 将默认参数改为 'cpu'
    model.eval()
    model.to('cpu')                                  # 模型移到 CPU
    X_tensor = torch.tensor(X_test, dtype=torch.float32)   # 无需 .to(device)
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    return preds, probs

def plot_confusion_matrices():
    X_test, y_test, input_dim, num_classes, class_names = load_unified_test_data()
    device = DEVICE

    models_to_eval = {
        'HTL-UAV-IDS (Ours)': ('HTL-UAV-IDS.pth', HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
        'MLP': ('MLP_baseline.pth', VanillaMLP(input_dim, num_classes)),
        'Standard 1D-CNN': ('Standard1DCNN_baseline.pth', Standard1DCNN(input_dim, num_classes)),
        'LSTM': ('LSTM_baseline.pth', LSTMBaseline(input_dim, 64, num_classes)),
    }

    n_models = len(models_to_eval)
    cols = 2
    rows = (n_models + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5*rows))
    axes = axes.flatten() if n_models > 1 else [axes]

    for idx, (name, (weight_name, model)) in enumerate(models_to_eval.items()):
        weight_path = os.path.join(WEIGHTS_DIR, weight_name)
        if not os.path.exists(weight_path):
            print(f"跳过 {name}：权重文件不存在")
            axes[idx].axis('off')
            continue
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.to(device)
        preds, _ = get_predictions(model, X_test, device)
        cm = confusion_matrix(y_test, preds)
        labels = [str(i) for i in range(num_classes)] if not class_names else class_names
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=labels, yticklabels=labels)
        axes[idx].set_title(f'{name}\nAcc: {accuracy_score(y_test, preds):.4f} | F1(macro): {f1_score(y_test, preds, average="macro"):.4f}')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('True')

    for idx in range(n_models, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.pdf"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("混淆矩阵已保存。")

def plot_roc_curves():
    X_test, y_test, input_dim, num_classes, class_names = load_unified_test_data()
    device = DEVICE

    models_to_eval = {
        'HTL-UAV-IDS (Ours)': ('HTL-UAV-IDS.pth', HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
        'MLP': ('MLP_baseline.pth', VanillaMLP(input_dim, num_classes)),
        'Standard 1D-CNN': ('Standard1DCNN_baseline.pth', Standard1DCNN(input_dim, num_classes)),
        'LSTM': ('LSTM_baseline.pth', LSTMBaseline(input_dim, 64, num_classes)),
    }
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    plt.figure(figsize=(8, 6))
    for (name, (weight_name, model)), color in zip(models_to_eval.items(), colors):
        weight_path = os.path.join(WEIGHTS_DIR, weight_name)
        if not os.path.exists(weight_path):
            continue
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.to(device)
        _, probs = get_predictions(model, X_test, device)
        y_bin = label_binarize(y_test, classes=np.arange(num_classes))
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(num_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= num_classes
        macro_auc = auc(all_fpr, mean_tpr)
        plt.plot(all_fpr, mean_tpr, color=color, lw=2,
                 label=f'{name} (macro AUC = {macro_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (Macro-average) on UAV-NIDD')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.pdf"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("ROC 曲线已保存。")

def plot_ablation_bar():
    csv_path = os.path.join(RESULTS_DIR, "full_results.csv")
    if not os.path.exists(csv_path):
        print("未找到 full_results.csv，跳过消融柱状图")
        return

    df = pd.read_csv(csv_path)
    ablation_models = ['HTL-UAV-IDS (Ours)', 'HTL-noProj', 'HTL-noFreeze', 'HTL-stdConv', 'HTL-Scratch']
    df_abl = df[df['Model'].isin(ablation_models)]

    if df_abl.empty:
        print("CSV 中没有消融实验数据")
        return

    metrics = ['accuracy', 'precision', 'recall', 'f1']
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    x = np.arange(len(df_abl))

    # 遍历指标
    for i, metric in enumerate(metrics):
        values = pd.to_numeric(df_abl[metric], errors='coerce')
        # ★ 修复1：获取当前指标最大值，动态设置 Y 轴上限，且下限必须从 0 开始
        vmax = values.max()
        upper = vmax * 1.15 if not np.isnan(vmax) else 0.7   # 留出15%空白写数字
        axes[i].set_ylim(0, upper)                            # ★ 底线强制归零，避免误导

        # 绘图，第一个柱子红色，其余灰色
        colors = ['#e74c3c'] + ['#95a5a6'] * (len(df_abl) - 1)
        axes[i].bar(x, values, color=colors)

        # ★ 修复2：处理 X 轴标签，将长名字简化或旋转
        short_names = [name.replace('HTL-UAV-IDS (Ours)', 'Ours') for name in df_abl['Model']]
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(short_names, rotation=15, ha='right', fontsize=9)
        axes[i].set_title(metric.capitalize())

        # 在每个柱子上方标出具体数值
        for j, val in enumerate(values):
            if not np.isnan(val):
                axes[i].text(j, val + upper * 0.02, f'{val:.3f}', ha='center', fontsize=8)

    plt.suptitle('Ablation Study Results', fontweight='bold')
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_study.pdf"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_study.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("消融实验柱状图已保存。")

if __name__ == "__main__":
    print("开始生成论文图表...")
    plot_confusion_matrices()
    plot_roc_curves()
    plot_ablation_bar()
    print("所有图表已保存至 results/ 目录。")
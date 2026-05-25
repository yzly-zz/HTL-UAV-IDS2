# scripts/sample_efficiency.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from config import *  # 仍然导入基础配置，但样本效率部分会被覆盖
from src.data_engine.loader import load_target_data_with_val
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.models.baselines import LSTMBaseline   # 只保留 LSTM
from src.training.trainer import IDSTrainer, load_pretrained_backbone

# -------------------- 覆盖样本效率专用配置 --------------------
SAMPLE_EFFICIENCY_RATIOS = [0.05, 0.1, 0.25, 0.5, 1.0]   # 5 个点
SAMPLE_EFFICIENCY_SEEDS = [42]                            # 单种子
DATA_SEED = RANDOM_SEED                                    # 数据划分种子，复用全局种子
SAMPLE_EFFICIENCY_EPOCHS_OURS = 15
SAMPLE_EFFICIENCY_EPOCHS_BASELINE = 20

def evaluate(model, X_test, y_test, device):
    model.eval()
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)),
                        batch_size=BATCH_SIZE)
    all_preds = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
    return f1_score(y_test, all_preds, average='macro')

def run_single_seed(seed, X_train, y_train, X_val, y_val, X_test, y_test,
                    input_dim, num_classes):
    device = DEVICE
    pretrained_path = os.path.join(WEIGHTS_DIR, f"{SOURCE_PRETRAIN_NAME}.pth")
    ours_f1, lstm_f1 = [], []   # 只保留两个列表

    for r in SAMPLE_EFFICIENCY_RATIOS:
        n_samples = max(int(len(X_train) * r), num_classes)
        np.random.seed(seed)
        idx = np.random.choice(len(X_train), n_samples, replace=False)
        X_sub, y_sub = X_train[idx], y_train[idx]

        train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_sub), torch.LongTensor(y_sub)),
                                  batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
                                batch_size=BATCH_SIZE, shuffle=False)

        # --- Ours (HTL-UAV-IDS with pretrained backbone) ---
        model_ours = HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes).to(device)
        if os.path.exists(pretrained_path):
            load_pretrained_backbone(model_ours, pretrained_path, device)
            # 冻结 backbone 前两层，解冻其余
            for name, param in model_ours.backbone.named_parameters():
                if '0' in name or '1' in name:   # 第一个 Conv1d 和 BN
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        t = IDSTrainer(model_ours, f"seff_ours_{seed}_{r}", lr=FINETUNE_LR*5,
                       epochs=SAMPLE_EFFICIENCY_EPOCHS_OURS)
        t.fit(train_loader, val_loader)
        ours_f1.append(evaluate(model_ours, X_test, y_test, device))

        # --- LSTM Baseline ---
        model_lstm = LSTMBaseline(input_dim, 64, num_classes).to(device)
        t = IDSTrainer(model_lstm, f"seff_lstm_{seed}_{r}", lr=LR,
                       epochs=SAMPLE_EFFICIENCY_EPOCHS_BASELINE)
        t.fit(train_loader, val_loader)
        lstm_f1.append(evaluate(model_lstm, X_test, y_test, device))

        print(f"  [种子{seed}] 比例 {r:.2f} → Ours: {ours_f1[-1]:.4f} | LSTM: {lstm_f1[-1]:.4f}")

    return ours_f1, lstm_f1

def main():
    # 一次性加载数据，固定划分（使用全局种子，不保存产物以保护已有特征名）
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, _ = \
        load_target_data_with_val(random_state=DATA_SEED, save_artifacts=False)

    all_ours, all_lstm = [], []   # 删除了 all_mb
    for seed in SAMPLE_EFFICIENCY_SEEDS:
        print(f"\n========== 样本效率实验 种子={seed} ==========")
        o, l = run_single_seed(seed, X_train, y_train, X_val, y_val,
                               X_test, y_test, input_dim, num_classes)
        all_ours.append(o)
        all_lstm.append(l)

    # 汇总并生成 CSV
    rows = []
    for i, r in enumerate(SAMPLE_EFFICIENCY_RATIOS):
        ours_mean = np.mean([all_ours[s][i] for s in range(len(SAMPLE_EFFICIENCY_SEEDS))])
        lstm_mean = np.mean([all_lstm[s][i] for s in range(len(SAMPLE_EFFICIENCY_SEEDS))])
        rows.append([r, ours_mean, lstm_mean])
    df = pd.DataFrame(rows, columns=["Ratio", "HTL-UAV-IDS (Ours)", "LSTM"])
    df.to_csv(os.path.join(RESULTS_DIR, "sample_efficiency.csv"), index=False)

    # 绘图
    plt.figure(figsize=(8, 5))
    ratios = np.array(SAMPLE_EFFICIENCY_RATIOS) * 100  # 百分比
    plt.plot(ratios, df["HTL-UAV-IDS (Ours)"], 'o-', label="Ours (w/ pretrain)", color='#e74c3c')
    plt.plot(ratios, df["LSTM"], 's-', label="LSTM", color='#3498db')
    plt.xlabel("Percentage of Target Training Data (%)")
    plt.ylabel("Macro F1 Score")
    plt.title("Sample Efficiency on UAV-NIDD")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(bottom=0)           # 从 0 开始避免视觉误导
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "sample_efficiency.pdf"))
    plt.savefig(os.path.join(RESULTS_DIR, "sample_efficiency.png"))
    plt.close()
    print("\n样本效率实验完成，图表已保存至 results/ 目录。")

if __name__ == "__main__":
    main()
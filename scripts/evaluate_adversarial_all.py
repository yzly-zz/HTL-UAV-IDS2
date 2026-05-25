# scripts/evaluate_adversarial_all.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.data_engine.dataset import IDSStreamDataset
from src.models.hda_1dcnn import HTL_UAV_IDS
from src.models.baselines import VanillaMLP, LSTMBaseline, MobileNet1D

# ★ 关键修复：完全禁用 cuDNN RNN 加速，消除训练模式检查错误
torch.backends.cudnn.enabled = False

def fgsm_attack(model, x, y, eps):
    """FGSM 攻击，强制训练模式"""
    model.train()                       # 确保可计算梯度
    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad()
    loss.backward()
    perturbed = x + eps * x.grad.sign()
    return torch.clamp(perturbed, -3, 3)

def pgd_attack(model, x, y, eps, alpha=0.01, steps=5):
    """PGD 攻击，强制训练模式，正确梯度累积"""
    model.train()                       # 整个攻击期间保持训练模式
    x_orig = x.clone().detach()
    x_adv = x.clone().detach()
    for _ in range(steps):
        x_adv = x_adv.clone().detach().requires_grad_(True)
        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            x_adv = x_adv + alpha * x_adv.grad.sign()
            delta = torch.clamp(x_adv - x_orig, -eps, eps)
            x_adv = torch.clamp(x_orig + delta, -3, 3)
    return x_adv

def evaluate_adversarial(model, test_loader, device, epsilons):
    results = {'fgsm_acc': [], 'pgd_acc': []}
    for eps in epsilons:
        correct_fgsm = correct_pgd = total = 0
        for x, y in test_loader:
            x, y = x.to(device).float(), y.to(device).long()
            # ──── FGSM ────
            x_adv = fgsm_attack(model, x, y, eps)
            model.eval()                        # 评估前恢复 eval
            with torch.no_grad():
                pred = model(x_adv).argmax(dim=1)
                correct_fgsm += (pred == y).sum().item()

            # ──── PGD ────
            x_adv = pgd_attack(model, x, y, eps)
            model.eval()                        # 评估前恢复 eval
            with torch.no_grad():
                pred = model(x_adv).argmax(dim=1)
                correct_pgd += (pred == y).sum().item()

            total += y.size(0)
            # 恢复训练模式，准备下一 batch（因循环内会再次调用 model.train()）
            model.train()

        results['fgsm_acc'].append(correct_fgsm / total)
        results['pgd_acc'].append(correct_pgd / total)
        print(f"  eps={eps:.2f} | FGSM Acc: {correct_fgsm/total:.4f} | PGD Acc: {correct_pgd/total:.4f}")
    return results

def main():
    device = DEVICE
    (_, _), (_, _), (X_test, y_test), input_dim, num_classes, _ = \
        load_target_data_with_val(random_state=RANDOM_SEED, save_artifacts=False)
    test_loader = DataLoader(IDSStreamDataset(X_test, y_test),
                             batch_size=BATCH_SIZE, shuffle=False)

    models_to_test = [
        ("HTL-UAV-IDS", "HTL-UAV-IDS.pth", HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes)),
        ("MLP", "MLP_baseline.pth", VanillaMLP(input_dim, num_classes)),
        ("LSTM", "LSTM_baseline.pth", LSTMBaseline(input_dim, 64, num_classes)),
        ("MobileNet1D", "MobileNet1D_baseline.pth", MobileNet1D(input_dim, num_classes)),
    ]

    epsilons = [0.0, 0.05, 0.1, 0.2, 0.3]
    all_results = {}

    for name, weight_file, model in models_to_test:
        weight_path = os.path.join(WEIGHTS_DIR, weight_file)
        if not os.path.exists(weight_path):
            print(f"跳过 {name}：权重文件不存在")
            continue
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.to(device)
        # 初始置为训练模式（攻击函数内部会再设，但无妨）
        model.train()
        print(f"\n=== {name} 对抗鲁棒性评估 ===")
        res = evaluate_adversarial(model, test_loader, device, epsilons)
        all_results[name] = res
        model.eval()  # 完成后恢复

    # 绘图保持不变...
    plt.figure(figsize=(10, 6))
    colors = {'HTL-UAV-IDS': '#e74c3c', 'MLP': '#3498db',
              'LSTM': '#2ecc71', 'MobileNet1D': '#f39c12'}
    for name, res in all_results.items():
        plt.plot(epsilons, res['fgsm_acc'], 'o-', color=colors.get(name, 'black'),
                 label=f'{name} FGSM')
        plt.plot(epsilons, res['pgd_acc'], 's--', color=colors.get(name, 'black'),
                 label=f'{name} PGD')
    plt.xlabel('Perturbation Strength ε')
    plt.ylabel('Accuracy')
    plt.title('Adversarial Robustness Comparison (Test Set)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, 'adversarial_comparison.pdf'), dpi=300)
    plt.savefig(os.path.join(RESULTS_DIR, 'adversarial_comparison.png'), dpi=300)
    plt.close()
    print("\n对比图表已保存至 results/adversarial_comparison.pdf")

    df_data = {'epsilon': epsilons}
    for name, res in all_results.items():
        df_data[f'{name}_FGSM'] = res['fgsm_acc']
        df_data[f'{name}_PGD'] = res['pgd_acc']
    df = pd.DataFrame(df_data)
    df.to_csv(os.path.join(RESULTS_DIR, 'adversarial_comparison.csv'), index=False)

if __name__ == "__main__":
    main()
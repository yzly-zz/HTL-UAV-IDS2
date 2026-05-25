# scripts/evaluate_adversarial.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.data_engine.dataset import IDSStreamDataset
from src.models.hda_1dcnn import HTL_UAV_IDS

def fgsm_attack(model, x, y, eps):
    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad()
    loss.backward()
    perturbed = x + eps * x.grad.sign()
    return torch.clamp(perturbed, -3, 3)

def pgd_attack(model, x, y, eps, alpha=0.01, steps=5):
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

def main():
    print("=== 多分类对抗鲁棒性评估（测试集） ===")
    # 使用固定随机种子加载数据，不保存产物
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, class_names = \
        load_target_data_with_val(random_state=42, save_artifacts=False)

    test_loader = DataLoader(IDSStreamDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    weight_path = os.path.join(WEIGHTS_DIR, "HTL-UAV-IDS.pth")
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"模型权重不存在: {weight_path}")

    model = HTL_UAV_IDS(input_dim, SHARED_DIM, num_classes).to(DEVICE)
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    model.eval()

    epsilons = [0.0, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3]
    acc_fgsm, acc_pgd = [], []

    for eps in epsilons:
        correct_fgsm = correct_pgd = total = 0
        for x, y in test_loader:
            x, y = x.to(DEVICE).float(), y.to(DEVICE).long()
            total += y.size(0)

            x_adv = fgsm_attack(model, x, y, eps)
            with torch.no_grad():
                pred = model(x_adv).argmax(dim=1)
                correct_fgsm += (pred == y).sum().item()

            x_adv = pgd_attack(model, x, y, eps)
            with torch.no_grad():
                pred = model(x_adv).argmax(dim=1)
                correct_pgd += (pred == y).sum().item()

        acc_fgsm.append(correct_fgsm / total)
        acc_pgd.append(correct_pgd / total)
        print(f"ε={eps:.2f} | FGSM Acc: {acc_fgsm[-1]:.4f} | PGD Acc: {acc_pgd[-1]:.4f}")

    plt.figure(figsize=(7, 5))
    plt.plot(epsilons, acc_fgsm, 'o-', color='#e74c3c', linewidth=2, label='FGSM')
    plt.plot(epsilons, acc_pgd, 's-', color='#3498db', linewidth=2, label='PGD (5 steps)')
    plt.axhline(y=acc_fgsm[0], color='gray', linestyle='--', alpha=0.5, label=f'Clean Acc = {acc_fgsm[0]:.3f}')
    plt.xlabel('Perturbation Strength ε')
    plt.ylabel('Accuracy')
    plt.title(f'Adversarial Robustness ({num_classes}-class)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, 'adversarial_robustness.pdf'), dpi=300)
    plt.savefig(os.path.join(RESULTS_DIR, 'adversarial_robustness.png'), dpi=300)
    plt.close()
    print(f"对抗鲁棒性曲线已保存至 {os.path.join(RESULTS_DIR, 'adversarial_robustness.pdf')}")

if __name__ == "__main__":
    main()
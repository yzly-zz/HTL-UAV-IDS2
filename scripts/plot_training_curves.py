# scripts/plot_training_curves.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# ---------- 源域预训练曲线 ----------
src_log = os.path.join(RESULTS_DIR, "source_pretrain_log.csv")
if os.path.exists(src_log):
    df = pd.read_csv(src_log)
    ax1 = axes[0]
    ax1.plot(df['epoch'], df['train_loss'], 'b-', label='Train Loss')
    ax1.plot(df['epoch'], df['val_loss'], 'r-', label='Val Loss')
    ax1.set_ylabel('Loss')
    ax1.set_title('Pre-training on ToN-IoT')
    ax2 = ax1.twinx()
    ax2.plot(df['epoch'], df['train_acc'], 'b--', label='Train Acc')
    ax2.plot(df['epoch'], df['val_acc'], 'r--', label='Val Acc')
    ax2.set_ylabel('Accuracy')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
else:
    axes[0].text(0.5, 0.5, 'Log file not found.\nEnable log_csv in pretrain.py and re-run.',
                 ha='center', va='center', transform=axes[0].transAxes, fontsize=12)
    axes[0].set_title('Pre-training on ToN-IoT (data missing)')

# ---------- 目标域微调曲线 ----------
tgt_log = os.path.join(RESULTS_DIR, "finetune_log.csv")
if os.path.exists(tgt_log):
    df = pd.read_csv(tgt_log)
    ax1 = axes[1]
    ax1.plot(df['epoch'], df['train_loss'], 'b-', label='Train Loss')
    ax1.plot(df['epoch'], df['val_loss'], 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Fine-tuning on UAV-NIDD')
    ax2 = ax1.twinx()
    ax2.plot(df['epoch'], df['train_acc'], 'b--', label='Train Acc')
    ax2.plot(df['epoch'], df['val_acc'], 'r--', label='Val Acc')
    ax2.set_ylabel('Accuracy')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
else:
    axes[1].text(0.5, 0.5, 'Log file not found.\nEnable log_csv in finetune.py and re-run.',
                 ha='center', va='center', transform=axes[1].transAxes, fontsize=12)
    axes[1].set_title('Fine-tuning on UAV-NIDD (data missing)')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.pdf'))
plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'))
plt.close()
print("训练曲线已保存至 results/training_curves.pdf")
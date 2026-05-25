# scripts/train_ablations.py
import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from config import *
from src.data_engine.loader import load_target_data_with_val
from src.models.hda_1dcnn import HTL_UAV_IDS, HTL_noProj, HTL_stdConv
from src.training.trainer import IDSTrainer, load_pretrained_backbone

SEEDS = [42]
BEST_WEIGHTS_DIR = WEIGHTS_DIR

def run_ablation(seed, name, model_class, pretrained_path,
                 use_pretrain, freeze_backbone, lr, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # load target data (fix split by RANDOM_SEED)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), input_dim, num_classes, _ = \
        load_target_data_with_val(random_state=RANDOM_SEED, save_artifacts=False)
    # 注意：save_artifacts=False，避免覆盖已保存的特征名列表

    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
                            batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)),
                             batch_size=BATCH_SIZE, shuffle=False)

    model = model_class(input_dim, SHARED_DIM, num_classes).to(DEVICE)
    if use_pretrain and pretrained_path and os.path.exists(pretrained_path):
        load_pretrained_backbone(model, pretrained_path, DEVICE)
    if freeze_backbone and use_pretrain:
        for p in model.backbone.parameters():
            p.requires_grad = False

    total_params = sum(p.numel() for p in model.parameters())
    log_file = os.path.join(RESULTS_DIR, f"ablation_{name}_seed{seed}.csv")

    trainer = IDSTrainer(model, f"ablation_{name}_seed{seed}", lr=lr, epochs=epochs, log_csv=log_file)
    trainer.fit(train_loader, val_loader)

    res = trainer.evaluate(test_loader)
    return {'accuracy': res['accuracy'], 'f1': res['f1'], 'params': total_params,
            'val_acc': trainer.best_val_acc}

def main():
    pretrained_path = os.path.join(WEIGHTS_DIR, f"{SOURCE_PRETRAIN_NAME}.pth")
    if not os.path.exists(pretrained_path):
        print("⚠ 预训练权重不存在，请先运行 pretrain.py")

    variants = [
        ("HTL-UAV-IDS",  HTL_UAV_IDS,  True,  True,  FINETUNE_LR, FINETUNE_EPOCHS),
        ("HTL-noProj",   HTL_noProj,   True,  True,  FINETUNE_LR, FINETUNE_EPOCHS),
        ("HTL-noFreeze", HTL_UAV_IDS,  True,  False, FINETUNE_LR, FINETUNE_EPOCHS),
        ("HTL-stdConv",  HTL_stdConv,  False, False, LR,           EPOCHS),
        ("HTL-Scratch",  HTL_UAV_IDS,  False, False, LR,           EPOCHS),
    ]

    all_results = []
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    for name, model_class, use_pretrain, freeze, lr, epochs in variants:
        seed_accs, seed_f1s = [], []
        best_val_acc = -1
        best_state = None
        for seed in SEEDS:
            res = run_ablation(seed, name, model_class, pretrained_path,
                               use_pretrain, freeze, lr, epochs)
            seed_accs.append(res['accuracy'])
            seed_f1s.append(res['f1'])
            # 选择验证集准确率最高的模型
            if res['val_acc'] is not None and res['val_acc'] > best_val_acc:
                best_val_acc = res['val_acc']
                # 加载该种子下的最佳权重（trainer.fit 已保存为 ablation_{name}_seed{seed}.pth）
                best_ckpt = os.path.join(WEIGHTS_DIR, f"ablation_{name}_seed{seed}.pth")
                if os.path.exists(best_ckpt):
                    best_state = torch.load(best_ckpt, map_location='cpu')

        # 保存最终模型（统一名称）
        final_name = name + ".pth"   # e.g. HTL-noProj.pth, HTL-noFreeze.pth, HTL-stdConv.pth, HTL-Scratch.pth
        if best_state is not None:
            torch.save(best_state, os.path.join(WEIGHTS_DIR, final_name))
            print(f"消融变体 {name} 最佳权重已保存为 {final_name}")
        all_results.append({
            'Model': name,
            'Accuracy_mean': np.mean(seed_accs),
            'Accuracy_std': np.std(seed_accs),
            'F1_mean': np.mean(seed_f1s),
            'F1_std': np.std(seed_f1s),
            'Parameters': res['params']
        })

    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(RESULTS_DIR, "ablation_summary.csv"), index=False)
    print("\n消融实验汇总已保存。")

if __name__ == "__main__":
    main()
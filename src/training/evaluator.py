# ===== src/training/evaluator.py =====
import torch
import numpy as np
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

class IDSEvaluator:
    def __init__(self, model, device='cpu', num_classes=2):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.num_classes = num_classes

    def evaluate(self, data_loader):
        """返回多分类指标字典，包含准确的每样本推理延迟"""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        total_time = 0.0
        total_samples = 0

        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device).long()
                start = time.perf_counter()
                outputs = self.model(inputs)
                total_time += (time.perf_counter() - start)
                total_samples += inputs.size(0)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

        try:
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        except Exception:
            auc = 0.0

        cm = confusion_matrix(all_labels, all_preds)

        # 修正：每样本平均延迟
        avg_latency_ms = (total_time / total_samples) * 1000 if total_samples > 0 else 0.0

        return {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'auc': auc,
            'confusion_matrix': cm,
            'avg_latency_ms': avg_latency_ms
        }
# src/training/trainer.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import csv
import numpy as np
from config import WEIGHTS_DIR, DEVICE, LR, EPOCHS


# ==================== Focal Loss ====================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ==================== Mixup ====================
def mixup_data(x, y, alpha=0.2, device='cpu'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ==================== 原始 IDSTrainer（已启用 AMP）====================
class IDSTrainer:
    def __init__(self, model, model_name, lr=LR, epochs=EPOCHS,
                 device=DEVICE, weight_decay=1e-4,
                 scheduler_step=20, scheduler_gamma=0.5,
                 patience=None, log_csv=None):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.epochs = epochs
        self.patience = patience
        self.log_file = log_csv

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = StepLR(
            self.optimizer, step_size=scheduler_step, gamma=scheduler_gamma
        ) if scheduler_step else None

        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.early_stop_counter = 0

        # 混合精度 scaler
        self.scaler = GradScaler(enabled=(device.type == 'cuda'))

    def _compute_metrics(self, loader):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(self.device).float()
                targets = targets.to(self.device).long()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == targets).sum().item()
                total += inputs.size(0)
        avg_loss = total_loss / total if total > 0 else 0.0
        acc = correct / total if total > 0 else 0.0
        return avg_loss, acc

    def fit(self, train_loader, val_loader=None):
        print(f"\n训练 {self.model_name}，epochs={self.epochs}，设备={self.device}")
        history = []
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            loop = tqdm(train_loader,
                        desc=f'Epoch {epoch}/{self.epochs} [Train]',
                        leave=False)
            for inputs, targets in loop:
                inputs = inputs.to(self.device).float()
                targets = targets.to(self.device).long()
                self.optimizer.zero_grad()

                # 混合精度前向
                with autocast(enabled=(self.device.type == 'cuda')):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)

                # 梯度缩放 + 反向
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                train_loss += loss.item() * inputs.size(0)
                _, pred = torch.max(outputs, 1)
                train_correct += (pred == targets).sum().item()
                train_total += inputs.size(0)
                loop.set_postfix(loss=loss.item())

            avg_train_loss = train_loss / train_total
            train_acc = train_correct / train_total

            if val_loader is not None:
                val_loss, val_acc = self._compute_metrics(val_loader)
                print(f"Epoch {epoch:3d} | "
                      f"Train Loss: {avg_train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val Acc: {val_acc:.4f}")
            else:
                val_loss = None
                val_acc = None
                print(f"Epoch {epoch:3d} | "
                      f"Train Loss: {avg_train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f}")

            history.append((epoch, avg_train_loss, train_acc,
                            val_loss if val_loss is not None else 0.0,
                            val_acc if val_acc is not None else 0.0))

            if self.scheduler:
                self.scheduler.step()

            # 早停与保存
            if val_loss is not None:
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_val_acc = val_acc
                    self.best_epoch = epoch
                    self.early_stop_counter = 0
                    self.save_checkpoint(self.model_name + '.pth')
                    print(f"  => 最佳模型 (Val Acc={val_acc:.4f})")
                else:
                    self.early_stop_counter += 1
                    if self.patience and self.early_stop_counter >= self.patience:
                        print(f"早停于 epoch {epoch}")
                        break
            else:
                if epoch % 10 == 0 or epoch == self.epochs:
                    self.save_checkpoint(self.model_name + '.pth')

        # 加载最佳模型
        if val_loader is not None:
            print(f"加载 epoch {self.best_epoch} 最佳模型 "
                  f"(Val Acc={self.best_val_acc:.4f})")
            self.load_checkpoint(self.model_name + '.pth')
        else:
            self.load_checkpoint(self.model_name + '.pth')
            print("无验证集，使用最终模型")

        if self.log_file is not None:
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'train_loss', 'train_acc',
                                 'val_loss', 'val_acc'])
                writer.writerows(history)
        return history

    def save_checkpoint(self, filename):
        save_path = os.path.join(WEIGHTS_DIR, filename)
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        torch.save(self.model.state_dict(), save_path)

    def load_checkpoint(self, filename):
        load_path = os.path.join(WEIGHTS_DIR, filename)
        if os.path.exists(load_path):
            state_dict = torch.load(load_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)
        else:
            raise FileNotFoundError(f"模型文件不存在: {load_path}")

    def evaluate(self, test_loader):
        from sklearn.metrics import accuracy_score, f1_score
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device).float()
                outputs = self.model(inputs)
                _, pred = torch.max(outputs, 1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(targets.numpy()
                                  if not isinstance(targets, torch.Tensor)
                                  else targets.cpu().numpy())
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        return {'accuracy': acc, 'f1': f1}


# ==================== 增强版 Trainer（已启用 AMP）====================
class EnhancedTrainer:
    def __init__(self, model, model_name,
                 head_lr=1e-4, backbone_lr=1e-5, projector_lr=1e-4,
                 epochs=30, device=DEVICE, weight_decay=1e-4,
                 focal_gamma=2.0, mixup_alpha=0.2,
                 class_weights=None, t_max=20):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.epochs = epochs
        self.mixup_alpha = mixup_alpha

        self.criterion = FocalLoss(gamma=focal_gamma, weight=class_weights)

        params = [
            {'params': model.projector.parameters(), 'lr': projector_lr},
            {'params': model.backbone.parameters(), 'lr': backbone_lr},
            {'params': model.classifier.parameters(), 'lr': head_lr},
        ]
        self.optimizer = optim.AdamW(params, weight_decay=weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=t_max)

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.log_file = None

        # 混合精度 scaler
        self.scaler = GradScaler(enabled=(device.type == 'cuda'))

    def _compute_metrics(self, loader):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(self.device).float()
                targets = targets.to(self.device).long()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == targets).sum().item()
                total += inputs.size(0)
        avg_loss = total_loss / total if total > 0 else 0.0
        acc = correct / total if total > 0 else 0.0
        return avg_loss, acc

    def fit(self, train_loader, val_loader=None):
        print(f"\n增强训练 {self.model_name}，epochs={self.epochs}，"
              f"设备={self.device}")
        history = []
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            loop = tqdm(train_loader,
                        desc=f'Epoch {epoch}/{self.epochs} [Train]',
                        leave=False)
            for inputs, targets in loop:
                inputs = inputs.to(self.device).float()
                targets = targets.to(self.device).long()

                if self.mixup_alpha > 0:
                    inputs, targets_a, targets_b, lam = mixup_data(
                        inputs, targets, self.mixup_alpha, self.device)
                    self.optimizer.zero_grad()
                    with autocast(enabled=(self.device.type == 'cuda')):
                        outputs = self.model(inputs)
                        loss = mixup_criterion(self.criterion, outputs,
                                               targets_a, targets_b, lam)
                else:
                    self.optimizer.zero_grad()
                    with autocast(enabled=(self.device.type == 'cuda')):
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, targets)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                train_loss += loss.item() * inputs.size(0)
                _, pred = torch.max(outputs, 1)
                if self.mixup_alpha > 0:
                    train_correct += (lam * pred.eq(targets_a).float() +
                                      (1 - lam) * pred.eq(targets_b).float()
                                      ).sum().item()
                else:
                    train_correct += pred.eq(targets).sum().item()
                train_total += inputs.size(0)
                loop.set_postfix(loss=loss.item())

            avg_train_loss = train_loss / train_total
            train_acc = train_correct / train_total

            if val_loader is not None:
                val_loss, val_acc = self._compute_metrics(val_loader)
                print(f"Epoch {epoch:3d} | "
                      f"Train Loss: {avg_train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val Acc: {val_acc:.4f}")
            else:
                val_loss, val_acc = None, None
                print(f"Epoch {epoch:3d} | "
                      f"Train Loss: {avg_train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f}")

            history.append((epoch, avg_train_loss, train_acc,
                            val_loss if val_loss is not None else 0.0,
                            val_acc if val_acc is not None else 0.0))

            self.scheduler.step()

            if val_acc is not None and val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.save_checkpoint(self.model_name + '.pth')
                print(f"  => 最佳模型 (Val Acc={val_acc:.4f})")

        if val_loader is not None:
            self.load_checkpoint(self.model_name + '.pth')
            print(f"加载 epoch {self.best_epoch} 最佳模型")
        else:
            self.load_checkpoint(self.model_name + '.pth')

        if self.log_file:
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'train_loss', 'train_acc',
                                 'val_loss', 'val_acc'])
                writer.writerows(history)
        return history

    def save_checkpoint(self, filename):
        save_path = os.path.join(WEIGHTS_DIR, filename)
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        torch.save(self.model.state_dict(), save_path)

    def load_checkpoint(self, filename):
        load_path = os.path.join(WEIGHTS_DIR, filename)
        state_dict = torch.load(load_path, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=False)

    def evaluate(self, test_loader):
        from sklearn.metrics import accuracy_score, f1_score
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device).float()
                outputs = self.model(inputs)
                _, pred = torch.max(outputs, 1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(targets.cpu().numpy()
                                  if not isinstance(targets, torch.Tensor)
                                  else targets.cpu().numpy())
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        return {'accuracy': acc, 'f1': f1}


# ==================== 工具函数 ====================
def load_pretrained_backbone(model, pretrained_path, device='cpu'):
    pretrained_dict = torch.load(pretrained_path, map_location=device)
    backbone_dict = {k[len('backbone.'):]: v
                     for k, v in pretrained_dict.items()
                     if k.startswith('backbone.')}
    if len(backbone_dict) == 0:
        backbone_dict = pretrained_dict
    model.backbone.load_state_dict(backbone_dict, strict=False)
    print(f"[预训练] 加载 backbone 参数 {len(backbone_dict)} 个")
"""
时序模型微调完整示例

包含：
1. 模型加载与层级冻结
2. 微调策略实现
3. 训练循环与早停
4. 模型评估
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple, Dict
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


# ============= 简单的LSTM时序模型 =============
class LSTMTimeSeriesModel(nn.Module):
    """LSTM时序预测模型"""

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, output_size: int = 1, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 编码器
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # 解码器
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        # 预测头
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        lstm_out, (h, c) = self.encoder(x)
        # lstm_out shape: (batch_size, seq_len, hidden_size)

        # 使用最后的隐状态初始化解码器
        decoder_out, _ = self.decoder(lstm_out[:, -1:, :])
        # decoder_out shape: (batch_size, 1, hidden_size)

        out = self.head(decoder_out)
        # out shape: (batch_size, 1, output_size)

        return out.squeeze(-1)


# ============= Transformer时序模型 =============
class TransformerTimeSeriesModel(nn.Module):
    """Transformer时序预测模型"""

    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, output_size: int = 1, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        # 线性投影到d_model维度
        self.input_projection = nn.Linear(input_size, d_model)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 预测头
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size)
        )

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        x = self.transformer_encoder(x)  # (batch_size, seq_len, d_model)
        x = x[:, -1, :]  # 取最后一个时间步 (batch_size, d_model)
        out = self.head(x)  # (batch_size, output_size)
        return out.squeeze(-1)


# ============= 微调管理器 =============
class FineTuneManager:
    """微调管理器"""

    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.history = defaultdict(list)

    def freeze_encoder(self):
        """冻结编码器"""
        print("[冻结编码器]")
        for param in self.model.encoder.parameters():
            param.requires_grad = False

        # 统计参数
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")

    def unfreeze_encoder(self):
        """解冻编码器"""
        print("[解冻编码器]")
        for param in self.model.encoder.parameters():
            param.requires_grad = True

        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")

    def freeze_layers_except_last_n(self, n: int = 2):
        """冻结除了最后n层外的所有层"""
        print(f"[冻结除最后{n}层外的所有层]")

        all_params = list(self.model.parameters())
        for param in all_params[:-n]:
            param.requires_grad = False

        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")

    def get_optimizer(self, lr: float = 1e-4, weight_decay: float = 1e-4):
        """获取优化器"""
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        print(f"[优化器] AdamW | lr={lr} | weight_decay={weight_decay}")
        return optimizer

    def train_epoch(self, train_loader: DataLoader, criterion,
                   optimizer, grad_clip: float = 1.0) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        for X, y in train_loader:
            X = X.to(self.device)
            y = y.to(self.device)

            optimizer.zero_grad()
            pred = self.model(X)
            loss = criterion(pred, y)
            loss.backward()

            # 梯度裁剪
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

            optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def evaluate(self, val_loader: DataLoader, criterion) -> float:
        """验证"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(self.device)
                y = y.to(self.device)
                pred = self.model(X)
                loss = criterion(pred, y)
                total_loss += loss.item()

        return total_loss / len(val_loader)

    def predict(self, X: torch.Tensor) -> np.ndarray:
        """预测"""
        self.model.eval()
        X = X.to(self.device)

        with torch.no_grad():
            pred = self.model(X)

        return pred.cpu().numpy()

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
             num_epochs: int = 50, lr: float = 1e-4,
             patience: int = 10, finetune_strategy: str = 'full') -> Dict:
        """
        完整训练过程

        Args:
            finetune_strategy: 'full' (全量), 'layer_wise' (层级), 'adapter' (适配器)
        """
        print(f"\n{'='*60}")
        print(f"开始微调 | 策略: {finetune_strategy} | 轮次: {num_epochs}")
        print(f"{'='*60}\n")

        # 应用微调策略
        if finetune_strategy == 'full':
            self.unfreeze_encoder()
        elif finetune_strategy == 'layer_wise':
            self.freeze_encoder()
        elif finetune_strategy == 'adapter':
            self.freeze_encoder()
        else:
            raise ValueError(f"未知的微调策略: {finetune_strategy}")

        optimizer = self.get_optimizer(lr=lr)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0

        for epoch in range(num_epochs):
            # 层级微调：分阶段解冻
            if finetune_strategy == 'layer_wise':
                if epoch == 5:
                    print(f"\n[Epoch {epoch}] 解冻最后4层")
                    self.freeze_layers_except_last_n(4)
                    optimizer = self.get_optimizer(lr=lr)
                elif epoch == 15:
                    print(f"\n[Epoch {epoch}] 完全解冻")
                    self.unfreeze_encoder()
                    optimizer = self.get_optimizer(lr=lr * 0.1)

            train_loss = self.train_epoch(train_loader, criterion, optimizer)
            val_loss = self.evaluate(val_loader, criterion)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)

            if (epoch + 1) % max(1, num_epochs // 10) == 0:
                print(f"Epoch {epoch+1:3d}/{num_epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_epoch = epoch
                # 保存最佳模型
                self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n✓ 早停! (Epoch {best_epoch+1}达到最佳性能)")
                    break

            # 学习率衰减
            if (epoch + 1) % 10 == 0:
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= 0.9

        # 加载最佳模型
        self.model.load_state_dict(self.best_model_state)

        print(f"\n{'='*60}")
        print(f"微调完成! 最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch+1})")
        print(f"{'='*60}\n")

        return {
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'history': dict(self.history)
        }

    def plot_training_history(self):
        """绘制训练历史"""
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.history['train_loss'], label='Train Loss', marker='o')
        plt.plot(self.history['val_loss'], label='Val Loss', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        best_epoch = np.argmin(self.history['val_loss'])
        plt.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch: {best_epoch+1}')
        plt.plot(self.history['val_loss'], label='Val Loss', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Val Loss')
        plt.title('Validation Loss (Early Stopping)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ============= 评估函数 =============
def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """计算评估指标"""
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-7))) * 100

    # R² score
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-7))

    # 方向准确率
    if len(y_true) > 1:
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        da = np.mean(true_direction == pred_direction)
    else:
        da = 0

    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'R²': r2,
        'DA': da
    }


# ============= 使用示例 =============
if __name__ == "__main__":
    print("\n" + "="*60)
    print("时序模型微调示例")
    print("="*60 + "\n")

    # 1. 生成示例数据
    print("[步骤1] 生成示例数据...")
    np.random.seed(42)
    torch.manual_seed(42)

    # 生成时序数据
    n_samples = 800
    lookback = 96
    lookforward = 24
    input_size = 7
    output_size = 1

    X_train = torch.randn(int(n_samples * 0.6), lookback, input_size)
    y_train = torch.randn(int(n_samples * 0.6), output_size)

    X_val = torch.randn(int(n_samples * 0.2), lookback, input_size)
    y_val = torch.randn(int(n_samples * 0.2), output_size)

    X_test = torch.randn(int(n_samples * 0.2), lookback, input_size)
    y_test = torch.randn(int(n_samples * 0.2), output_size)

    print(f"✓ 数据生成完成")
    print(f"  训练集: {X_train.shape}")
    print(f"  验证集: {X_val.shape}")
    print(f"  测试集: {X_test.shape}\n")

    # 2. 创建DataLoader
    print("[步骤2] 创建数据加载器...")
    batch_size = 32
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size)
    print(f"✓ DataLoader创建完成\n")

    # 3. 创建模型
    print("[步骤3] 初始化模型...")
    model = LSTMTimeSeriesModel(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=output_size,
        dropout=0.2
    )
    print(f"✓ LSTM模型创建完成")
    print(f"  总参数数: {sum(p.numel() for p in model.parameters()):,}\n")

    # 4. 创建微调管理器
    print("[步骤4] 初始化微调管理器...")
    manager = FineTuneManager(model)
    print(f"✓ 微调管理器创建完成\n")

    # 5. 运行微调
    print("[步骤5] 执行微调...")

    # 尝试不同的微调策略
    strategies = ['layer_wise']  # 改为 ['full', 'layer_wise', 'adapter'] 测试所有策略

    for strategy in strategies:
        print(f"\n\n{'='*60}")
        print(f"微调策略: {strategy.upper()}")
        print(f"{'='*60}")

        # 重新初始化模型
        model = LSTMTimeSeriesModel(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            output_size=output_size,
            dropout=0.2
        )
        manager = FineTuneManager(model)

        # 训练
        results = manager.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=30,
            lr=1e-3,
            patience=8,
            finetune_strategy=strategy
        )

        # 6. 模型评估
        print(f"[步骤6] 模型评估...")
        y_pred_train = manager.predict(X_train)
        y_pred_val = manager.predict(X_val)
        y_pred_test = manager.predict(X_test)

        train_metrics = calculate_metrics(y_train.numpy(), y_pred_train)
        val_metrics = calculate_metrics(y_val.numpy(), y_pred_val)
        test_metrics = calculate_metrics(y_test.numpy(), y_pred_test)

        print(f"\n{'='*60}")
        print(f"评估指标 - {strategy.upper()}")
        print(f"{'='*60}")

        print("\n训练集指标:")
        for metric, value in train_metrics.items():
            print(f"  {metric:6s}: {value:.6f}")

        print("\n验证集指标:")
        for metric, value in val_metrics.items():
            print(f"  {metric:6s}: {value:.6f}")

        print("\n测试集指标:")
        for metric, value in test_metrics.items():
            print(f"  {metric:6s}: {value:.6f}")

    print("\n" + "="*60)
    print("微调完成!")
    print("="*60)

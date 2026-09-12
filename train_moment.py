import os
import time

import numpy as np
import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    load_dataset,
    make_loader,
    regression_metrics,
    save_scaler,
    set_seed,
)
from anti_lag_loss import AntiLagLoss

MODEL_NAME = "AutonLab/MOMENT-1-base"
BATCH_SIZE = 32
HEAD_DROPOUT = 0.2
N_CHANNELS = 19
SEED = 42
LEARNING_RATE = 5e-4
NUM_EPOCHS = 50
EARLY_STOP_PATIENCE = 10


class NonLinearHead(torch.nn.Module):
    """非线性预测头：基于 MOMENT encoder embeddings"""
    def __init__(self, in_features: int, horizon: int, n_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.n_channels = n_channels
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(HEAD_DROPOUT),
            torch.nn.Linear(hidden_dim, horizon),
        )

    def forward(self, x, input_mask=None):
        # x: (batch, n_channels, n_patches, d_model)
        f = x.reshape(x.shape[0], -1)  # (batch, n_channels * n_patches * d_model)
        out = self.net(f)  # (batch, horizon)
        return out.unsqueeze(1).repeat(1, self.n_channels, 1)  # (batch, n_channels, horizon)


def create_model(horizon: int = HORIZON):
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        MODEL_NAME,
        model_kwargs={
            "task_name": "forecasting",
            "forecast_horizon": horizon,
            "head_dropout": HEAD_DROPOUT,
            "freeze_encoder": True,  # 冻结 encoder
            "freeze_embedder": True,
            "freeze_head": False,
        },
    )
    model.init()

    # 计算输入维度
    n_patches = INPUT_LEN // model.patch_len
    in_features = N_CHANNELS * n_patches * model.config.d_model
    print(f"Model: n_patches={n_patches}, in_features={in_features}", flush=True)

    # 替换为非线性 head
    model.head = NonLinearHead(in_features, horizon, N_CHANNELS)
    return model


@torch.no_grad()
def extract_embeddings(model, pair, device):
    from momentfm.utils.masking import Masking

    model.eval()
    try:
        model.encoder.gradient_checkpointing_disable()
    except AttributeError:
        pass

    loader = make_loader(pair, BATCH_SIZE)
    embs = []
    n_channels = pair[0].shape[1]

    for x, _ in loader:
        x = x.to(device)
        mask = torch.ones(x.shape[0], x.shape[2], device=device)
        x_n = model.normalizer(x=x, mask=mask, mode="norm")
        x_n = torch.nan_to_num(x_n, nan=0, posinf=0, neginf=0)
        x_tok = model.tokenizer(x=x_n)
        enc_in = model.patch_embedding(x_tok, mask=torch.ones_like(mask))
        n_patches = enc_in.shape[2]
        enc_in = enc_in.reshape(-1, n_patches, model.config.d_model)
        patch_mask = Masking.convert_seq_to_patch_view(mask, model.patch_len)
        attention_mask = patch_mask.repeat_interleave(n_channels, dim=0)
        out = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
        enc_out = out.last_hidden_state.reshape(-1, n_channels, n_patches, model.config.d_model)
        embs.append(enc_out.cpu())

    return torch.cat(embs)


def get_embeddings(model, data, device):
    os.makedirs("checkpoints", exist_ok=True)
    cache = os.path.join("checkpoints", f"emb_{MODEL_NAME.split('/')[-1]}_pre.npz")

    if os.path.exists(cache):
        z = np.load(cache)
        print(f"loaded cached embeddings from {cache}", flush=True)
        return torch.from_numpy(z["emb"])

    print("precomputing frozen-encoder embeddings...", flush=True)
    emb = extract_embeddings(model, data["pre"], device)
    np.savez(cache, emb=emb.numpy())
    return emb


def main():
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cpu")

    # 加载数据
    data = load_dataset()
    target_idx = data["target_idx"]
    n_pre = len(data["pre"][0])
    print(f"device: {device} channels={len(data['feature_cols'])} target_idx={target_idx} "
          f"pre={n_pre} test={len(data['test'][0])} folds={len(data['folds'])}", flush=True)
    save_scaler(data["mean"], data["std"], data["feature_cols"], target_idx, data["split_info"])

    # 创建模型（加载 MOMENT encoder）
    model = create_model().to(device)
    print(f"Model created: {sum(p.numel() for p in model.parameters() if p.requires_grad)} trainable params", flush=True)

    # 提取 embeddings（冻结 encoder）
    emb = get_embeddings(model, data, device)
    n_channels, n_patches, d_model = emb.shape[1], emb.shape[2], emb.shape[3]
    horizon = data["pre"][1].shape[2]
    print(f"Embeddings: {emb.shape}", flush=True)

    # 准备训练数据
    y_all = data["pre"][1][:, target_idx, :].numpy()  # (n_pre, horizon)
    print(f"Training data: X={emb.shape}, y={y_all.shape}", flush=True)

    # 划分训练/验证集（用 3 折交叉验证的 fold 边界）
    fold_bounds = []
    for ftr, fva in data["folds"]:
        fold_bounds.append((len(ftr[0]), len(ftr[0]) + len(fva[0])))

    # 展平 embeddings 作为特征
    X_flat = emb.reshape(n_pre, -1).numpy()  # (n_pre, n_channels * n_patches * d_model)
    print(f"Flattened features: {X_flat.shape}", flush=True)

    # 标准化特征
    X_mean = X_flat.mean(axis=0, keepdims=True)
    X_std = X_flat.std(axis=0, keepdims=True) + 1e-8
    X_norm = (X_flat - X_mean) / X_std

    # 转换为 PyTorch tensors
    X_tensor = torch.from_numpy(X_norm).float()
    y_tensor = torch.from_numpy(y_all).float()

    # 抗滞后损失函数
    criterion = AntiLagLoss(
        mse_weight=1.0,
        trend_weight=2.0,
        timing_weight=1.5,
        smooth_penalty=0.3,
        max_shift=3,
    )

    # 训练 head（用梯度下降）
    best_val_r2 = float("-inf")
    best_head_state = None
    patience_counter = 0

    print("\n=== 开始训练 Head (AntiLagLoss) ===", flush=True)
    for epoch in range(NUM_EPOCHS):
        model.head.train()
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

        # 训练（用所有数据）
        total_loss = 0
        n_batches = 0

        for i in range(0, n_pre, BATCH_SIZE):
            batch_X = X_tensor[i:i+BATCH_SIZE].to(device)
            batch_y = y_tensor[i:i+BATCH_SIZE].to(device)

            optimizer.zero_grad()
            pred = model.head.net(batch_X)
            loss, _ = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches

        # 验证（用 3 折交叉验证）
        model.head.eval()
        val_r2s = []
        for v_lo, v_hi in fold_bounds:
            with torch.no_grad():
                X_val = X_tensor[v_lo:v_hi].to(device)
                y_val = y_tensor[v_lo:v_hi].to(device)
                pred = model.head.net(X_val)
                metrics = regression_metrics(y_val.numpy(), pred.numpy())
                val_r2s.append(metrics["R2"])

        # 加权平均 R²
        fw = np.array(data["fold_weights"], dtype=float)
        fw = fw / fw.sum()
        mean_val_r2 = float(np.sum(fw * np.array(val_r2s)))

        print(f"Epoch {epoch+1}/{NUM_EPOCHS} loss={avg_loss:.4f} val_r2={mean_val_r2:.4f} "
              f"folds={['%.4f' % r for r in val_r2s]}", flush=True)

        # 早停
        if mean_val_r2 > best_val_r2:
            best_val_r2 = mean_val_r2
            best_head_state = {k: v.cpu().clone() for k, v in model.head.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}", flush=True)
                break

    # 加载最佳 head
    if best_head_state is not None:
        model.head.load_state_dict(best_head_state)
        print(f"Loaded best head with val_r2={best_val_r2:.4f}", flush=True)

    # 保存模型
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "head_state_dict": {k: v.cpu() for k, v in model.head.state_dict().items()},
        "horizon": HORIZON,
        "input_len": INPUT_LEN,
        "model_name": MODEL_NAME,
        "val_metrics": {"R2": best_val_r2},
    }, CHECKPOINT_PATH)

    # 最终评估
    training_seconds = time.time() - t_start
    print("\n=== 训练完成 ===", flush=True)
    print(f"val_r2:           {best_val_r2:.6f}", flush=True)
    print(f"training_seconds: {training_seconds:.1f}", flush=True)
    print(f"total_seconds:    {time.time() - t_start:.1f}", flush=True)
    print(f"model_name:       {MODEL_NAME}", flush=True)


if __name__ == "__main__":
    main()

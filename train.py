import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

TARGET = "游离氧化钙"
TIME_COL = "time"
INPUT_LEN = 512
HORIZON = 24
MODEL_NAME = "AutonLab/MOMENT-1-large"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "moment_fcao_head.pt")
SCALER_PATH = os.path.join(CHECKPOINT_DIR, "scaler.npz")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_series(csv_path: str):
    df = pd.read_csv(csv_path)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    feature_cols = [c for c in df.columns if c != TIME_COL]
    df[feature_cols] = df[feature_cols].ffill().bfill()
    times = df[TIME_COL].to_numpy()
    values = df[feature_cols].to_numpy(dtype=np.float32)
    target_idx = feature_cols.index(TARGET)
    return times, values, feature_cols, target_idx


def split_windows(values: np.ndarray, train_ratio=0.8, val_ratio=0.1):
    n = len(values)
    window = INPUT_LEN + HORIZON
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    def make(start_lo: int, start_hi: int):
        xs, ys = [], []
        for s in range(start_lo, start_hi + 1):
            xs.append(values[s : s + INPUT_LEN])
            ys.append(values[s + INPUT_LEN : s + window])
        return (
            torch.from_numpy(np.stack(xs)).permute(0, 2, 1).float(),
            torch.from_numpy(np.stack(ys)).permute(0, 2, 1).float(),
        )

    train = make(0, train_end - window)
    val = make(train_end - INPUT_LEN, val_end - window)
    test = make(val_end - INPUT_LEN, n - window)
    split_info = {"train_end": train_end, "val_end": val_end, "n": n}
    return train, val, test, split_info


def standardize(train, val, test):
    mean = train[0].mean(dim=(0, 2))
    std = train[0].std(dim=(0, 2)).clamp_min(1e-6)

    def norm(pair):
        x, y = pair
        return (x - mean.view(1, -1, 1)) / std.view(1, -1, 1), (
            y - mean.view(1, -1, 1)
        ) / std.view(1, -1, 1)

    return norm(train), norm(val), norm(test), mean.numpy(), std.numpy()


def create_model(horizon: int = HORIZON):
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        MODEL_NAME,
        model_kwargs={
            "task_name": "forecasting",
            "forecast_horizon": horizon,
            "head_dropout": 0.1,
            "freeze_encoder": True,
            "freeze_embedder": True,
            "freeze_head": False,
        },
    )
    model.init()
    return model


def run_epoch(model, loader, device, target_idx, criterion, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, total_count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mask = torch.ones(x.shape[0], x.shape[2], device=device)
        with torch.set_grad_enabled(training):
            out = model(x_enc=x, input_mask=mask)
            loss = criterion(out.forecast[:, target_idx, :], y[:, target_idx, :])
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * x.shape[0]
        total_count += x.shape[0]
    return total_loss / max(total_count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="fcao.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    times, values, feature_cols, target_idx = load_series(args.csv)
    train, val, test, split_info = split_windows(values)
    train, val, test, mean, std = standardize(train, val, test)
    print(
        f"channels={len(feature_cols)} target_idx={target_idx} "
        f"train={len(train[0])} val={len(val[0])} test={len(test[0])}"
    )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    np.savez(
        SCALER_PATH,
        mean=mean,
        std=std,
        feature_cols=np.array(feature_cols),
        target_idx=target_idx,
        split_info=np.array([split_info["train_end"], split_info["val_end"], split_info["n"]]),
    )

    train_loader = DataLoader(
        TensorDataset(*train), batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(TensorDataset(*val), batch_size=args.batch_size)

    model = create_model().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    criterion = torch.nn.MSELoss()

    best_val = float("inf")
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, device, target_idx, criterion, optimizer)
        val_loss = run_epoch(model, val_loader, device, target_idx, criterion)
        print(
            f"epoch {epoch:03d} train_mse={train_loss:.6f} val_mse={val_loss:.6f} "
            f"({time.time() - t0:.1f}s)"
        )
        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            head_state = {
                k: v.cpu() for k, v in model.head.state_dict().items()
            }
            torch.save(
                {
                    "head_state_dict": head_state,
                    "horizon": HORIZON,
                    "input_len": INPUT_LEN,
                    "model_name": MODEL_NAME,
                    "val_mse": best_val,
                },
                CHECKPOINT_PATH,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    print(f"best val_mse={best_val:.6f}; checkpoint -> {CHECKPOINT_PATH}")
    with open(os.path.join(CHECKPOINT_DIR, "train_summary.json"), "w") as f:
        json.dump({"best_val_mse": best_val, "horizon": HORIZON}, f, indent=2)


if __name__ == "__main__":
    main()

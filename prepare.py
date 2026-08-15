import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

TARGET = "游离氧化钙"
TIME_COL = "time"
INPUT_LEN = 512
HORIZON = 24
CSV_PATH = "fcao.csv"
TIME_BUDGET_SECONDS = 300

DEVICE = torch.device("cpu")

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "moment_fcao_head.pt")
SCALER_PATH = os.path.join(CHECKPOINT_DIR, "scaler.npz")
RESULTS_DIR = "results"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_series(csv_path: str = CSV_PATH):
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


N_FOLDS = 3


def split_folds(values: np.ndarray, n_folds: int = N_FOLDS,
                train_ratio=0.8, val_ratio=0.1):
    n = len(values)
    window = INPUT_LEN + HORIZON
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

    pre = make(0, val_end - window)
    n_pre = len(pre[0])
    val_sz = n_pre // (2 * n_folds)
    folds = []
    for i in range(n_folds):
        v_lo = n_pre - (n_folds - i) * val_sz
        v_hi = n_pre - (n_folds - i - 1) * val_sz
        folds.append(((pre[0][:v_lo], pre[1][:v_lo]), (pre[0][v_lo:v_hi], pre[1][v_lo:v_hi])))
    return folds, pre


def standardize(train, val, test):
    mean = train[0].mean(dim=(0, 2))
    std = train[0].std(dim=(0, 2)).clamp_min(1e-6)

    def norm(pair):
        x, y = pair
        return (x - mean.view(1, -1, 1)) / std.view(1, -1, 1), (
            y - mean.view(1, -1, 1)
        ) / std.view(1, -1, 1)

    return norm(train), norm(val), norm(test), mean.numpy(), std.numpy()


def fold_weights_by_volatility(folds_raw, target_idx: int):
    vols = []
    for _, fva in folds_raw:
        y = fva[1][:, target_idx, :].numpy()
        vols.append(float(y.std()))
    w = 1.0 / np.maximum(np.array(vols), 1e-6)
    w = w * len(w) / w.sum()
    return w.tolist()


def load_dataset(csv_path: str = CSV_PATH):
    times, values, feature_cols, target_idx = load_series(csv_path)
    train, val, test, split_info = split_windows(values)
    train, val, test, mean, std = standardize(train, val, test)
    folds_raw, pre_raw = split_folds(values)
    scale = lambda pair: (
        (pair[0] - torch.from_numpy(mean).view(1, -1, 1)) / torch.from_numpy(std).view(1, -1, 1),
        (pair[1] - torch.from_numpy(mean).view(1, -1, 1)) / torch.from_numpy(std).view(1, -1, 1),
    )
    folds = [(scale(ftr), scale(fva)) for ftr, fva in folds_raw]
    pre = scale(pre_raw)
    fold_weights = fold_weights_by_volatility(folds_raw, target_idx)
    return {
        "times": times,
        "values": values,
        "feature_cols": feature_cols,
        "target_idx": target_idx,
        "train": train,
        "val": val,
        "test": test,
        "folds": folds,
        "fold_weights": fold_weights,
        "pre": pre,
        "mean": mean,
        "std": std,
        "split_info": split_info,
    }


def make_loader(pair, batch_size: int, shuffle: bool = False):
    return DataLoader(TensorDataset(*pair), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_target(model, pair, target_idx, batch_size: int = 32, device=DEVICE):
    model.eval()
    loader = make_loader(pair, batch_size)
    preds = []
    for x, _ in loader:
        x = x.to(device)
        mask = torch.ones(x.shape[0], x.shape[2], device=device)
        out = model(x_enc=x, input_mask=mask)
        preds.append(out.forecast[:, target_idx, :].cpu().numpy())
    return np.concatenate(preds, axis=0)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"R2": r2, "MSE": mse, "RMSE": rmse}


def evaluate_split(model, pair, target_idx, mean, std, batch_size: int = 32, device=DEVICE):
    preds_norm = predict_target(model, pair, target_idx, batch_size, device)
    t_mean, t_std = mean[target_idx], std[target_idx]
    preds = preds_norm * t_std + t_mean
    trues = pair[1][:, target_idx, :].numpy() * t_std + t_mean
    return regression_metrics(trues, preds), preds, trues


def save_scaler(mean, std, feature_cols, target_idx, split_info):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    np.savez(
        SCALER_PATH,
        mean=mean,
        std=std,
        feature_cols=np.array(feature_cols),
        target_idx=target_idx,
        split_info=np.array(
            [split_info["train_end"], split_info["val_end"], split_info["n"]]
        ),
    )


def write_metrics(metrics: dict, path: str = os.path.join(RESULTS_DIR, "metrics.json")):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from train import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    SCALER_PATH,
    TARGET,
    create_model,
    get_device,
    load_series,
    set_seed,
    split_windows,
    standardize,
)

RESULTS_DIR = "results"


def plot_setup():
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang SC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


@torch.no_grad()
def predict(model, loader, device, target_idx):
    model.eval()
    preds = []
    for x, _ in loader:
        x = x.to(device)
        mask = torch.ones(x.shape[0], x.shape[2], device=device)
        out = model(x_enc=x, input_mask=mask)
        preds.append(out.forecast[:, target_idx, :].cpu().numpy())
    return np.concatenate(preds, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="fcao.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    plot_setup()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    times, values, feature_cols, target_idx = load_series(args.csv)
    train, val, test, split_info = split_windows(values)
    train, val, test, mean, std = standardize(train, val, test)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = create_model(horizon=ckpt.get("horizon", HORIZON)).to(device)
    model.head.load_state_dict(ckpt["head_state_dict"])

    x_test, y_test = test
    loader = DataLoader(TensorDataset(x_test, y_test), batch_size=args.batch_size)
    preds_norm = predict(model, loader, device, target_idx)

    t_mean, t_std = mean[target_idx], std[target_idx]
    preds = preds_norm * t_std + t_mean
    trues = y_test[:, target_idx, :].numpy() * t_std + t_mean

    y_true_flat = trues.reshape(-1)
    y_pred_flat = preds.reshape(-1)
    mse = float(mean_squared_error(y_true_flat, y_pred_flat))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_flat, y_pred_flat))
    metrics = {"R2": r2, "MSE": mse, "RMSE": rmse}
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    val_end = split_info["val_end"]
    n_test = len(preds)

    one_step_true = trues[:, 0]
    one_step_pred = preds[:, 0]
    t_axis = times[val_end : val_end + n_test]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(t_axis, one_step_true, label="真实值", linewidth=1.5)
    ax.plot(t_axis, one_step_pred, label="预测值", linewidth=1.2, alpha=0.85)
    ax.set_title(f"测试集 {TARGET} 一步预测对比 (R2={r2:.4f}, RMSE={rmse:.4f})")
    ax.set_xlabel("时间")
    ax.set_ylabel(TARGET)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "test_one_step_forecast.png"), dpi=150)
    plt.close(fig)

    sample_idx = np.linspace(0, n_test - 1, 3, dtype=int)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    for ax, i in zip(axes, sample_idx):
        t_win = times[val_end + i : val_end + i + HORIZON]
        hist_t = times[val_end + i - 48 : val_end + i]
        hist_v = values[val_end + i - 48 : val_end + i, target_idx]
        ax.plot(hist_t, hist_v, label="历史(近48h)", color="gray", linewidth=1)
        ax.plot(t_win, trues[i], label="真实值", marker="o", markersize=3)
        ax.plot(t_win, preds[i], label="预测值", marker="x", markersize=3)
        ax.set_title(f"24小时预测窗口 #{i}")
        ax.set_ylabel(TARGET)
        ax.legend()
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle(f"测试集 {TARGET} 24步预测示例")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "sample_forecasts.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true_flat, y_pred_flat, s=4, alpha=0.3)
    lims = [
        min(y_true_flat.min(), y_pred_flat.min()),
        max(y_true_flat.max(), y_pred_flat.max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("真实值")
    ax.set_ylabel("预测值")
    ax.set_title(f"{TARGET} 真实值 vs 预测值")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "true_vs_pred_scatter.png"), dpi=150)
    plt.close(fig)

    print(f"figures saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()

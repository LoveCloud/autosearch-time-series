import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    RESULTS_DIR,
    TARGET,
    evaluate_split,
    load_dataset,
    set_seed,
    write_metrics,
)
from train_moment import create_model


def plot_setup():
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang SC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    set_seed(42)
    plot_setup()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    data = load_dataset()
    times, values = data["times"], data["values"]
    target_idx = data["target_idx"]

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = create_model(horizon=ckpt.get("horizon", HORIZON))
    model.head.load_state_dict(ckpt["head_state_dict"])

    metrics, preds, trues = evaluate_split(
        model, data["test"], target_idx, data["mean"], data["std"],
        batch_size=args.batch_size,
    )
    write_metrics(metrics)
    print(f"test R2={metrics['R2']:.4f} MSE={metrics['MSE']:.4f} RMSE={metrics['RMSE']:.4f}")

    val_end = data["split_info"]["val_end"]
    n_test = len(preds)

    one_step_true = trues[:, 0]
    one_step_pred = preds[:, 0]
    one_step_err = one_step_pred - one_step_true
    t_axis = times[val_end : val_end + n_test]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(t_axis, one_step_true, label="真实值", linewidth=1.5)
    axes[0].plot(t_axis, one_step_pred, label="预测值", linewidth=1.2, alpha=0.85)
    axes[0].set_title(
        f"测试集 {TARGET} 一步预测对比 (R2={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f})"
    )
    axes[0].set_ylabel(TARGET)
    axes[0].legend()
    axes[1].plot(t_axis, one_step_err, color="tomato", linewidth=1)
    axes[1].axhline(0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].set_ylabel("误差(预测-真实)")
    axes[1].set_xlabel("时间")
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

    y_true_flat = trues.reshape(-1)
    y_pred_flat = preds.reshape(-1)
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

import os
import time

import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    TIME_BUDGET_SECONDS,
    evaluate_split,
    load_dataset,
    make_loader,
    save_scaler,
    set_seed,
)

MODEL_NAME = "AutonLab/MOMENT-1-small"
BATCH_SIZE = 32
LR = 1e-3
HEAD_DROPOUT = 0.1
FREEZE_ENCODER = True
FREEZE_EMBEDDER = True
EVAL_EVERY_STEPS = 10
SEED = 42


def create_model(horizon: int = HORIZON):
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        MODEL_NAME,
        model_kwargs={
            "task_name": "forecasting",
            "forecast_horizon": horizon,
            "head_dropout": HEAD_DROPOUT,
            "freeze_encoder": FREEZE_ENCODER,
            "freeze_embedder": FREEZE_EMBEDDER,
            "freeze_head": False,
        },
    )
    model.init()
    return model


def save_checkpoint(model, val_metrics):
    head_state = {k: v.cpu() for k, v in model.head.state_dict().items()}
    torch.save(
        {
            "head_state_dict": head_state,
            "horizon": HORIZON,
            "input_len": INPUT_LEN,
            "model_name": MODEL_NAME,
            "val_metrics": val_metrics,
        },
        CHECKPOINT_PATH,
    )


def main():
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cpu")

    data = load_dataset()
    target_idx = data["target_idx"]
    print(
        f"device: {device} channels={len(data['feature_cols'])} target_idx={target_idx} "
        f"train={len(data['train'][0])} val={len(data['val'][0])} test={len(data['test'][0])}"
    )
    save_scaler(
        data["mean"], data["std"], data["feature_cols"], target_idx, data["split_info"]
    )

    model = create_model().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.Adam(trainable, lr=LR)
    criterion = torch.nn.MSELoss()

    train_loader = make_loader(data["train"], BATCH_SIZE, shuffle=True)

    best_val_r2 = float("-inf")
    best_metrics = None
    num_steps = 0
    train_start = time.time()

    while True:
        for x, y in train_loader:
            if time.time() - train_start >= TIME_BUDGET_SECONDS:
                break
            x, y = x.to(device), y.to(device)
            mask = torch.ones(x.shape[0], x.shape[2], device=device)
            model.train()
            out = model(x_enc=x, input_mask=mask)
            loss = criterion(out.forecast[:, target_idx, :], y[:, target_idx, :])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            num_steps += 1

            if num_steps % EVAL_EVERY_STEPS == 0:
                val_metrics, _, _ = evaluate_split(
                    model, data["val"], target_idx, data["mean"], data["std"],
                    batch_size=BATCH_SIZE, device=device,
                )
                elapsed = time.time() - train_start
                print(
                    f"step {num_steps} val_r2={val_metrics['R2']:.4f} "
                    f"val_mse={val_metrics['MSE']:.4f} ({elapsed:.0f}s)",
                    flush=True,
                )
                if val_metrics["R2"] > best_val_r2:
                    best_val_r2 = val_metrics["R2"]
                    best_metrics = val_metrics
                    save_checkpoint(model, val_metrics)
        if time.time() - train_start >= TIME_BUDGET_SECONDS:
            break

    training_seconds = time.time() - train_start
    if best_metrics is None:
        best_metrics, _, _ = evaluate_split(
            model, data["val"], target_idx, data["mean"], data["std"],
            batch_size=BATCH_SIZE, device=device,
        )
        save_checkpoint(model, best_metrics)

    print("---")
    print(f"val_r2:           {best_metrics['R2']:.6f}")
    print(f"val_mse:          {best_metrics['MSE']:.6f}")
    print(f"val_rmse:         {best_metrics['RMSE']:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {time.time() - t_start:.1f}")
    print(f"num_steps:        {num_steps}")
    print(f"model_name:       {MODEL_NAME}")


if __name__ == "__main__":
    main()

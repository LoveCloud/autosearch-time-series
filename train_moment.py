import os
import time

import numpy as np
import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    TIME_BUDGET_SECONDS,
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


def _fold_bounds(data):
    """Return [(v_lo, v_hi, n_train)] matching prepare's cumulative walk-forward folds."""
    bounds = []
    for ftr, fva in data["folds"]:
        v_lo = len(ftr[0])
        v_hi = v_lo + len(fva[0])
        bounds.append((v_lo, v_hi, v_lo))
    return bounds


def _new_head(in_features):
    return NonLinearHead(in_features, HORIZON, N_CHANNELS)


def fit_one_fold(X_flat, y_std, bounds, k, head, t_start, fold_time_frac, seed):
    """Train `head` using ONLY fold-k train rows [0:v_lo); validate ONLY on [v_lo:v_hi).

    Feature standardization (X_mean/X_std) is estimated from the fold-train slice only
    and applied to the fold-val slice -- no transductive statistics leak.
    """
    v_lo, v_hi, n_tr = bounds[k]
    set_seed(seed)  # identical fresh init for every fold -> no cross-fold inheritance

    Xtr = X_flat[:v_lo]
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xtr_n = (Xtr - mu) / sd
    Xva_n = (X_flat[v_lo:v_hi] - mu) / sd
    ytr = y_std[:v_lo]
    yva = y_std[v_lo:v_hi]

    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    deadline = t_start + TIME_BUDGET_SECONDS * 0.9 * fold_time_frac

    best_r2, best_state, best_mse, best_rmse = float("-inf"), None, float("nan"), float("nan")
    patience, steps, epoch = 0, 0, 0
    while epoch < NUM_EPOCHS:
        epoch += 1
        head.train()
        perm = torch.randperm(n_tr)
        run_loss, nb = 0.0, 0
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            bx, by = Xtr_n[idx], ytr[idx]
            optimizer.zero_grad()
            pred = head.net(bx)
            loss = torch.nn.functional.mse_loss(pred, by)
            loss.backward()
            optimizer.step()
            run_loss += loss.item(); nb += 1; steps += 1
        head.eval()
        with torch.no_grad():
            metrics = regression_metrics(yva.numpy(), head.net(Xva_n).numpy())
        r2 = metrics["R2"]
        print(f"  [fold {k}] epoch {epoch} loss={run_loss/max(nb,1):.4f} "
              f"val_r2={r2:.4f} (train_n={n_tr} val_n={v_hi - v_lo})", flush=True)
        if r2 > best_r2:
            best_r2, best_mse, best_rmse = r2, metrics["MSE"], metrics["RMSE"]
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in head.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= EARLY_STOP_PATIENCE or time.time() > deadline:
            print(f"  [fold {k}] stop (epoch {epoch}, steps {steps})", flush=True)
            break
    del Xtr_n, Xva_n
    return {"r2": best_r2, "mse": best_mse, "rmse": best_rmse,
            "state": best_state, "steps": steps}


def main():
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cpu")

    data = load_dataset()
    target_idx = data["target_idx"]
    n_pre = len(data["pre"][0])
    print(f"device: {device} channels={len(data['feature_cols'])} target_idx={target_idx} "
          f"pre={n_pre} test={len(data['test'][0])} folds={len(data['folds'])}", flush=True)
    save_scaler(data["mean"], data["std"], data["feature_cols"], target_idx, data["split_info"])

    model = create_model().to(device)
    print(f"Model created: {sum(p.numel() for p in model.parameters() if p.requires_grad)} trainable params", flush=True)

    emb = get_embeddings(model, data, device)
    horizon = data["pre"][1].shape[2]
    print(f"Embeddings: {tuple(emb.shape)}", flush=True)

    # ---- Step 0 smoke test: fold boundaries + feature scale ----
    bounds = _fold_bounds(data)
    print(f"[smoke] pre={n_pre} fold_bounds={bounds} weights={[round(w,4) for w in data['fold_weights']]}", flush=True)
    assert n_pre == 554, f"expected 554 pre windows, got {n_pre}"
    assert bounds == [(278, 370, 278), (370, 462, 370), (462, 554, 462)], f"unexpected fold bounds {bounds}"
    assert horizon == HORIZON == 24

    # ---- Data tensors (features = flat frozen-embedding; architecture UNCHANGED for Step 1) ----
    X_flat = emb.reshape(n_pre, -1).float()          # (554, 933888)
    y_std = data["pre"][1][:, target_idx, :].float()  # (554, 24) standardized target
    t_mean, t_std = float(data["mean"][target_idx]), float(data["std"][target_idx])
    print(f"[leakfix] per-fold isolated training; X_flat={tuple(X_flat.shape)} "
          f"in_features={X_flat.shape[1]}", flush=True)

    # ---- Step 1: honest walk-forward CV, one fresh head + fold-local scaler per fold, pure MSE ----
    fw = np.array(data["fold_weights"], dtype=float); fw = fw / fw.sum()
    fold_res, total_steps = [], 0
    n_folds = len(bounds)
    for k in range(n_folds):
        head = _new_head(X_flat.shape[1])
        # cumulative even slice of the 90%-budget across folds (k=0 -> first third, ...)
        frac = (k + 1) / n_folds
        r = fit_one_fold(X_flat, y_std, bounds, k, head, t_start, frac, seed=SEED + k)
        fold_res.append(r); total_steps += r["steps"]
        del head

    w_r2 = float(np.sum(fw * np.array([r["r2"] for r in fold_res])))
    # R2 is affine-invariant; convert standardized MSE/RMSE back to raw physical units
    w_mse = float(np.sum(fw * np.array([r["mse"] for r in fold_res]))) * (t_std ** 2)
    print("\n=== Honest walk-forward CV (Step 1: leakage fixed) ===", flush=True)
    for k, r in enumerate(fold_res):
        print(f"  fold {k}: r2={r['r2']:.4f} mse_raw={r['mse'] * t_std ** 2:.5f} "
              f"rmse_raw={np.sqrt(r['mse']) * t_std:.5f} steps={r['steps']} weight={fw[k]:.3f}", flush=True)
    print(f"  weighted val_r2 = {w_r2:.4f}", flush=True)

    # ---- Deploy head: retrain on ALL pre (leak-free w.r.t. folds is impossible for deploy; this
    #      is only used by evaluate.py which does its own last-10% holdout) ----
    best = max(range(len(fold_res)), key=lambda i: fold_res[i]["r2"])
    deploy_state = fold_res[best]["state"]  # Step-1 placeholder: keep best fold head

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "head_state_dict": deploy_state,
        "horizon": HORIZON, "input_len": INPUT_LEN, "model_name": MODEL_NAME,
        "val_metrics": {"R2": w_r2},
    }, CHECKPOINT_PATH)

    training_seconds = time.time() - t_start
    print("\n---", flush=True)
    print(f"val_r2:           {w_r2:.6f}", flush=True)
    print(f"val_mse:          {w_mse:.6f}", flush=True)
    print(f"val_rmse:         {np.sqrt(w_mse):.6f}", flush=True)
    print(f"training_seconds: {training_seconds:.1f}", flush=True)
    print(f"total_seconds:    {time.time() - t_start:.1f}", flush=True)
    print(f"num_steps:        {total_steps}", flush=True)
    print(f"model_name:       {MODEL_NAME}", flush=True)


if __name__ == "__main__":
    main()

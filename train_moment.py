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
NUM_EPOCHS = 200
EARLY_STOP_PATIENCE = 15

# ---- Step 2a: explicit autoregressive branch (target channel only, no future labels) ----
#   lags mirror the GBDT baseline's proven set; features come from the 512-step input window.
AR_LAGS = [1, 2, 3, 6, 12, 24]
AR_ROLL = [6, 12, 24, 48]
AR_HIDDEN = 32
MODE = os.environ.get("MODE", "ar")  # "ar" | "emb"


class SmallMLP(torch.nn.Module):
    """Tiny low-DOF head: (B, d) -> (B, horizon). Used by the AR-only branch."""
    def __init__(self, in_dim: int, horizon: int, hidden: int = AR_HIDDEN):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, horizon),
        )

    def forward(self, x):
        return self.net(x)


def build_ar_features(data):
    """Standardized target-channel AR features from the input window only."""
    ti = data["target_idx"]
    h = data["pre"][0][:, ti, :].float()  # (n_pre, 512) standardized history
    cols = [h[:, -L] for L in AR_LAGS]
    cols += [h[:, -1] - h[:, -2], h[:, -1] - h[:, -24]]
    names = [f"lag{L}" for L in AR_LAGS] + ["d1", "d24"]
    for W in AR_ROLL:
        w = h[:, -W:]
        cols += [w.mean(dim=1), w.std(dim=1)]
        names += [f"mean{W}", f"std{W}"]
    return torch.stack(cols, dim=1), names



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


def fit_fold(X_all, y_all, bounds, k, make_net, t_start, frac, seed, lr, wd):
    """Train a fold-local net on rows [0:v_lo) ONLY; validate on [v_lo:v_hi).
    fold-local feature scaler from train rows; pure MSE; returns best state + metrics."""
    v_lo, v_hi, n_tr = bounds[k]
    set_seed(seed)
    Xtr = X_all[:v_lo]
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xtr_n = (Xtr - mu) / sd
    Xva_n = (X_all[v_lo:v_hi] - mu) / sd
    ytr, yva = y_all[:v_lo], y_all[v_lo:v_hi]

    net = make_net(X_all.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    deadline = t_start + TIME_BUDGET_SECONDS * 0.9 * frac

    best_r2, best_state, best_mse = float("-inf"), None, float("nan")
    patience, steps, epoch = 0, 0, 0
    while epoch < NUM_EPOCHS:
        epoch += 1
        net.train()
        perm = torch.randperm(n_tr)
        run_loss, nb = 0.0, 0
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(net(Xtr_n[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
            run_loss += loss.item(); nb += 1; steps += 1
        net.eval()
        with torch.no_grad():
            metrics = regression_metrics(yva.numpy(), net(Xva_n).numpy())
        r2 = metrics["R2"]
        if epoch % 10 == 1 or r2 > best_r2:
            print(f"  [fold {k}] ep{epoch} loss={run_loss/max(nb,1):.4f} val_r2={r2:.4f} "
                  f"(tr={n_tr} va={v_hi - v_lo})", flush=True)
        if r2 > best_r2:
            best_r2, best_mse = r2, metrics["MSE"]
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= EARLY_STOP_PATIENCE or time.time() > deadline:
            break
    return {"r2": best_r2, "mse": best_mse, "state": best_state, "steps": steps,
            "mu": mu, "sd": sd, "net": net, "epochs": epoch}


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

    # ---- Step 0 smoke test: fold boundaries ----
    bounds = _fold_bounds(data)
    horizon = data["pre"][1].shape[2]
    print(f"[smoke] pre={n_pre} fold_bounds={bounds} weights={[round(w,4) for w in data['fold_weights']]}", flush=True)
    assert n_pre == 554, f"expected 554 pre windows, got {n_pre}"
    assert bounds == [(278, 370, 278), (370, 462, 370), (462, 554, 462)], f"unexpected fold bounds {bounds}"
    assert horizon == HORIZON == 24

    y_std = data["pre"][1][:, target_idx, :].float()  # (554, 24) standardized target
    t_mean, t_std = float(data["mean"][target_idx]), float(data["std"][target_idx])
    fw = np.array(data["fold_weights"], dtype=float); fw = fw / fw.sum()

    # ---- Step 2a: AR-only predictor from the input window (no embeddings needed) ----
    if MODE == "ar":
        X_all, feat_names = build_ar_features(data)
        print(f"[mode=ar] AR features dim={X_all.shape[1]} names={feat_names}", flush=True)
        make_net = lambda d: SmallMLP(d, HORIZON, AR_HIDDEN)
        lr, wd = 5e-3, 1e-3
    else:
        model = create_model().to(device)
        emb = get_embeddings(model, data, device)
        X_all = emb.reshape(n_pre, -1).float()
        print(f"[mode=emb] flat embedding features dim={X_all.shape[1]}", flush=True)
        make_net = lambda d: NonLinearHead(d, HORIZON, N_CHANNELS).net
        lr, wd = LEARNING_RATE, 0.01

    fold_res, total_steps = [], 0
    n_folds = len(bounds)
    for k in range(n_folds):
        frac = (k + 1) / n_folds
        r = fit_fold(X_all, y_std, bounds, k, make_net, t_start, frac, SEED + k, lr, wd)
        fold_res.append(r); total_steps += r["steps"]

    w_r2 = float(np.sum(fw * np.array([r["r2"] for r in fold_res])))
    w_mse = float(np.sum(fw * np.array([r["mse"] for r in fold_res]))) * (t_std ** 2)

    # ---- last-value baseline for the leak-fix acceptance (AR must not be worse) ----
    # computed in the SAME standardized space as the model, so it is directly comparable.
    ti = target_idx
    lastval = data["pre"][0][:, ti, -1:].expand(-1, HORIZON).numpy()
    lv = [regression_metrics(y_std[lo:hi].numpy(), lastval[lo:hi])["R2"] for (lo, hi, _) in bounds]
    w_lv = float(np.sum(fw * np.array(lv)))

    print(f"\n=== Honest walk-forward CV (MODE={MODE}) ===", flush=True)
    for k, r in enumerate(fold_res):
        print(f"  fold {k}: r2={r['r2']:.4f} (lastval {lv[k]:.4f}) mse_raw={r['mse'] * t_std ** 2:.5f} "
              f"steps={r['steps']} epochs={r['epochs']} weight={fw[k]:.3f}", flush=True)
    print(f"  weighted val_r2 = {w_r2:.4f} | last-value baseline = {w_lv:.4f}", flush=True)

    os.makedirs("checkpoints", exist_ok=True)
    if MODE == "ar":
        torch.save({"ar_state": fold_res[-1]["net"].state_dict(), "mode": "ar",
                    "feat_names": feat_names, "horizon": HORIZON, "model_name": MODEL_NAME,
                    "val_metrics": {"R2": w_r2}}, CHECKPOINT_PATH)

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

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
POOL_OUT = 64          # per-block pooled dim; 3 blocks -> 192 (<=512) MOMENT features
MODE = os.environ.get("MODE", "ridge")  # kept for repro; ridge-fusion is the Step-3 model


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


def ar_from_hist(h):
    """(B, 512) standardized target history -> (B, 16) AR features."""
    cols = [h[:, -L] for L in AR_LAGS]
    cols += [h[:, -1] - h[:, -2], h[:, -1] - h[:, -24]]
    for W in AR_ROLL:
        w = h[:, -W:]
        cols += [w.mean(dim=1), w.std(dim=1)]
    return torch.stack(cols, dim=1)


def exog_from_X(X, ti, win=6):
    """(B, C, 512) standardized input -> (B, (C-1)*2) exogenous last-value + short-mean."""
    ex = [c for c in range(X.shape[1]) if c != ti]
    last = torch.stack([X[:, c, -1] for c in ex], dim=1)
    mean = torch.stack([X[:, c, -win:].mean(dim=1) for c in ex], dim=1)
    return torch.cat([last, mean], dim=1)


def pool_from_emb(emb, ti, out=64):
    """(B, C, P, D) frozen-encoder output -> (B, 3*out) via fixed block-mean pooling
    over patches and channels (no learned params, <=512 dims)."""
    em = emb.mean(dim=2)          # (B, C, D) mean over patches
    el = emb[:, :, -1, :]         # (B, C, D) last patch
    def blockmean(v):             # (B, D) -> (B, out) fixed average
        D = v.shape[-1]; g = D // out
        return v[:, :out * g].reshape(v.shape[0], out, g).mean(-1)
    return torch.cat([blockmean(em[:, ti, :]), blockmean(el[:, ti, :]), blockmean(em.mean(dim=1))], dim=1)


def build_ar_features(data):
    """Standardized target-channel AR features from the input window only."""
    ti = data["target_idx"]
    h = data["pre"][0][:, ti, :].float()  # (n_pre, 512) standardized history
    names = [f"lag{L}" for L in AR_LAGS] + ["d1", "d24"]
    for W in AR_ROLL:
        names += [f"mean{W}", f"std{W}"]
    return ar_from_hist(h), names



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


class RidgeHead(torch.nn.Module):
    """Linear multi-horizon head over [AR | exog | pooled-MOMENT] features.
    Buffers (feat_mean/std/W/b) match the checkpoint saved by main(); forward reproduces
    the exact training features so evaluate.py's full-pipeline call has no train/eval mismatch."""
    def __init__(self, in_dim, horizon):
        super().__init__()
        self.in_dim, self.horizon = in_dim, horizon
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.register_buffer("W", torch.zeros(in_dim, horizon))
        self.register_buffer("b", torch.zeros(horizon))

    def forward(self, F):
        return ((F - self.feat_mean) / self.feat_std) @ self.W + self.b


def build_model_features(model, x, mask, ti):
    emb = encode_to_embeddings(model, x, mask).to(x.dtype)
    return torch.cat([ar_from_hist(x[:, ti, :]), exog_from_X(x, ti),
                      pool_from_emb(emb, ti, POOL_OUT)], dim=1)


def _forecast_forward(self, x_enc, input_mask=None):
    """Replaces MOMENTPipeline.forward so evaluate.py reproduces the training-time
    forecast directly in prepare-standardized space (no double RevIN denorm -> no cliff)."""
    from types import SimpleNamespace
    self.eval()
    ti = self._target_idx
    if input_mask is None:
        input_mask = torch.ones(x_enc.shape[0], x_enc.shape[2], device=x_enc.device)
    F = build_model_features(self, x_enc, input_mask, ti).double()
    pred = self.head(F.float()).double()                       # (B,24) standardized target
    fc = x_enc[:, :, -1:].expand(-1, -1, self.horizon_dim).clone()  # (B,C,H) last-value filler
    fc[:, ti, :] = pred
    return SimpleNamespace(forecast=fc.float())


def create_model(horizon: int = HORIZON):
    import types
    from momentfm import MOMENTPipeline
    from prepare import load_series

    model = MOMENTPipeline.from_pretrained(
        MODEL_NAME,
        model_kwargs={
            "task_name": "forecasting", "forecast_horizon": horizon,
            "head_dropout": HEAD_DROPOUT, "freeze_encoder": True,
            "freeze_embedder": True, "freeze_head": False,
        },
    )
    model.init()

    n_patches = INPUT_LEN // model.patch_len
    d_model = model.config.d_model
    # pooled-MOMENT block dim must divide the encoder width; keep features <=512
    nmom = 3 * POOL_OUT
    head_in = len(AR_LAGS) + 2 + 2 * len(AR_ROLL) + (N_CHANNELS - 1) * 2 + nmom
    print(f"Model: n_patches={n_patches}, d_model={d_model}, head_in={head_in} "
          f"(AR {len(AR_LAGS)+2+2*len(AR_ROLL)} + exog {(N_CHANNELS-1)*2} + pooled-MOMENT {nmom})", flush=True)

    model.head = RidgeHead(head_in, horizon)
    model._target_idx = load_series()[3]
    model.horizon_dim = horizon
    model.forward = types.MethodType(_forecast_forward, model)
    return model


@torch.no_grad()
def encode_to_embeddings(model, x, mask):
    """Frozen-encoder pass: standardized input (B,C,512) -> (B,C,P,D). Shared by
    training (embedding cache) and inference (model.forward) so features match exactly."""
    from momentfm.utils.masking import Masking
    n_channels = x.shape[1]
    x_n = model.normalizer(x=x, mask=mask, mode="norm")
    x_n = torch.nan_to_num(x_n, nan=0, posinf=0, neginf=0)
    x_tok = model.tokenizer(x=x_n)
    enc_in = model.patch_embedding(x_tok, mask=torch.ones_like(mask))
    n_patches = enc_in.shape[2]
    enc_in = enc_in.reshape(-1, n_patches, model.config.d_model)
    patch_mask = Masking.convert_seq_to_patch_view(mask, model.patch_len)
    attention_mask = patch_mask.repeat_interleave(n_channels, dim=0)
    out = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
    return out.last_hidden_state.reshape(-1, n_channels, n_patches, model.config.d_model)


@torch.no_grad()
def extract_embeddings(model, pair, device):
    model.eval()
    try:
        model.encoder.gradient_checkpointing_disable()
    except AttributeError:
        pass
    loader = make_loader(pair, BATCH_SIZE)
    embs = []
    for x, _ in loader:
        x = x.to(device)
        mask = torch.ones(x.shape[0], x.shape[2], device=device)
        embs.append(encode_to_embeddings(model, x, mask).cpu())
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


def fold_ridge_cv(F, y, bounds, fw, lam):
    """Leak-free walk-forward ridge: fit per fold on rows [0:lo) ONLY, eval on [lo:hi).
    Returns (per_fold_r2, per_fold_mse_std, weighted_r2)."""
    F = F.numpy().astype(np.float64); y = y.numpy().astype(np.float64)
    per_r2, per_mse = [], []
    for lo, hi, _ in bounds:
        mu = F[:lo].mean(0); sd = F[:lo].std(0) + 1e-8
        A = np.c_[(F[:lo] - mu) / sd, np.ones(lo)]
        B = np.c_[(F[lo:hi] - mu) / sd, np.ones(hi - lo)]
        I = np.eye(A.shape[1]); I[-1, -1] = 0
        W = np.linalg.solve(A.T @ A + lam * I, A.T @ y[:lo])
        m = regression_metrics(y[lo:hi], B @ W)
        per_r2.append(m["R2"]); per_mse.append(m["MSE"])
    return per_r2, per_mse, float(np.sum(fw * np.array(per_r2)))


def main():
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cpu")

    data = load_dataset()
    ti = data["target_idx"]
    n_pre = len(data["pre"][0])
    print(f"device: {device} channels={len(data['feature_cols'])} target_idx={ti} "
          f"pre={n_pre} test={len(data['test'][0])} folds={len(data['folds'])}", flush=True)
    save_scaler(data["mean"], data["std"], data["feature_cols"], ti, data["split_info"])

    bounds = _fold_bounds(data)
    print(f"[smoke] pre={n_pre} fold_bounds={bounds} weights={[round(w,4) for w in data['fold_weights']]}", flush=True)
    assert n_pre == 554 and bounds == [(278, 370, 278), (370, 462, 370), (462, 554, 462)]
    assert data["pre"][1].shape[2] == HORIZON == 24

    X = data["pre"][0].double()
    y = data["pre"][1][:, ti, :].double()          # (554,24) standardized target
    t_std = float(data["std"][ti])
    fw = np.array(data["fold_weights"], dtype=float); fw = fw / fw.sum()

    # ---- Feature branches (all from the input window / frozen encoder; no future labels) ----
    F_ar = ar_from_hist(X[:, ti, :])                # explicit AR anchor branch  (16)
    F_exog = exog_from_X(X, ti)                     # process-variable fusion      (36)
    model = create_model().to(device)               # frozen MOMENT encoder
    emb = get_embeddings(model, data, device)
    F_mom = pool_from_emb(emb, ti, out=POOL_OUT)    # pooled MOMENT residual branch
    print(f"[features] ar={F_ar.shape[1]} exog={F_exog.shape[1]} mom_pooled={F_mom.shape[1]} "
          f"(<=512: {F_mom.shape[1] <= 512})", flush=True)

    # ---- Honest ablation (leak-free, single global lam; shows MOMENT's real contribution) ----
    LAMS = [1e3, 3e3, 1e4, 3e4, 1e5]
    abl = {
        "AR only":        F_ar,
        "AR+exog":        torch.cat([F_ar, F_exog], 1),
        "AR+MOMENT":      torch.cat([F_ar, F_mom], 1),
        "AR+exog+MOMENT": torch.cat([F_ar, F_exog, F_mom], 1),
    }
    print("\n=== Ablation (weighted val_r2, leak-free walk-forward ridge) ===", flush=True)
    best = None
    for name, F in abl.items():
        row = []
        for lam in LAMS:
            _, _, w = fold_ridge_cv(F, y, bounds, fw, lam)
            row.append(w)
            if best is None or w > best[0]:
                best = (w, name, lam, F)
        print(f"  {name:16s}: " + "  ".join(f"l{l:.0e}={v:.3f}" for l, v in zip(LAMS, row)), flush=True)
    w_r2, chosen, lam, F = best
    print(f"  -> chosen: [{chosen}] lam={lam:.0e} weighted val_r2={w_r2:.4f}", flush=True)

    # ---- per-fold metrics of the chosen model ----
    per_r2, per_mse, w_r2 = fold_ridge_cv(F, y, bounds, fw, lam)
    w_mse = float(np.sum(fw * np.array(per_mse))) * (t_std ** 2)
    lastval = X[:, ti, -1:].expand(-1, HORIZON).numpy()
    lv = [regression_metrics(y[lo:hi].numpy(), lastval[lo:hi])["R2"] for (lo, hi, _) in bounds]
    print("\n=== Final honest walk-forward CV (Step 3) ===", flush=True)
    for k, (lo, hi, ntr) in enumerate(bounds):
        print(f"  fold {k}: r2={per_r2[k]:.4f} (lastval {lv[k]:.4f}) mse_raw={per_mse[k]*t_std**2:.5f} "
              f"train={ntr} val={hi-lo} weight={fw[k]:.3f}", flush=True)
    print(f"  weighted val_r2={w_r2:.4f} | last-value baseline={float(np.sum(fw*np.array(lv))):.4f}", flush=True)

    # ---- Deployment ridge: fit on ALL pre (evaluate.py holds out its own last-10% test) ----
    Fd = F.numpy().astype(np.float64); yd = y.numpy().astype(np.float64)
    mu = Fd.mean(0); sd = Fd.std(0) + 1e-8
    A = np.c_[(Fd - mu) / sd, np.ones(len(Fd))]
    I = np.eye(A.shape[1]); I[-1, -1] = 0
    W = np.linalg.solve(A.T @ A + lam * I, A.T @ yd)

    nar, nex = F_ar.shape[1], F_exog.shape[1]
    head_state = {
        "feat_mean": torch.from_numpy(mu).float(), "feat_std": torch.from_numpy(sd).float(),
        "W": torch.from_numpy(W[:-1]).float(), "b": torch.from_numpy(W[-1]).float(),
    }
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "head_state_dict": head_state,
        "layout": {"nar": nar, "nex": nex, "nmom": F_mom.shape[1], "pool_out": POOL_OUT},
        "horizon": HORIZON, "input_len": INPUT_LEN, "model_name": MODEL_NAME,
        "chosen": chosen, "lam": lam, "val_metrics": {"R2": w_r2},
    }, CHECKPOINT_PATH)
    print(f"saved deployment head ({chosen}, lam={lam:.0e}) with {nar+nex+F_mom.shape[1]}-dim pooled features", flush=True)

    training_seconds = time.time() - t_start
    print("\n---", flush=True)
    print(f"val_r2:           {w_r2:.6f}", flush=True)
    print(f"val_mse:          {w_mse:.6f}", flush=True)
    print(f"val_rmse:         {np.sqrt(w_mse):.6f}", flush=True)
    print(f"training_seconds: {training_seconds:.1f}", flush=True)
    print(f"total_seconds:    {time.time() - t_start:.1f}", flush=True)
    print(f"num_steps:        {len(bounds) + 1}", flush=True)
    print(f"model_name:       {MODEL_NAME}", flush=True)


if __name__ == "__main__":
    main()

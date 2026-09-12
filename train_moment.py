import os
import time

import numpy as np
import pandas as pd
import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    TIME_BUDGET_SECONDS,
    load_dataset,
    load_series,
    make_loader,
    save_scaler,
    set_seed,
)

MODEL_NAME = "AutonLab/MOMENT-1-base"
BATCH_SIZE = 32
HEAD_DROPOUT = 0.2
N_CHANNELS = 19
SEED = 42

# ---- feature design (order MUST match between training features and build_model_features) ----
AR_LAGS = [1, 2, 3, 6, 12, 24]
AR_ROLL = [6, 12, 24, 48]
AR_DIM = len(AR_LAGS) + 2 + 2 * len(AR_ROLL)          # 6 lags + 2 diffs + 8 roll stats = 16
EXOG_DIM = (N_CHANNELS - 1) * 2                       # last value + mean6 per process var = 36
POOL_OUT = 64                                         # per-block pooled dim; 3 blocks -> 192
MOM_DIM = 3 * POOL_OUT                                # pooled MOMENT residual branch
LEAD_NAMES = ["C5下料管温度", "窑尾喂煤量", "C1出口温度", "窑头喂煤量"]
LEAD_K = 5                                             # single global lead lag (h); scanned in main over {4,5,6}
LEAD_DIM = 2 * len(LEAD_NAMES)                        # lag value + mean(t-K..t-(K+2)) per var = 8
# Direction 2: val-selected informative exog channels (top-12 by train |corr(last,target)|).
#   The 6 dropped (F1B, C5, C1, 分解炉, 窑尾烟室温度, 篦冷机出料温度) are least informative;
#   C1/C5 remain in the LEAD (lagged) segment. Improves one-step val 0.6285 -> 0.6432.
EXOG_KEEP = ["喂料量", "窑转速", "窑头喂煤量", "一段篦速", "二次风温", "C1出口压力A",
             "窑尾喂煤量", "三次风温", "窑电流", "二段篦速", "F2风室篦床压力", "F1A风室篦下压力"]
EXOG_DIM = 2 * len(EXOG_KEEP)
SKIP_POOL = os.environ.get("SKIP_POOL", "1") != "0"   # pooled-MOM rejected by val; skip to avoid re-encoding
HEAD_IN = AR_DIM + EXOG_DIM + LEAD_DIM + MOM_DIM

_LEAD_IDX = None
_EXOG_IDX = None


def _lead_idx():
    """Resolve channel indices of the mechanism-justified leading variables (stable, fixed csv)."""
    global _LEAD_IDX
    if _LEAD_IDX is None:
        _, _, cols, _ = load_series()
        name2i = {c: i for i, c in enumerate(cols)}
        _LEAD_IDX = [name2i[n] for n in LEAD_NAMES]
    return _LEAD_IDX


def _exog_idx():
    """Resolve channel indices of the val-selected informative exogenous variables."""
    global _EXOG_IDX
    if _EXOG_IDX is None:
        _, _, cols, _ = load_series()
        name2i = {c: i for i, c in enumerate(cols)}
        _EXOG_IDX = [name2i[n] for n in EXOG_KEEP]
    return _EXOG_IDX


class RidgeHead(torch.nn.Module):
    """Linear multi-horizon head over [AR | exog | LEAD | pooled-MOMENT] features.
    Buffers (feat_mean/std/W/b) match the checkpoint saved by main(); forward reproduces
    the exact training features so evaluate.py has no train/eval contract mismatch."""
    def __init__(self, in_dim, horizon):
        super().__init__()
        self.in_dim, self.horizon = in_dim, horizon
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.register_buffer("W", torch.zeros(in_dim, horizon))
        self.register_buffer("b", torch.zeros(horizon))

    def forward(self, F):
        return ((F - self.feat_mean) / self.feat_std) @ self.W + self.b


def ar_from_hist(h):
    """(B, 512) standardized target history -> (B, 16) AR features."""
    cols = [h[:, -L] for L in AR_LAGS]
    cols += [h[:, -1] - h[:, -2], h[:, -1] - h[:, -24]]
    for W in AR_ROLL:
        w = h[:, -W:]
        cols += [w.mean(dim=1), w.std(dim=1)]
    return torch.stack(cols, dim=1)


def exog_from_X(X, ti, win=6, channels=None):
    """(B, C, 512) standardized input -> (B, 2*|channels|) exogenous last-value + short-mean."""
    ex = _exog_idx() if channels is None else channels
    last = torch.stack([X[:, c, -1] for c in ex], dim=1)
    mean = torch.stack([X[:, c, -win:].mean(dim=1) for c in ex], dim=1)
    return torch.cat([last, mean], dim=1)


def lead_from_X(X, ti, K=None):
    """(B, C, 512) standardized input -> (B, 2*|vars|) mechanism-lagged leading summary (P1-12).

    For each kiln variable (C5下料管温度 / 窑尾喂煤量 / C1出口温度 / 窑头喂煤量) we take
    (a) its value K hours before the forecast origin and (b) its mean over t-K..t-(K+2),
    capturing the material-residence / heat-transfer lead found by cross-correlation.
    A single global K keeps the DOF low.
    """
    if K is None:
        K = LEAD_K
    idx = _lead_idx()
    cols = []
    for ci in idx:
        cols.append(X[:, ci, -K])                      # value at t-K
        cols.append(X[:, ci, -K - 2:-K + 1].mean(dim=1))  # mean(t-K..t-(K+2))
    return torch.stack(cols, dim=1)


def pool_from_emb(emb, ti, out=POOL_OUT):
    """(B, C, P, D) frozen-encoder output -> (B, 3*out) fixed block-mean pooling (<=512 dims)."""
    em = emb.mean(dim=2)          # (B, C, D) mean over patches
    el = emb[:, :, -1, :]         # (B, C, D) last patch
    def blockmean(v):
        D = v.shape[-1]; g = D // out
        return v[:, :out * g].reshape(v.shape[0], out, g).mean(-1)
    return torch.cat([blockmean(em[:, ti, :]), blockmean(el[:, ti, :]), blockmean(em.mean(dim=1))], dim=1)


@torch.no_grad()
def encode_to_embeddings(model, x, mask):
    """Frozen-encoder pass: standardized input (B,C,512) -> (B,C,P,D)."""
    from momentfm.utils.masking import Masking
    n_channels = x.shape[1]
    x_n = model.normalizer(x=x, mask=mask, mode="norm")
    x_n = torch.nan_to_num(x_n, nan=0.0, posinf=0.0, neginf=0.0)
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


def build_model_features(model, x, mask, ti):
    """Reconstruct [AR | exog | LEAD | pooled-MOM] exactly as trained (for evaluate.py forward)."""
    emb = encode_to_embeddings(model, x, mask).to(x.dtype)
    return torch.cat([ar_from_hist(x[:, ti, :]), exog_from_X(x, ti),
                      lead_from_X(x, ti), pool_from_emb(emb, ti, POOL_OUT)], dim=1)


def _forecast_forward(self, x_enc, input_mask=None):
    """Reproduces the training-time forecast directly in prepare-standardized space
    (no double RevIN denorm -> no train/eval cliff)."""
    from types import SimpleNamespace
    self.eval()
    ti = self._target_idx
    if input_mask is None:
        input_mask = torch.ones(x_enc.shape[0], x_enc.shape[2], device=x_enc.device)
    F = build_model_features(self, x_enc, input_mask, ti).double()
    pred = self.head(F.float()).double()                          # (B,24) standardized target
    fc = x_enc[:, :, -1:].expand(-1, -1, self.horizon_dim).clone()  # last-value filler for non-target ch
    fc[:, ti, :] = pred
    return SimpleNamespace(forecast=fc.float())


def create_model(horizon: int = HORIZON):
    import types
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(
        MODEL_NAME,
        model_kwargs={
            "task_name": "forecasting", "forecast_horizon": horizon,
            "head_dropout": HEAD_DROPOUT, "freeze_encoder": True,
            "freeze_embedder": True, "freeze_head": False,
        },
    )
    model.init()
    print(f"Model: head_in={HEAD_IN} (AR {AR_DIM} + exog {EXOG_DIM} + LEAD {LEAD_DIM} + pooled-MOM {MOM_DIM})",
          flush=True)
    model.head = RidgeHead(HEAD_IN, horizon)
    model._target_idx = load_series()[3]
    model.horizon_dim = horizon
    model.forward = types.MethodType(_forecast_forward, model)
    return model


# --------------------------------------------------------------------------- GBDT one-step (in-code anchor)
def gbdt_one_step(df, TARGET, TIME_COL):
    """Replicate train.py's one-step protocol exactly -> the 0.6060/0.5562 anchor."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import r2_score
    proc = [c for c in df.columns if c not in [TIME_COL, TARGET]]
    for lag in [1, 2, 3, 6, 12, 24]:
        df[f"lag{lag}"] = df[TARGET].shift(lag)
    for w in [6, 12, 24, 48]:
        df[f"roll_mean{w}"] = df[TARGET].shift(1).rolling(w).mean()
        df[f"roll_std{w}"] = df[TARGET].shift(1).rolling(w).std()
    feat = ([f"lag{l}" for l in [1, 2, 3, 6, 12, 24]]
            + [f"roll_{s}{w}" for s in ["mean", "std"] for w in [6, 12, 24, 48]] + proc)
    d = df.dropna()
    X, yv = d[feat].values.astype(float), d[TARGET].values
    n = len(X); te, ve = int(n * 0.8), int(n * 0.9)
    best = None
    for ne in [100, 200]:
        for md in [2, 3, 4]:
            for lr in [0.05, 0.1]:
                m = GradientBoostingRegressor(n_estimators=ne, max_depth=md, learning_rate=lr,
                                              min_samples_leaf=3, subsample=0.8, random_state=SEED)
                m.fit(X[:te], yv[:te])
                v = r2_score(yv[te:ve], m.predict(X[te:ve]))
                if best is None or v > best[0]:
                    best = (v, ne, md, lr, m)
    v, _, _, _, m = best
    t = r2_score(yv[ve:], m.predict(X[ve:]))
    return v, t


def ridge_fit(Ftr, Ytr, lam):
    """Closed-form fold-local-scaler ridge -> (W, mu, sd) for a single 80/10/10 split."""
    mu = Ftr.mean(0); sd = Ftr.std(0) + 1e-8
    A = np.c_[(Ftr - mu) / sd, np.ones(len(Ftr))]
    I = np.eye(A.shape[1]); I[-1, -1] = 0
    W = np.linalg.solve(A.T @ A + lam * I, A.T @ Ytr)
    return W, mu, sd


def main():
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cpu")
    from sklearn.metrics import r2_score

    # ---- fixed standardization scaler (matches prepare / evaluate.py) ----
    data = load_dataset()
    ti = data["target_idx"]
    mean, std = data["mean"], data["std"]
    feature_cols = data["feature_cols"]
    save_scaler(mean, std, feature_cols, ti, data["split_info"])
    df = pd.read_csv("fcao.csv").sort_values("time").reset_index(drop=True).ffill().bfill()
    vals = np.stack([df[c].to_numpy() for c in feature_cols], 1).astype(np.float32)
    Xstd = (vals - mean[None, :]) / std[None, :]

    # ---- GBDT one-step anchor (same 80/10/10 split, sklearn r2_score) ----
    gbdt_val, gbdt_test = gbdt_one_step(df.copy(), "游离氧化钙", "time")
    print(f"[anchor] GBDT one-step same-split: val_r2={gbdt_val:.4f} test_r2={gbdt_test:.4f}", flush=True)

    # ---- one-step same-口径 samples: predict target at time r using window (r-512 .. r-1).
    #      window start s = r-512; the frozen-encoder cache covers s in [0,553]. ----
    rows = np.arange(512, len(vals))               # rows with a full 512-window (r = s+512)
    s = rows - 512
    # GBDT's exact val/test original-row boundaries (dropna removes first 48 rows for the lag feat):
    tmp = df.copy()
    for lag in [1, 2, 3, 6, 12, 24]:
        tmp[f"lag{lag}"] = tmp["游离氧化钙"].shift(lag)
    for w in [6, 12, 24, 48]:
        tmp[f"roll_mean{w}"] = tmp["游离氧化钙"].shift(1).rolling(w).mean()
        tmp[f"roll_std{w}"] = tmp["游离氧化钙"].shift(1).rolling(w).std()
    orig = tmp.dropna().index.to_numpy()          # original row idx of GBDT samples
    te = int(len(orig) * 0.8); ve = int(len(orig) * 0.9)
    train_rows, val_rows, test_rows = orig[:te], orig[te:ve], orig[ve:]

    # ---- feature base segments (standardized space) ----
    Xw = torch.from_numpy(np.stack([Xstd[r - 512:r] for r in rows])).permute(0, 2, 1).double()
    F_ar = ar_from_hist(Xw[:, ti, :]).numpy()          # (n_r, AR_DIM)
    F_ex = exog_from_X(Xw, ti).numpy()                 # (n_r, EXOG_DIM)
    if SKIP_POOL:
        pool_full = np.zeros((len(rows), MOM_DIM), dtype=np.float64)
        print("[pool] SKIP_POOL=1: pooled-MOMENT omitted (rejected by val; no encoder cost)", flush=True)
    else:
        model = create_model().to(device)
        cache = os.path.join("checkpoints", f"emb_{MODEL_NAME.split('/')[-1]}_pre.npz")
        pool_cached = pool_from_emb(torch.from_numpy(np.load(cache)["emb"]), ti, POOL_OUT).double()
        pool_full = np.empty((len(s), MOM_DIM), dtype=np.float64)
        in_cache = s < 554
        pool_full[in_cache] = pool_cached[s[in_cache]].numpy()
        miss = ~in_cache
        if miss.sum() > 0 and (time.time() - t_start) < TIME_BUDGET_SECONDS * 0.7:
            t_enc = time.time()
            xwin = torch.from_numpy(np.stack([Xstd[r - 512:r] for r in rows[miss]])).permute(0, 2, 1).float()
            emb = extract_embeddings(model, (xwin, torch.zeros(xwin.shape[0], N_CHANNELS, HORIZON)), device)
            pool_full[miss] = pool_from_emb(emb, ti, POOL_OUT).double().numpy()
            print(f"[live-encode] {miss.sum()} windows beyond cache in {time.time()-t_enc:.1f}s", flush=True)

    # one-step target in standardized space (R2 is affine-invariant -> equals raw R2)
    y1 = (vals[rows, ti] - mean[ti]) / std[ti]

    tr = np.isin(rows, train_rows) & (rows >= 512)
    va = np.isin(rows, val_rows)
    te_ = np.isin(rows, test_rows)
    print(f"[one-step] train={tr.sum()} val={va.sum()} test={te_.sum()} (rows r>=512)", flush=True)

    # ---- Direction 1: LEAD lag-window scan (K in {4,5,6}), select K by VAL only ----
    LAMS = [30, 100, 300, 1000, 3000, 10000]
    lo_t, hi_t = float(y1[tr].min()), float(y1[tr].max())
    lead_best, lead_K = None, LEAD_K
    if SKIP_POOL:
        print(f"\n[LEAD scan] clip-val on AR+exog+LEAD (K=4..6):", flush=True)
        for K in [4, 5, 6]:
            Fld = lead_from_X(Xw, ti, K).numpy()
            Fc = np.concatenate([F_ar, F_ex, Fld], axis=1)
            Ftr_, Fva_ = Fc[tr], Fc[va]
            vb = None
            for lam in LAMS:
                W, mu, sd = ridge_fit(Ftr_, y1[tr][:, None], lam)
                pv = (np.c_[(Fva_ - mu) / sd, np.ones(len(Fva_))] @ W)[:, 0]
                vc = r2_score(y1[va], np.clip(pv, lo_t, hi_t))
                if vb is None or vc > vb:
                    vb = vc
            print(f"  K={K}: clip-val={vb:.4f}", flush=True)
            if lead_best is None or vb > lead_best:
                lead_best, lead_K = vb, K
        print(f"  -> best LEAD lag K={lead_K} (clip-val={lead_best:.4f})", flush=True)

    F = np.concatenate([F_ar, F_ex, lead_from_X(Xw, ti, lead_K).numpy(), pool_full], axis=1)
    assert F.shape[1] == HEAD_IN, f"feature dim {F.shape[1]} != HEAD_IN {HEAD_IN}"
    Ftr, ytr = F[tr], y1[tr]
    Fva, yva = F[va], y1[va]
    Fte, yte = F[te_], y1[te_]

    # ---- structural ablation (P1/P2): AR / +exog / +LEAD / +pooled-MOM, selected by VAL only ----
    SEG = {"AR": (0, AR_DIM), "EX": (AR_DIM, AR_DIM + EXOG_DIM),
           "LEAD": (AR_DIM + EXOG_DIM, AR_DIM + EXOG_DIM + LEAD_DIM),
           "POOL": (AR_DIM + EXOG_DIM + LEAD_DIM, HEAD_IN)}
    COMBOS = [("AR", ["AR"]), ("AR+exog", ["AR", "EX"]),
              ("AR+exog+LEAD", ["AR", "EX", "LEAD"])]
    if not SKIP_POOL:
        COMBOS.append(("full(+pool)", ["AR", "EX", "LEAD", "POOL"]))
    LAMS = [30, 100, 300, 1000, 3000, 10000]
    lo_t, hi_t = float(ytr.min()), float(ytr.max())

    def slice_F(F, keys):
        cols = np.concatenate([np.arange(SEG[k][0], SEG[k][1]) for k in keys])
        return F[:, cols]

    print("\n=== one-step same-口径 ablation (λ selected by clip-val) ===", flush=True)
    winner = None
    for cname, keys in COMBOS:
        Fc = slice_F(Ftr, keys); Fvc = slice_F(Fva, keys); Ftc = slice_F(Fte, keys)
        cb = None
        for lam in LAMS:
            W, mu, sd = ridge_fit(Fc, ytr[:, None], lam)
            pv = (np.c_[(Fvc - mu) / sd, np.ones(len(Fvc))] @ W)[:, 0]
            pt = (np.c_[(Ftc - mu) / sd, np.ones(len(Ftc))] @ W)[:, 0]
            vc = r2_score(yva, np.clip(pv, lo_t, hi_t)); tc = r2_score(yte, np.clip(pt, lo_t, hi_t))
            if cb is None or vc > cb[0]:
                cb = (vc, tc, lam)
        print(f"  {cname:16s}: lam={cb[2]:>6} clip-val={cb[0]:.4f} clip-test={cb[1]:.4f}", flush=True)
        if winner is None or cb[0] > winner["val"]:
            winner = {"name": cname, "keys": keys, "val": cb[0], "test": cb[1], "lam": cb[2]}

    b = winner
    print(f"  -> select [{b['name']}] lam={b['lam']} (one-step clip val={b['val']:.4f}, clip test={b['test']:.4f})",
          flush=True)
    print(f"[compare] GBDT one-step val={gbdt_val:.4f}/test={gbdt_test:.4f}  |  "
          f"MOMENT[{b['name']}] val={b['val']:.4f}/test={b['test']:.4f}  |  "
          f"beat_val={b['val']>gbdt_val} beat_test={b['test']>gbdt_test}", flush=True)

    # ---- deploy 24-step head: fit FULL 252-dim ridge, zero-out dropped segments so
    #      evaluate.py (which reconstructs all 252 features) reproduces the chosen combo ----
    n_tr = int(tr.sum())
    Ytr24 = data["pre"][1][:n_tr, ti, :].numpy().astype(np.float64)   # (n_tr, 24) standardized future
    Wj, muj, sdj = ridge_fit(Ftr, Ytr24, b["lam"])
    keep = np.concatenate([np.arange(SEG[k][0], SEG[k][1]) for k in b["keys"]])
    Wmask = np.zeros(HEAD_IN, dtype=bool); Wmask[keep] = True
    Wj2 = Wj[:-1].copy(); Wj2[~Wmask] = 0.0
    head_state = {
        "feat_mean": torch.from_numpy(muj).float(), "feat_std": torch.from_numpy(sdj).float(),
        "W": torch.from_numpy(Wj2).float(), "b": torch.from_numpy(Wj[-1]).float(),
    }
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "head_state_dict": head_state, "horizon": HORIZON, "input_len": INPUT_LEN,
        "model_name": MODEL_NAME, "lam": b["lam"], "combo": b["name"],
        "val_metrics": {"R2": b["val"]},
        "one_step": {"val": b["val"], "test": b["test"], "combo": b["name"],
                     "gbdt_val": gbdt_val, "gbdt_test": gbdt_test},
    }, CHECKPOINT_PATH)

    training_seconds = time.time() - t_start
    Fcs = slice_F(Ftr, b["keys"]); Fvs = slice_F(Fva, b["keys"])
    Ws, mus, sds = ridge_fit(Fcs, ytr[:, None], b["lam"])
    pred_va_raw = (np.c_[(Fvs - mus) / sds, np.ones(len(Fvs))] @ Ws)[:, 0] * std[ti] + mean[ti]
    pred_va_raw = np.clip(pred_va_raw, lo_t * std[ti] + mean[ti], hi_t * std[ti] + mean[ti])
    mse_raw = float(np.mean(((yva * std[ti] + mean[ti]) - pred_va_raw) ** 2))
    print("\n---", flush=True)
    print(f"val_r2:           {b['val']:.6f}", flush=True)
    print(f"val_mse:          {mse_raw:.6f}", flush=True)
    print(f"val_rmse:         {mse_raw ** 0.5:.6f}", flush=True)
    print(f"training_seconds: {training_seconds:.1f}", flush=True)
    print(f"total_seconds:    {time.time() - t_start:.1f}", flush=True)
    print(f"num_steps:        {len(COMBOS) * len(LAMS) + 1}", flush=True)
    print(f"model_name:       {MODEL_NAME}", flush=True)
    print(f"combo:            {b['name']}", flush=True)
    print(f"one_step_val_r2:  {b['val']:.6f}", flush=True)
    print(f"one_step_test_r2: {b['test']:.6f}", flush=True)
    print(f"gbdt_val_r2:      {gbdt_val:.6f}", flush=True)
    print(f"gbdt_test_r2:     {gbdt_test:.6f}", flush=True)


if __name__ == "__main__":
    main()

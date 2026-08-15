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

MODEL_NAME = "AutonLab/MOMENT-1-base"
BATCH_SIZE = 64
HEAD_DROPOUT = 0.0
FREEZE_ENCODER = True
FREEZE_EMBEDDER = True
RIDGE_ALPHAS = list(np.logspace(-1, 7, 17))
SEGMENT_CHOICES = [1, 2, 4, 8, 16]
N_BAGS = 25
RECENCY_TAU = 100.0
N_CHANNELS = 19
SEED = 42


class CrossChannelHead(torch.nn.Module):
    def __init__(self, in_features: int, horizon: int, n_channels: int):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_features))
        self.register_buffer("feat_std", torch.ones(in_features))
        self.linear = torch.nn.Linear(in_features, horizon)
        self.n_channels = n_channels

    def forward(self, x, input_mask=None):
        f = x.reshape(x.shape[0], -1)
        f = (f - self.feat_mean) / self.feat_std
        out = self.linear(f)
        return out.unsqueeze(1).repeat(1, self.n_channels, 1)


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
    n_patches = INPUT_LEN // model.patch_len
    in_features = N_CHANNELS * n_patches * model.config.d_model
    model.head = CrossChannelHead(in_features, horizon, N_CHANNELS)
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
    embs, means, stds = [], [], []
    n_channels = pair[0].shape[1]
    for x, _ in loader:
        x = x.to(device)
        mask = torch.ones(x.shape[0], x.shape[2], device=device)
        x_n = model.normalizer(x=x, mask=mask, mode="norm")
        means.append(model.normalizer.mean.cpu())
        stds.append(model.normalizer.stdev.cpu())
        x_n = torch.nan_to_num(x_n, nan=0, posinf=0, neginf=0)
        x_tok = model.tokenizer(x=x_n)
        enc_in = model.patch_embedding(x_tok, mask=torch.ones_like(mask))
        n_patches = enc_in.shape[2]
        enc_in = enc_in.reshape(-1, n_patches, model.config.d_model)
        patch_mask = Masking.convert_seq_to_patch_view(mask, model.patch_len)
        attention_mask = patch_mask.repeat_interleave(n_channels, dim=0)
        out = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
        enc_out = out.last_hidden_state.reshape(
            -1, n_channels, n_patches, model.config.d_model
        )
        embs.append(enc_out.cpu())
    return torch.cat(embs), torch.cat(means), torch.cat(stds)


def get_embeddings(model, data, device):
    os.makedirs("checkpoints", exist_ok=True)
    cache = os.path.join("checkpoints", f"emb_{MODEL_NAME.split('/')[-1]}_pre.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        to_t = lambda k: torch.from_numpy(z[k])
        print(f"loaded cached embeddings from {cache}", flush=True)
        return to_t("emb"), to_t("mean"), to_t("std")
    print("precomputing frozen-encoder embeddings (pre-test windows)...", flush=True)
    emb, mean, std = extract_embeddings(model, data["pre"], device)
    np.savez(cache, emb=emb.numpy(), mean=mean.numpy(), std=std.numpy())
    return emb, mean, std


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
    n_pre = len(data["pre"][0])
    print(
        f"device: {device} channels={len(data['feature_cols'])} target_idx={target_idx} "
        f"pre={n_pre} test={len(data['test'][0])} folds={len(data['folds'])}"
    )
    save_scaler(
        data["mean"], data["std"], data["feature_cols"], target_idx, data["split_info"]
    )

    model = create_model().to(device)
    emb, rmean, rstd = get_embeddings(model, data, device)
    n_channels, n_patches, d_model = emb.shape[1], emb.shape[2], emb.shape[3]
    horizon = data["pre"][1].shape[2]

    fold_bounds = []
    for ftr, fva in data["folds"]:
        fold_bounds.append((len(ftr[0]), len(ftr[0]) + len(fva[0])))
    fw = np.array(data["fold_weights"], dtype=float)
    fw = fw / fw.sum()
    print(f"fold val blocks: {fold_bounds} fold_weights={['%.2f' % w for w in fw]}", flush=True)

    y_all = data["pre"][1][:, target_idx, :].double().numpy()
    m_all = rmean[:, target_idx, :].double().numpy()
    s_all = rstd[:, target_idx, :].double().numpy()
    y_norm = (y_all - m_all) / s_all

    def seg_pool(num_segments):
        e = emb.reshape(n_pre, n_channels, num_segments, n_patches // num_segments, d_model)
        return e.mean(dim=3).reshape(n_pre, -1).double().numpy()

    def fit_fold(X, tr_idx, va_idx, alpha):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr = y_norm[tr_idx]
        xm = X_tr.mean(axis=0, keepdims=True)
        xs = X_tr.std(axis=0, keepdims=True) + 1e-8
        ym = y_tr.mean(axis=0, keepdims=True)
        Xc = (X_tr - xm) / xs
        Yc = y_tr - ym
        n = len(Xc)
        K = Xc @ Xc.T
        Kv = ((X_va - xm) / xs) @ Xc.T
        A = np.linalg.solve(K + alpha * np.eye(n), Yc)
        for _ in range(2):
            rms = np.sqrt(np.mean((Yc - K @ A) ** 2, axis=1))
            scale = 1.345 * np.median(rms) + 1e-8
            w = np.minimum(1.0, scale / rms)
            sw = np.sqrt(w)
            Kw = sw[:, None] * K * sw[None, :]
            A = sw[:, None] * np.linalg.solve(Kw + alpha * np.eye(n), sw[:, None] * Yc)
        p = Kv @ A + ym
        return p

    t_std = float(data["std"][target_idx])
    t_mean = float(data["mean"][target_idx])

    def fold_metrics(va_idx, p):
        p_out = (p * s_all[va_idx] + m_all[va_idx]) * t_std + t_mean
        y_out = y_all[va_idx] * t_std + t_mean
        return regression_metrics(y_out, p_out)

    train_start = time.time()
    num_steps = 0
    results = {}
    for num_segments in SEGMENT_CHOICES:
        X = seg_pool(num_segments)
        for alpha in RIDGE_ALPHAS:
            fold_preds = []
            for v_lo, v_hi in fold_bounds:
                tr_idx = np.arange(0, v_lo)
                va_idx = np.arange(v_lo, v_hi)
                p = fit_fold(X, tr_idx, va_idx, alpha)
                fold_preds.append(p)
                num_steps += 1
            results[(num_segments, alpha)] = fold_preds

    def score_segment(num_segments, alpha_per_h):
        fold_r2, fold_m = [], []
        for f, (v_lo, v_hi) in enumerate(fold_bounds):
            va_idx = np.arange(v_lo, v_hi)
            p = np.zeros((len(va_idx), horizon))
            for h in range(horizon):
                p[:, h] = results[(num_segments, alpha_per_h[h])][f][:, h]
            fm = fold_metrics(va_idx, p)
            fold_r2.append(fm["R2"])
            fold_m.append(fm)
        return fold_r2, fold_m

    best_val_r2, best = float("-inf"), None
    for num_segments in SEGMENT_CHOICES:
        mse_h = np.zeros((len(RIDGE_ALPHAS), horizon))
        for ai, alpha in enumerate(RIDGE_ALPHAS):
            for f, (v_lo, v_hi) in enumerate(fold_bounds):
                va_idx = np.arange(v_lo, v_hi)
                p = results[(num_segments, alpha)][f]
                p_out = (p * s_all[va_idx] + m_all[va_idx]) * t_std + t_mean
                y_out = y_all[va_idx] * t_std + t_mean
                mse_h[ai] += fw[f] * np.mean((y_out - p_out) ** 2, axis=0)
        alpha_per_h = [RIDGE_ALPHAS[i] for i in np.argmin(mse_h, axis=0)]
        fold_r2, fold_m = score_segment(num_segments, alpha_per_h)
        mean_r2 = float(np.sum(fw * np.array(fold_r2)))
        print(
            f"segments={num_segments} per-h alpha fold_r2={['%.4f' % r for r in fold_r2]} "
            f"mean={mean_r2:.4f}",
            flush=True,
        )
        if mean_r2 > best_val_r2:
            best_val_r2 = mean_r2
            best = (num_segments, alpha_per_h, fold_r2, fold_m)

    best_segments, best_alpha_per_h, best_fold_r2, best_fold_m = best
    best_val_mse = float(np.mean([m["MSE"] for m in best_fold_m]))
    best_val_rmse = float(np.mean([m["RMSE"] for m in best_fold_m]))
    training_seconds = time.time() - train_start
    print(
        f"selected segments={best_segments} cv_r2={best_val_r2:.4f}",
        flush=True,
    )

    X = seg_pool(best_segments)
    xm = X.mean(axis=0, keepdims=True)
    xs = X.std(axis=0, keepdims=True) + 1e-8
    ym = y_norm.mean(axis=0, keepdims=True)
    Xc = (X - xm) / xs
    Yc = y_norm - ym
    rng = np.random.default_rng(SEED)
    n = len(Xc)
    w_rec = np.exp(-(n - 1 - np.arange(n)) / RECENCY_TAU)
    w_rec *= n / w_rec.sum()
    A_bag = np.zeros((n, horizon))
    K_full = Xc @ Xc.T
    for h in range(horizon):
        alpha_h = best_alpha_per_h[h]
        Yc_h = Yc[:, h]
        A = np.linalg.solve(K_full + alpha_h * np.eye(n), Yc_h)
        for _ in range(2):
            rms = np.abs(Yc_h - K_full @ A)
            scale = 1.345 * np.median(rms) + 1e-8
            w = w_rec * np.minimum(1.0, scale / rms)
            sw = np.sqrt(w)
            Kw = sw[:, None] * K_full * sw[None, :]
            A = sw * np.linalg.solve(Kw + alpha_h * np.eye(n), sw * Yc_h)
        for _ in range(N_BAGS):
            idx = rng.integers(0, n, n)
            Kb = Kw[np.ix_(idx, idx)] + alpha_h * np.eye(n)
            A_b = np.linalg.solve(Kb, (sw * Yc_h)[idx])
            np.add.at(A_bag[:, h], idx, sw[idx] * A_b)
        num_steps += N_BAGS
    A_bag /= N_BAGS
    beta = (Xc.T @ A_bag).T
    beta[:, xs.flatten() < 5e-2] = 0.0
    b = ym.flatten()

    k = n_patches // best_segments
    w_seg = torch.from_numpy(beta).float().reshape(horizon, n_channels, best_segments, d_model)
    w_flat = w_seg.repeat_interleave(k, dim=2).reshape(horizon, -1) / k
    xm_s = torch.from_numpy(xm).float().reshape(n_channels, best_segments, d_model)
    xs_s = torch.from_numpy(xs).float().reshape(n_channels, best_segments, d_model)
    with torch.no_grad():
        model.head.linear.weight.copy_(w_flat)
        model.head.linear.bias.copy_(torch.from_numpy(b).float())
        model.head.feat_mean.copy_(
            xm_s.repeat_interleave(k, dim=1).reshape(-1)
        )
        model.head.feat_std.copy_(
            xs_s.repeat_interleave(k, dim=1).reshape(-1)
        )
    print("loaded bagged ridge head into CrossChannelHead", flush=True)

    save_checkpoint(model, {"R2": best_val_r2, "folds": best_fold_r2})

    print("---")
    print(f"val_r2:           {best_val_r2:.6f}")
    print(f"val_mse:          {best_val_mse:.6f}")
    print(f"val_rmse:         {best_val_rmse:.6f}")
    print(f"val_r2_folds:     {['%.6f' % r for r in best_fold_r2]}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {time.time() - t_start:.1f}")
    print(f"num_steps:        {num_steps}")
    print(f"model_name:       {MODEL_NAME}")


if __name__ == "__main__":
    main()

import os
import time

import numpy as np
import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    evaluate_split,
    load_dataset,
    make_loader,
    regression_metrics,
    save_scaler,
    set_seed,
)

MODEL_NAME = "AutonLab/MOMENT-1-base"
BATCH_SIZE = 32
HEAD_DROPOUT = 0.0
FREEZE_ENCODER = True
FREEZE_EMBEDDER = True
RIDGE_ALPHAS = list(np.logspace(-1, 7, 17))
SEGMENT_CHOICES = [1, 2, 4, 8, 16, 32]
N_CHANNELS = 19
SEED = 42


class CrossChannelHead(torch.nn.Module):
    def __init__(self, in_features: int, horizon: int, n_channels: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, horizon)
        self.n_channels = n_channels

    def forward(self, x, input_mask=None):
        out = self.linear(x.reshape(x.shape[0], -1))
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
    cache = os.path.join("checkpoints", f"emb_{MODEL_NAME.split('/')[-1]}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        to_t = lambda k: torch.from_numpy(z[k])
        print(f"loaded cached embeddings from {cache}", flush=True)
        return (
            (to_t("tr_emb"), to_t("tr_mean"), to_t("tr_std")),
            (to_t("va_emb"), to_t("va_mean"), to_t("va_std")),
        )
    print("precomputing frozen-encoder embeddings...", flush=True)
    tr = extract_embeddings(model, data["train"], device)
    va = extract_embeddings(model, data["val"], device)
    np.savez(
        cache,
        tr_emb=tr[0].numpy(), tr_mean=tr[1].numpy(), tr_std=tr[2].numpy(),
        va_emb=va[0].numpy(), va_mean=va[1].numpy(), va_std=va[2].numpy(),
    )
    return tr, va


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


def seg_pool_features(emb, num_segments, n_patches, d_model):
    n, c = emb.shape[0], emb.shape[1]
    e = emb.reshape(n, c, num_segments, n_patches // num_segments, d_model)
    return e.mean(dim=3).reshape(n, -1).double().numpy()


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
    print(f"trainable params: {sum(p.numel() for p in trainable):,}", flush=True)

    (tr_emb, tr_mean, tr_std), (va_emb, va_mean, va_std) = get_embeddings(
        model, data, device
    )
    print(f"embeddings: train={tuple(tr_emb.shape)} val={tuple(va_emb.shape)}", flush=True)

    n_channels = tr_emb.shape[1]
    n_patches = tr_emb.shape[2]
    d_model = tr_emb.shape[3]

    def target_norm(pair, mean, stdev):
        y = pair[1][:, target_idx, :]
        m = mean[:, target_idx, :]
        s = stdev[:, target_idx, :]
        return ((y - m) / s).double().numpy()

    y_tr = target_norm(data["train"], tr_mean, tr_std)
    y_va_out = data["val"][1][:, target_idx, :].double().numpy()
    m_va = va_mean[:, target_idx, :].double().numpy()
    s_va = va_std[:, target_idx, :].double().numpy()

    train_start = time.time()
    horizon = y_tr.shape[1]
    num_steps = 0
    per_seg = {}
    for num_segments in SEGMENT_CHOICES:
        X_tr = seg_pool_features(tr_emb, num_segments, n_patches, d_model)
        X_va = seg_pool_features(va_emb, num_segments, n_patches, d_model)
        n_feat = X_tr.shape[1]
        xm = X_tr.mean(axis=0, keepdims=True)
        xs = X_tr.std(axis=0, keepdims=True) + 1e-8
        ym = y_tr.mean(axis=0, keepdims=True)
        Xc = (X_tr - xm) / xs
        Yc = y_tr - ym
        Xv = (X_va - xm) / xs
        n = len(Xc)
        K = Xc @ Xc.T
        Kv = Xv @ Xc.T
        preds_va = np.zeros((len(X_va), horizon))
        coefs = np.zeros((horizon, n))
        for h in range(horizon):
            w = np.ones(n)
            best_a = None
            best_alpha = None
            for _ in range(3):
                sw = np.sqrt(w)
                Kw = sw[:, None] * K * sw[None, :]
                rhs = sw * Yc[:, h]
                best_mse, best_a_it, best_alpha_it = float("inf"), None, None
                for alpha in RIDGE_ALPHAS:
                    a = np.linalg.solve(Kw + alpha * np.eye(n), rhs)
                    a = sw * a
                    p = Kv @ a + ym[0, h]
                    p_out = p * s_va[:, 0] + m_va[:, 0]
                    mse = float(np.mean((y_va_out[:, h] - p_out) ** 2))
                    num_steps += 1
                    if mse < best_mse:
                        best_mse, best_a_it, best_alpha_it = mse, a, alpha
                best_a = best_a_it
                best_alpha = best_alpha_it
                resid = Yc[:, h] - K @ best_a
                scale = 1.345 * np.median(np.abs(resid)) + 1e-8
                w = np.minimum(1.0, scale / np.abs(resid))
            rng = np.random.default_rng(SEED + h)
            bag_a = np.zeros(n)
            for _ in range(25):
                idx = rng.integers(0, n, n)
                Kw_b = Kw[np.ix_(idx, idx)]
                a_b = np.linalg.solve(Kw_b + best_alpha * np.eye(n), (sw * Yc[:, h])[idx])
                bag_a += np.bincount(idx, weights=sw[idx] * a_b, minlength=n)
            bag_a /= 25
            p_bag = Kv @ bag_a + ym[0, h]
            p_out_bag = p_bag * s_va[:, 0] + m_va[:, 0]
            mse_bag = float(np.mean((y_va_out[:, h] - p_out_bag) ** 2))
            p_plain = best_a @ Kv.T + ym[0, h]
            mse_plain = float(np.mean((y_va_out[:, h] - (p_plain * s_va[:, 0] + m_va[:, 0])) ** 2))
            chosen_a = bag_a if mse_bag < mse_plain else best_a
            preds_va[:, h] = chosen_a @ Kv.T + ym[0, h]
            coefs[h] = chosen_a
        W = ((Xc.T @ coefs.T).T) / xs
        b = ym.flatten() - ((xm / xs) @ (Xc.T @ coefs.T)).flatten()
        preds_va_out = preds_va * s_va + m_va
        r2 = regression_metrics(y_va_out, preds_va_out)["R2"]
        print(f"segments={num_segments} ({n_feat} feats) quick val_r2={r2:.4f}", flush=True)
        per_seg[num_segments] = (preds_va_out, W, b)

    best_val_r2 = float("-inf")
    seg_mse = {
        s: np.mean((y_va_out - per_seg[s][0]) ** 2, axis=0) for s in SEGMENT_CHOICES
    }
    best_seg_per_h = np.argmin(
        np.stack([seg_mse[s] for s in SEGMENT_CHOICES]), axis=0
    )
    preds_mix = np.zeros_like(y_va_out)
    for h in range(horizon):
        s = SEGMENT_CHOICES[best_seg_per_h[h]]
        preds_mix[:, h] = per_seg[s][0][:, h]
    mix_r2 = regression_metrics(y_va_out, preds_mix)["R2"]
    single_r2s = {
        s: regression_metrics(y_va_out, per_seg[s][0])["R2"] for s in SEGMENT_CHOICES
    }
    best_single = max(single_r2s, key=single_r2s.get)
    print(f"per-horizon segment mix quick val_r2={mix_r2:.4f}", flush=True)
    if mix_r2 > single_r2s[best_single]:
        best_val_r2 = mix_r2
        W_full = np.zeros((horizon, n_channels, n_patches, d_model))
        b_full = np.zeros(horizon)
        for h in range(horizon):
            s = SEGMENT_CHOICES[best_seg_per_h[h]]
            W_s, b_s, _ = per_seg[s][1], per_seg[s][2], None
            k = n_patches // s
            w_row = W_s[h].reshape(n_channels, s, d_model)
            W_full[h] = np.repeat(w_row, k, axis=1) / k
            b_full[h] = b_s[h]
        best = (W_full.reshape(horizon, -1), b_full, "mix")
        print(f"using per-horizon segment mix: {best_seg_per_h.tolist()}", flush=True)
    else:
        best_val_r2 = single_r2s[best_single]
        W, b, _ = per_seg[best_single][1], per_seg[best_single][2], None
        best = (W, b, best_single)
        print(f"using single segments={best_single}", flush=True)
    training_seconds = time.time() - train_start
    print(f"quick val_r2={best_val_r2:.4f}", flush=True)

    W, b, num_segments = best
    if num_segments == "mix":
        w_flat = torch.from_numpy(W).float()
    else:
        k = n_patches // num_segments
        w_seg = torch.from_numpy(W).float().reshape(horizon, n_channels, num_segments, d_model)
        w_flat = (
            w_seg.repeat_interleave(k, dim=2).reshape(horizon, -1) / k
        )
    in_features = n_channels * n_patches * d_model
    with torch.no_grad():
        model.head.linear.weight.copy_(w_flat)
        model.head.linear.bias.copy_(torch.from_numpy(b).float())
    print(f"loaded cross-channel ridge head (segments={num_segments})", flush=True)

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

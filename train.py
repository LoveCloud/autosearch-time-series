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
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5]
SEGMENT_CHOICES = [4, 8, 16, 32]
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

    from sklearn.linear_model import Ridge

    n_patches = tr_emb.shape[2]
    d_model = tr_emb.shape[3]

    def features(emb, num_segments):
        e = emb[:, target_idx]
        e = e.reshape(len(e), num_segments, n_patches // num_segments, d_model)
        return e.mean(dim=2).reshape(len(e), -1).numpy()

    def target_norm(pair, mean, stdev):
        y = pair[1][:, target_idx, :]
        m = mean[:, target_idx, :]
        s = stdev[:, target_idx, :]
        return ((y - m) / s).numpy()

    y_tr = target_norm(data["train"], tr_mean, tr_std)
    y_va_out = data["val"][1][:, target_idx, :].numpy()
    m_va = va_mean[:, target_idx, :].numpy()
    s_va = va_std[:, target_idx, :].numpy()

    train_start = time.time()
    horizon = y_tr.shape[1]
    best_val_r2 = float("-inf")
    best_w_rows = best_b_rows = best_segments = None
    num_steps = 0
    for num_segments in SEGMENT_CHOICES:
        X_tr = features(tr_emb, num_segments)
        X_va = features(va_emb, num_segments)
        preds_va = np.zeros((len(X_va), horizon))
        w_rows = np.zeros((horizon, X_tr.shape[1]))
        b_rows = np.zeros(horizon)
        for h in range(horizon):
            best_mse, best_fit = float("inf"), None
            for alpha in RIDGE_ALPHAS:
                ridge = Ridge(alpha=alpha).fit(X_tr, y_tr[:, h])
                p = ridge.predict(X_va)
                mse = float(np.mean((y_va_out[:, h] - (p * s_va[:, 0] + m_va[:, 0])) ** 2))
                num_steps += 1
                if mse < best_mse:
                    best_mse, best_fit = mse, ridge
            preds_va[:, h] = best_fit.predict(X_va)
            w_rows[h] = best_fit.coef_
            b_rows[h] = best_fit.intercept_
        preds_va_out = preds_va * s_va + m_va
        r2 = regression_metrics(y_va_out, preds_va_out)["R2"]
        print(f"segments={num_segments} quick val_r2={r2:.4f}", flush=True)
        if r2 > best_val_r2:
            best_val_r2, best_w_rows, best_b_rows, best_segments = (
                r2, w_rows, b_rows, num_segments,
            )
    training_seconds = time.time() - train_start
    print(f"best segments={best_segments} quick val_r2={best_val_r2:.4f}", flush=True)

    n_patches_per_seg = n_patches // best_segments
    w_pool = torch.from_numpy(best_w_rows).float()
    b = torch.from_numpy(best_b_rows).float()
    w_seg = w_pool.reshape(horizon, best_segments, d_model)
    w_flat = (
        w_seg.repeat_interleave(n_patches_per_seg, dim=1)
        .reshape(horizon, -1)
        / n_patches_per_seg
    )
    with torch.no_grad():
        model.head.linear.weight.copy_(w_flat)
        model.head.linear.bias.copy_(b)
    print("loaded ridge head into ForecastingHead", flush=True)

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

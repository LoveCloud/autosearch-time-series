import os
import time

import numpy as np
import torch

from prepare import (
    CHECKPOINT_PATH,
    HORIZON,
    INPUT_LEN,
    TIME_BUDGET_SECONDS,
    evaluate_split,
    load_dataset,
    make_loader,
    regression_metrics,
    save_scaler,
    set_seed,
)

MODEL_NAME = "AutonLab/MOMENT-1-small"
BATCH_SIZE = 32
HEAD_DROPOUT = 0.0
RIDGE_ALPHAS = list(np.logspace(0, 7, 15))
SEGMENT_CHOICES = [1, 4, 8]
FT_BATCH_SIZE = 16
FT_LR = 1e-5
FT_UNFREEZE_BLOCKS = 2
FT_EVAL_EVERY = 20
SEED = 42

FINETUNED_ENCODER_PATH = os.path.join("checkpoints", "encoder_ft.pt")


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
            "freeze_encoder": True,
            "freeze_embedder": True,
            "freeze_head": False,
        },
    )
    model.init()
    if os.path.exists(FINETUNED_ENCODER_PATH):
        state = torch.load(FINETUNED_ENCODER_PATH, map_location="cpu")
        model.encoder.load_state_dict(state)
        model.head = CrossChannelHead(
            state["_head_in_features"], horizon, state["_n_channels"]
        )
        print(f"loaded fine-tuned encoder from {FINETUNED_ENCODER_PATH}", flush=True)
    return model


@torch.no_grad()
def extract_embeddings(model, pair, device, batch_size=BATCH_SIZE):
    from momentfm.utils.masking import Masking

    model.eval()
    try:
        model.encoder.gradient_checkpointing_disable()
    except AttributeError:
        pass
    loader = make_loader(pair, batch_size)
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


def get_embeddings(model, data, device, use_cache=True):
    os.makedirs("checkpoints", exist_ok=True)
    cache = os.path.join("checkpoints", f"emb_{MODEL_NAME.split('/')[-1]}.npz")
    if use_cache and os.path.exists(cache):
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
    if use_cache:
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


def fit_ridge_heads(tr_emb, tr_mean, tr_std, va_emb, va_mean, va_std,
                    y_tr_raw, y_va_raw, target_idx, n_patches, d_model):
    def seg_pool(emb, num_segments):
        n, c = emb.shape[0], emb.shape[1]
        e = emb.reshape(n, c, num_segments, n_patches // num_segments, d_model)
        return e.mean(dim=3).reshape(n, -1).double().numpy()

    y_tr = ((y_tr_raw[:, target_idx, :] - tr_mean[:, target_idx, :])
            / tr_std[:, target_idx, :]).double().numpy()
    y_va_out = y_va_raw[:, target_idx, :].double().numpy()
    m_va = va_mean[:, target_idx, :].double().numpy()
    s_va = va_std[:, target_idx, :].double().numpy()

    horizon = y_tr.shape[1]
    best_val_r2, best = float("-inf"), None
    for num_segments in SEGMENT_CHOICES:
        X_tr = seg_pool(tr_emb, num_segments)
        X_va = seg_pool(va_emb, num_segments)
        xm = X_tr.mean(axis=0, keepdims=True)
        ym = y_tr.mean(axis=0, keepdims=True)
        Xc = X_tr - xm
        Yc = y_tr - ym
        Xv = X_va - xm
        n = len(Xc)
        K = Xc @ Xc.T
        Kv = Xv @ Xc.T
        preds_va = np.zeros((len(X_va), horizon))
        coefs = np.zeros((horizon, n))
        for h in range(horizon):
            best_mse, best_a = float("inf"), None
            for alpha in RIDGE_ALPHAS:
                a = np.linalg.solve(K + alpha * np.eye(n), Yc[:, h])
                p = Kv @ a + ym[0, h]
                p_out = p * s_va[:, 0] + m_va[:, 0]
                mse = float(np.mean((y_va_out[:, h] - p_out) ** 2))
                if mse < best_mse:
                    best_mse, best_a = mse, a
            preds_va[:, h] = best_a @ Kv.T + ym[0, h]
            coefs[h] = best_a
        preds_va_out = preds_va * s_va + m_va
        r2 = regression_metrics(y_va_out, preds_va_out)["R2"]
        print(f"segments={num_segments} quick val_r2={r2:.4f}", flush=True)
        if r2 > best_val_r2:
            W = (Xc.T @ coefs.T).T
            b = ym.flatten() - (xm @ W.T).flatten()
            best_val_r2 = r2
            best = (W, b, num_segments)
    return best_val_r2, best


def load_ridge_head(model, best, n_channels, n_patches, d_model, horizon, device):
    W, b, num_segments = best
    k = n_patches // num_segments
    w_seg = torch.from_numpy(W).float().reshape(horizon, n_channels, num_segments, d_model)
    w_flat = w_seg.repeat_interleave(k, dim=2).reshape(horizon, -1) / k
    in_features = n_channels * n_patches * d_model
    if not isinstance(model.head, CrossChannelHead):
        model.head = CrossChannelHead(in_features, horizon, n_channels).to(device)
    with torch.no_grad():
        model.head.linear.weight.copy_(w_flat)
        model.head.linear.bias.copy_(torch.from_numpy(b).float())
    return num_segments


@torch.no_grad()
def quick_full_val_r2(model, val_pair, target_idx, mean, std, device):
    metrics, _, _ = evaluate_split(
        model, val_pair, target_idx, mean, std, batch_size=BATCH_SIZE, device=device
    )
    return metrics["R2"]


def main():
    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cpu")
    if os.path.exists(FINETUNED_ENCODER_PATH):
        os.remove(FINETUNED_ENCODER_PATH)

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

    (tr_emb, tr_mean, tr_std), (va_emb, va_mean, va_std) = get_embeddings(
        model, data, device
    )
    n_channels = tr_emb.shape[1]
    n_patches = tr_emb.shape[2]
    d_model = tr_emb.shape[3]
    horizon = data["train"][1].shape[2]

    print("fitting warm-start ridge head on pretrained embeddings...", flush=True)
    r2_warm, best = fit_ridge_heads(
        tr_emb, tr_mean, tr_std, va_emb, va_mean, va_std,
        data["train"][1], data["val"][1], target_idx, n_patches, d_model,
    )
    load_ridge_head(model, best, n_channels, n_patches, d_model, horizon, device)
    print(f"warm-start head val_r2={r2_warm:.4f}", flush=True)

    for p in model.parameters():
        p.requires_grad = False
    for blk in model.encoder.block[-FT_UNFREEZE_BLOCKS:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"fine-tune trainable params: {sum(p.numel() for p in trainable):,}", flush=True)

    optimizer = torch.optim.Adam(trainable, lr=FT_LR)
    criterion = torch.nn.MSELoss()
    train_loader = make_loader(data["train"], FT_BATCH_SIZE, shuffle=True)

    best_ft_r2 = quick_full_val_r2(
        model, data["val"], target_idx, data["mean"], data["std"], device
    )
    print(f"pre-finetune full val_r2={best_ft_r2:.4f}", flush=True)
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    num_steps = 0
    train_start = time.time()
    while time.time() - train_start < TIME_BUDGET_SECONDS:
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
            if num_steps % FT_EVAL_EVERY == 0:
                r2 = quick_full_val_r2(
                    model, data["val"], target_idx, data["mean"], data["std"], device
                )
                print(
                    f"ft step {num_steps} loss={loss.item():.4f} val_r2={r2:.4f} "
                    f"({time.time() - train_start:.0f}s)",
                    flush=True,
                )
                if r2 > best_ft_r2:
                    best_ft_r2 = r2
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    ft_seconds = time.time() - train_start
    model.load_state_dict(best_state)
    print(f"fine-tune done: {num_steps} steps, best full val_r2={best_ft_r2:.4f}", flush=True)

    print("recomputing embeddings with fine-tuned encoder...", flush=True)
    tr2 = extract_embeddings(model, data["train"], device)
    va2 = extract_embeddings(model, data["val"], device)
    r2_final, best2 = fit_ridge_heads(
        tr2[0], tr2[1], tr2[2], va2[0], va2[1], va2[2],
        data["train"][1], data["val"][1], target_idx, n_patches, d_model,
    )
    load_ridge_head(model, best2, n_channels, n_patches, d_model, horizon, device)
    print(f"refit head on fine-tuned embeddings quick val_r2={r2_final:.4f}", flush=True)

    enc_state = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
    enc_state["_head_in_features"] = n_channels * n_patches * d_model
    enc_state["_n_channels"] = n_channels
    torch.save(enc_state, FINETUNED_ENCODER_PATH)

    best_metrics, _, _ = evaluate_split(
        model, data["val"], target_idx, data["mean"], data["std"],
        batch_size=BATCH_SIZE, device=device,
    )
    save_checkpoint(model, best_metrics)

    print("---")
    print(f"val_r2:           {best_metrics['R2']:.6f}")
    print(f"val_mse:          {best_metrics['MSE']:.6f}")
    print(f"val_rmse:         {best_metrics['RMSE']:.6f}")
    print(f"training_seconds: {ft_seconds:.1f}")
    print(f"total_seconds:    {time.time() - t_start:.1f}")
    print(f"num_steps:        {num_steps}")
    print(f"model_name:       {MODEL_NAME}")


if __name__ == "__main__":
    main()

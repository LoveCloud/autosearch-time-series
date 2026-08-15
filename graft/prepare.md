---
covers: []
---
# prepare.py

- set_seed · function · L25-L29 — def set_seed(seed: int = 42)
- load_series · function · L32-L41 — def load_series(csv_path: str = CSV_PATH)
- split_windows · function · L44-L64 — def split_windows(values: np.ndarray, train_ratio=0.8, val_ratio=0.1)
- make · function · L50-L58 — def make(start_lo: int, start_hi: int)
- standardize · function · L67-L77 — def standardize(train, val, test)
- norm · function · L71-L75 — def norm(pair)
- load_dataset · function · L80-L95 — def load_dataset(csv_path: str = CSV_PATH)
- make_loader · function · L98-L99 — def make_loader(pair, batch_size: int, shuffle: bool = False)
- predict_target · function · L103-L112 — def predict_target(model, pair, target_idx, batch_size: int = 32, device=DEVICE)
- regression_metrics · function · L115-L123 — def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray)
- evaluate_split · function · L126-L131 — def evaluate_split(model, pair, target_idx, mean, std, batch_size: int = 32, device=DEVICE)
- save_scaler · function · L134-L145 — def save_scaler(mean, std, feature_cols, target_idx, split_info)
- write_metrics · function · L148-L151 — def write_metrics(metrics: dict, path: str = os.path.join(RESULTS_DIR, "metrics.json"))

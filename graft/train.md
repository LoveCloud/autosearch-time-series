---
covers: []
---
# train.py

- create_model · function · L28-L43 — def create_model(horizon: int = HORIZON)
- extract_embeddings · function · L47-L76 — def extract_embeddings(model, pair, device)
- save_checkpoint · function · L79-L90 — def save_checkpoint(model, val_metrics)
- main · function · L93-L198 — def main()
- features · function · L122-L125 — def features(emb, num_segments)
- target_norm · function · L127-L131 — def target_norm(pair, mean, stdev)

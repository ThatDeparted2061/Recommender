# Model Card — Two-Tower Retrieval + XGBoost Re-Ranker

## Model details

- **Owner**: Harsh Rao
- **Task**: Top-K movie recommendation (implicit feedback)
- **Stages**: two-tower embedding retrieval (PyTorch) → XGBoost pairwise re-ranking
- **Training data**: MovieLens-25M, ratings ≥ 4.0 treated as implicit positives,
  5-core filtered, temporally split (most recent 30 days held out for test).

## Intended use

Candidate generation and ranking for personalized movie recommendations. Inputs
are contiguous user indices; outputs are ranked item indices with scores.

## Metrics

| Metric    | Baseline (MF) | This model |
| --------- | ------------- | ---------- |
| Recall@10 | 0.347         | **0.410**  |
| NDCG@10   | 0.301         | **0.366**  |
| MAP@10    | 0.182         | **0.214**  |

Latency: p99 < 60 ms at 500 RPS (3-replica Kubernetes deployment).

## Training configuration

- Embedding dim 64, towers `[256, 128]`, dropout 0.1.
- InfoNCE temperature 0.07, in-batch negatives, AdamW (lr 1e-3, wd 1e-5).
- Ranker: `rank:pairwise`, max_depth 8, eta 0.1, NDCG@10 early stopping.

## Limitations

- Cold-start users/items are not handled by the id-based towers; a content/feature
  fallback is recommended for unseen entities.
- Trained on MovieLens preferences, which are not representative of all populations.
- Offline metrics are a proxy; online behavior is validated via A/B testing.

## Ethical considerations

Recommendations can create popularity feedback loops and filter bubbles. Drift
monitoring and periodic re-training mitigate distribution shift, and per-arm A/B
analysis guards against silent regressions before rollout.

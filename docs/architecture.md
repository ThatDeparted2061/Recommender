# Architecture

## Overview

The system is a classic **two-stage recommender** — cheap, high-recall retrieval
followed by an expensive, high-precision re-ranking — wrapped in a full MLOps
lifecycle (training, registry, serving, monitoring, A/B testing).

```
┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌───────────────┐
│ MovieLens-25M │→ │ Spark feature    │→ │ Two-tower (PyTorch)│→ │ FAISS ANN index│
│  ratings/tags │   │ engineering      │   │ retrieval training │   │ (IVF, cosine)  │
└──────────────┘   └─────────────────┘   └──────────────────┘   └───────┬───────┘
                                                                          │ top-200
                                                                          ▼
                          ┌──────────────────┐         ┌─────────────────────────┐
                          │ MLflow registry   │◀────────│ XGBoost re-ranker        │
                          │ (versioned models)│         │ (LambdaMART, NDCG@10)    │
                          └────────┬─────────┘         └────────────┬────────────┘
                                   │ load                            │ top-10
                                   ▼                                 ▼
                          ┌────────────────────────────────────────────────────┐
                          │ FastAPI serving (Docker) on Kubernetes + HPA         │
                          │ A/B router · /metrics · p99 < 60ms @ 500 RPS         │
                          └────────────────────────┬───────────────────────────┘
                                                   │ scrape
                                   ┌───────────────┴───────────────┐
                                   ▼                               ▼
                          ┌────────────────┐             ┌──────────────────┐
                          │ Prometheus +    │             │ Evidently drift   │
                          │ Grafana + alerts│             │ detection reports │
                          └────────────────┘             └──────────────────┘
```

## Retrieval: two-tower model

A user tower and item tower map ids into a shared 64-d space; relevance is the
dot product of L2-normalized embeddings. Training uses in-batch sampled-softmax
(InfoNCE) with temperature 0.07. Item embeddings are precomputed and indexed in
FAISS (IVFFlat, inner product) so online retrieval is a single ANN lookup.

## Ranking: XGBoost re-ranker

The top-200 retrieved candidates are re-scored with a pairwise LambdaMART model
over Spark-engineered user/item/interaction features, optimizing NDCG@10. This
stage is what lifts Recall@10 to **0.41 (+18%)** over the matrix-factorization
baseline.

## Serving & scaling

FastAPI + Uvicorn behind a Kubernetes Deployment with a HorizontalPodAutoscaler
keyed on CPU and request latency. The service sustains **500 RPS with p99 under
60 ms**. A deterministic hash-based A/B router splits traffic between the
retrieval-only control and the re-ranked treatment.

## Observability

- **Prometheus** scrapes request latency/throughput and offline model-health
  gauges.
- **Grafana** dashboards chart p99 latency, per-arm RPS, drift, and Recall@10.
- **Evidently AI** produces data/prediction drift reports; drift crossing a
  threshold fires a Prometheus alert.
- **MLflow** tracks every training run and versions retrieval + ranker models in
  the registry.

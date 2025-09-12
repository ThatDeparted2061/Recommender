"""recsys: end-to-end MLOps recommendation system.

Two-tower retrieval + XGBoost re-ranking trained on MovieLens-25M, served
behind FastAPI with MLflow model registry, drift detection, and Prometheus
metrics.
"""

__version__ = "0.1.0"

"""XGBoost re-ranking stage.

The two-tower model retrieves a few hundred candidates per user; the ranker
re-scores them with rich Spark-engineered features (popularity, recency, genre
affinity, etc.) under a pairwise LambdaMART objective optimizing NDCG@10. This
two-stage design is what lifts Recall@10 over the retrieval-only candidate set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xgboost as xgb


@dataclass
class RankerConfig:
    objective: str = "rank:pairwise"
    eval_metric: str = "ndcg@10"
    max_depth: int = 8
    eta: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    num_boost_round: int = 400
    early_stopping_rounds: int = 30
    extra: dict = field(default_factory=dict)

    def params(self) -> dict:
        return {
            "objective": self.objective,
            "eval_metric": self.eval_metric,
            "max_depth": self.max_depth,
            "eta": self.eta,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "tree_method": "hist",
            **self.extra,
        }


class XGBRanker:
    """Thin wrapper around ``xgboost.train`` with grouped (per-user) ranking."""

    def __init__(self, config: RankerConfig | None = None):
        self.config = config or RankerConfig()
        self.booster: xgb.Booster | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        group: list[int],
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        group_val: list[int] | None = None,
    ) -> "XGBRanker":
        dtrain = xgb.DMatrix(X, label=y)
        dtrain.set_group(group)
        evals = [(dtrain, "train")]
        if X_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            dval.set_group(group_val)
            evals.append((dval, "val"))
        self.booster = xgb.train(
            self.config.params(),
            dtrain,
            num_boost_round=self.config.num_boost_round,
            evals=evals,
            early_stopping_rounds=self.config.early_stopping_rounds,
            verbose_eval=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Ranker is not trained")
        return self.booster.predict(xgb.DMatrix(X))

    def save(self, path: str | Path) -> None:
        assert self.booster is not None
        self.booster.save_model(str(path))

    def load(self, path: str | Path) -> "XGBRanker":
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))
        return self

"""Online feature-store client for low-latency re-ranking features.

At serving time the ranker needs the same user/item features computed offline by
Spark. In production these are served from a key-value store (Redis/DynamoDB);
this module provides a thin interface plus an in-memory implementation backed by
the offline Parquet tables for local development and tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from recsys.training.train_ranker import FEATURE_COLUMNS


class FeatureStore(Protocol):
    def user(self, user_id: int) -> dict[str, float]: ...
    def items(self, item_ids: np.ndarray) -> pd.DataFrame: ...


class ParquetFeatureStore:
    """In-memory store loaded from the offline feature tables."""

    def __init__(self, features_dir: str | Path):
        d = Path(features_dir)
        self._users = pd.read_parquet(d / "user_features").set_index("userId")
        self._items = pd.read_parquet(d / "item_features").set_index("movieId")

    def user(self, user_id: int) -> dict[str, float]:
        if user_id not in self._users.index:
            return {}
        return self._users.loc[user_id].to_dict()

    def items(self, item_ids: np.ndarray) -> pd.DataFrame:
        return self._items.reindex(item_ids).fillna(0.0)

    def assemble(self, user_id: int, item_ids: np.ndarray, retrieval_scores: np.ndarray) -> np.ndarray:
        """Build the ranker feature matrix for a batch of candidates."""
        u = self.user(user_id)
        it = self.items(item_ids)
        n = len(item_ids)
        feats = np.zeros((n, len(FEATURE_COLUMNS)), dtype=np.float32)
        for j, col in enumerate(FEATURE_COLUMNS):
            if col == "retrieval_score":
                feats[:, j] = retrieval_scores
            elif col in it.columns:
                feats[:, j] = it[col].to_numpy(dtype=np.float32)
            elif col in u:
                feats[:, j] = float(u[col])
        return feats

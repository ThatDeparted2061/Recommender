"""Preprocess raw MovieLens ratings into model-ready interactions.

Steps:
  1. Binarize ratings into implicit positives using ``rating_threshold``.
  2. Filter sparse users/items (k-core style) to stabilize embeddings.
  3. Contiguously re-index user/item ids (required for embedding tables).
  4. Temporal train/val/test split using the most recent interactions as test.

Outputs Parquet partitions under ``data/processed`` plus the id-mapping tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def _kcore_filter(df: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    prev = -1
    while len(df) != prev:
        prev = len(df)
        uc = df.groupby("userId").size()
        df = df[df.userId.isin(uc[uc >= min_user].index)]
        ic = df.groupby("movieId").size()
        df = df[df.movieId.isin(ic[ic >= min_item].index)]
    return df


def _reindex(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, dict[int, int]]:
    uniques = np.sort(df[col].unique())
    mapping = {int(v): i for i, v in enumerate(uniques)}
    df[f"{col}_idx"] = df[col].map(mapping).astype(np.int64)
    return df, mapping


def temporal_split(df: pd.DataFrame, holdout_days: int) -> dict[str, pd.DataFrame]:
    cutoff = df.timestamp.max() - holdout_days * 86400
    test = df[df.timestamp > cutoff]
    train_full = df[df.timestamp <= cutoff]
    val_cut = train_full.timestamp.max() - holdout_days * 86400
    val = train_full[train_full.timestamp > val_cut]
    train = train_full[train_full.timestamp <= val_cut]
    return {"train": train, "val": val, "test": test}


def main() -> None:
    cfg = load_config()
    raw = Path(cfg.paths.raw_dir) / "ml-25m"
    out = Path(cfg.paths.processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    log.info("Loading ratings")
    ratings = pd.read_csv(raw / "ratings.csv")
    ratings = ratings[ratings.rating >= cfg.data.rating_threshold].copy()
    log.info("Positives after thresholding: %d", len(ratings))

    ratings = _kcore_filter(
        ratings, cfg.data.min_user_interactions, cfg.data.min_item_interactions
    )
    log.info("Interactions after k-core: %d", len(ratings))

    ratings, user_map = _reindex(ratings, "userId")
    ratings, item_map = _reindex(ratings, "movieId")

    splits = temporal_split(ratings, cfg.data.test_holdout_days)
    for name, frame in splits.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
        log.info("%s: %d rows", name, len(frame))

    pd.Series(user_map).to_frame("idx").to_parquet(out / "user_map.parquet")
    pd.Series(item_map).to_frame("idx").to_parquet(out / "item_map.parquet")
    log.info("Wrote processed splits and id maps to %s", out)


if __name__ == "__main__":
    main()

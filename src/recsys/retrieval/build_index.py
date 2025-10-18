"""Materialize item embeddings from the trained two-tower model and build ANN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from recsys.models.two_tower import TwoTower
from recsys.retrieval.ann_index import ANNIndex
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)


def load_model(ckpt_path: Path) -> TwoTower:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    tt = ckpt["config"]
    model = TwoTower(
        ckpt["num_users"], ckpt["num_items"], embedding_dim=tt["embedding_dim"],
        user_hidden=tt["user_hidden"], item_hidden=tt["item_hidden"],
        dropout=tt["dropout"], temperature=tt["temperature"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main() -> None:
    cfg = load_config()
    rcfg = cfg.model["retrieval"]
    artifacts = Path(cfg.paths.artifacts_dir)
    model = load_model(artifacts / "two_tower.pt")

    num_items = model.item_tower.embedding.num_embeddings
    item_ids = np.arange(num_items, dtype=np.int64)
    with torch.no_grad():
        emb = model.item_embeddings(torch.arange(num_items)).numpy()
    log.info("Computed %d item embeddings (dim=%d)", num_items, emb.shape[1])

    index = ANNIndex(emb.shape[1], nlist=rcfg["nlist"], nprobe=rcfg["nprobe"])
    index.build(emb, item_ids)
    index.save(cfg.paths.index_path, cfg.paths.item_map_path)
    log.info("Wrote FAISS index to %s", cfg.paths.index_path)


if __name__ == "__main__":
    main()

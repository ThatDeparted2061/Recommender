"""Train the two-tower retrieval model with InfoNCE and log to MLflow."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from recsys.models.dataset import InteractionDataset
from recsys.models.two_tower import TwoTower
from recsys.training.mlflow_utils import log_metrics, log_params, mlflow_run, register_model
from recsys.utils.config import load_config
from recsys.utils.logging import get_logger
from recsys.utils.seed import set_seed

log = get_logger(__name__)


def _num_entities(processed_dir: Path) -> tuple[int, int]:
    users = pd.read_parquet(processed_dir / "user_map.parquet")
    items = pd.read_parquet(processed_dir / "item_map.parquet")
    return len(users), len(items)


def train() -> None:
    cfg = load_config()
    set_seed(cfg.seed)
    tt = cfg.model["two_tower"]
    processed = Path(cfg.paths.processed_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    num_users, num_items = _num_entities(processed)
    log.info("Training two-tower on %d users / %d items (device=%s)", num_users, num_items, device)

    ds = InteractionDataset(str(processed / "train.parquet"))
    loader = DataLoader(ds, batch_size=tt["batch_size"], shuffle=True, drop_last=True)

    model = TwoTower(
        num_users,
        num_items,
        embedding_dim=tt["embedding_dim"],
        user_hidden=tt["user_hidden"],
        item_hidden=tt["item_hidden"],
        dropout=tt["dropout"],
        temperature=tt["temperature"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tt["learning_rate"], weight_decay=tt["weight_decay"])

    artifacts = Path(cfg.paths.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    ckpt = artifacts / "two_tower.pt"

    with mlflow_run(cfg.mlflow.tracking_uri, cfg.mlflow.experiment, "two_tower"):
        log_params(tt)
        for epoch in range(tt["epochs"]):
            model.train()
            running = 0.0
            for users, items in loader:
                users, items = users.to(device), items.to(device)
                opt.zero_grad()
                loss = model.info_nce_loss(users, items)
                loss.backward()
                opt.step()
                running += loss.item()
            avg = running / len(loader)
            log.info("epoch %d | infonce_loss=%.4f", epoch, avg)
            log_metrics({"train_loss": avg}, step=epoch)

        torch.save({"state_dict": model.state_dict(), "num_users": num_users,
                    "num_items": num_items, "config": tt}, ckpt)
        register_model(str(ckpt), "two_tower", cfg.mlflow.registered_retrieval_model)
    log.info("Saved retrieval checkpoint to %s", ckpt)


if __name__ == "__main__":
    train()

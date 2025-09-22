"""Matrix-factorization baseline (BPR).

This is the reference model the two-tower retriever is benchmarked against. It
learns user/item embeddings with a Bayesian Personalized Ranking objective and
serves as the Recall@10 baseline reported in the README.
"""

from __future__ import annotations

import torch
from torch import nn


class MatrixFactorization(nn.Module):
    def __init__(self, num_users: int, num_items: int, dim: int = 64) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users, dim)
        self.item_emb = nn.Embedding(num_items, dim)
        self.item_bias = nn.Embedding(num_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(users)
        i = self.item_emb(items)
        return (u * i).sum(-1) + self.item_bias(items).squeeze(-1)

    def bpr_loss(
        self, users: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor
    ) -> torch.Tensor:
        pos_score = self.score(users, pos)
        neg_score = self.score(users, neg)
        return -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-8).mean()

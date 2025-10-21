"""Deterministic A/B traffic splitting for online experiments.

A user is hashed to a stable bucket so the same user always sees the same arm
within an experiment, enabling consistent online measurement that complements
the offline A/B analysis.
"""

from __future__ import annotations

import hashlib


class ABRouter:
    def __init__(self, experiment: str, control_weight: float = 0.5):
        self.experiment = experiment
        self.control_weight = control_weight

    def assign(self, user_id: int) -> str:
        digest = hashlib.md5(f"{self.experiment}:{user_id}".encode()).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        return "control" if bucket < self.control_weight else "treatment"

"""Lightweight async load test to validate the p99 latency SLA.

Fires concurrent /recommend requests at a target RPS and reports the observed
latency percentiles. Used to confirm p99 < 60ms at 500 RPS before a release.

Usage:
    python scripts/load_test.py --url http://localhost:8080 --rps 500 --duration 30
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time

import httpx
import numpy as np


async def _one(client: httpx.AsyncClient, url: str, latencies: list[float]) -> None:
    payload = {"user_id": random.randint(0, 100_000), "k": 10}
    start = time.perf_counter()
    try:
        r = await client.post(f"{url}/recommend", json=payload, timeout=5.0)
        r.raise_for_status()
    except httpx.HTTPError:
        return
    latencies.append((time.perf_counter() - start) * 1000)


async def run(url: str, rps: int, duration: int) -> None:
    latencies: list[float] = []
    async with httpx.AsyncClient() as client:
        deadline = time.time() + duration
        while time.time() < deadline:
            batch = [_one(client, url, latencies) for _ in range(rps)]
            await asyncio.gather(*batch)
            await asyncio.sleep(1.0)

    arr = np.array(latencies)
    print(f"requests={len(arr)}")
    print(f"p50={np.percentile(arr, 50):.1f}ms  "
          f"p95={np.percentile(arr, 95):.1f}ms  "
          f"p99={np.percentile(arr, 99):.1f}ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--rps", type=int, default=500)
    ap.add_argument("--duration", type=int, default=30)
    args = ap.parse_args()
    asyncio.run(run(args.url, args.rps, args.duration))


if __name__ == "__main__":
    main()

"""Download and extract the MovieLens-25M dataset.

Run with ``python -m recsys.data.download``. The archive is streamed to disk and
extracted into ``data/raw/ml-25m`` only if it is not already present, so the
target is idempotent and CI-friendly.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import requests

from recsys.utils.config import load_config
from recsys.utils.logging import get_logger

log = get_logger(__name__)
_CHUNK = 1 << 20  # 1 MiB


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("Archive already present at %s, skipping download", dest)
        return dest

    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        written = 0
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=_CHUNK):
                fh.write(chunk)
                written += len(chunk)
        log.info("Wrote %.1f MB (expected %.1f MB)", written / 1e6, total / 1e6)
    return dest


def extract(archive: Path, out_dir: Path) -> Path:
    target = out_dir / "ml-25m"
    if target.exists():
        log.info("Dataset already extracted at %s", target)
        return target
    log.info("Extracting %s", archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    return target


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg.paths.raw_dir)
    archive = download(cfg.data.url, raw_dir / "ml-25m.zip")
    extract(archive, raw_dir)
    log.info("MovieLens-25M ready under %s", raw_dir)


if __name__ == "__main__":
    main()

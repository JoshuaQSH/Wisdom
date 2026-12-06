"""Project paths, atomic results and experiment provenance."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/shared/storage/cs/scratch/lrr550/datasets")
WEIGHTS = ROOT / "models_info/saved_models/foundation"
RESULTS = ROOT / "results/foundation_models"
RESEARCH = ROOT / "research/foundation_models"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(data) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def atomic(path: Path, writer) -> None:
    """Write a result to a private file, then publish by same-directory rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        partial = Path(handle.name)
    try:
        writer(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def json_result(path: Path, data) -> None:
    atomic(
        path,
        lambda pending: pending.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        ),
    )


def ledger(record: dict) -> None:
    path = RESEARCH / "experiments.jsonl"
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), **record}
    with path.open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def revision() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def configure() -> None:
    """Route runtime caches to the fixed project and data locations."""
    os.environ.setdefault("HF_HOME", str(WEIGHTS / "hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(WEIGHTS / "hf" / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(DATA / "wisdom-foundation-hf-cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(RESULTS / ".cache" / "mpl"))

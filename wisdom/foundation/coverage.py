"""Bridge feature and circuit scalar matrices into WISDOM combinations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wisdom.clustering.assign import fit_per_neuron
from wisdom.core.compute import combinations_coverage


@dataclass(frozen=True)
class Quantizer:
    units: tuple[str, ...]
    centers: tuple[np.ndarray, ...]

    @property
    def sizes(self) -> dict[str, int]:
        return dict(zip(self.units, map(len, self.centers)))

    def assign(self, values: np.ndarray) -> np.ndarray:
        """Nearest-center IDs per unit. A missing measurement is coded -1."""
        if values.ndim != 2 or values.shape[1] != len(self.units):
            raise ValueError("Assignment matrix does not match the frozen unit order")
        assigned = np.full(values.shape, -1, dtype=np.int32)
        for j, centers in enumerate(self.centers):
            good = np.isfinite(values[:, j])
            cuts = (centers[:-1] + centers[1:]) / 2
            assigned[good, j] = np.searchsorted(cuts, values[good, j])
        return assigned


def quantize(
    build: np.ndarray, units: tuple[str, ...], method: str, clusters: int, seed: int
) -> Quantizer:
    """Fit per-unit legacy WISDOM clustering on build rows only."""
    if (
        not units
        or len(units) != len(set(units))
        or build.ndim != 2
        or build.shape[1] != len(units)
    ):
        raise ValueError("Need an ordered matrix with unique, nonempty unit IDs")
    if method not in {"KMeans", "MiniBatchKMeans"} or clusters < 2:
        raise ValueError("Choose KMeans or MiniBatchKMeans with at least two clusters")
    samples = {j: col[np.isfinite(col)] for j, col in enumerate(build.T)}
    if any(len(np.unique(v)) < clusters for v in samples.values()):
        raise ValueError("A selected unit has too few observed states on build")
    with_seed = dict(n_clusters=clusters, random_state=seed, n_init=5)
    groups = fit_per_neuron({"units": samples}, method=method, params=with_seed)[
        "units"
    ]
    centers = tuple(np.unique(groups[j]["centers"].ravel()) for j in range(len(units)))
    if any(len(c) != clusters for c in centers):
        raise ValueError("Fitted cardinality differs from requested matched regime")
    return Quantizer(units, centers)


def coverage(ids: np.ndarray, sizes: dict[str, int]) -> dict:
    """Count complete tuples and report both the fixed denominator and validity."""
    if not sizes:
        return {
            "covered": 0,
            "total": 0,
            "coverage": None,
            "valid": 0,
            "max_attainable": None,
        }
    if ids.ndim != 2 or ids.shape[1] != len(sizes):
        raise ValueError("Assignment width differs from the frozen group")
    cardinalities = np.asarray(list(sizes.values()))
    valid = ((ids >= 0) & (ids < cardinalities)).all(axis=1)
    assignments = [dict(zip(sizes, map(int, row))) for row in ids[valid]]
    rate, total, attainable = combinations_coverage(assignments, sizes)
    return {
        "covered": len(set(map(tuple, ids[valid]))),
        "total": total,
        "coverage": rate,
        "valid": int(valid.sum()),
        "max_attainable": attainable,
    }


def catalogue_coverage(hits: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """Union of observed node/edge/path hits against a frozen reference set."""
    seen = np.any(hits == 1, axis=0)
    denominator = len(seen)
    evaluated = np.isfinite(hits).all(axis=1)
    return {
        "covered": int(seen.sum()),
        "total": denominator,
        "coverage": float(seen.mean()) if denominator else None,
        "valid": int(evaluated.sum()),
        "evaluated": len(hits),
        "weighted": float(weights[seen].sum() / weights.sum())
        if weights is not None and weights.sum() > 0
        else None,
    }

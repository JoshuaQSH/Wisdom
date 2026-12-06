"""Frozen validation search and paired WISDOM RQ2–RQ5 evaluation."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter
import csv
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from wisdom.search import run_bo
from .artifacts import atomic, json_result, key, read
from .circuits import catalogue, circuit_matrix, observations
from .coverage import Quantizer, catalogue_coverage, coverage, quantize
from .measure import collection_files, read_traces


def _load(folder, split):
    jp, ap = collection_files(folder, split)
    meta = read(jp)
    with np.load(ap) as arrays:
        return meta, {k: arrays[k] for k in arrays}


def _circuit_scores(ref):
    return {
        f"importance_{m}": np.asarray([[s[m] for s in ref["items"]]])
        for m in ("weight", "magnitude")
    }


def _eligible(x, n_clusters, min_valid):
    return np.asarray(
        [
            j
            for j, c in enumerate(x.T)
            if np.isfinite(c).mean() >= min_valid
            and len(np.unique(c[np.isfinite(c)])) >= n_clusters
        ]
    )


def _rank(x, importance, minimum, clusters, size, ranking, seed):
    eligible = _eligible(x, clusters, minimum)
    if len(eligible) < size:
        raise ValueError(f"{len(eligible)} eligible units for {size} monitored units")
    if ranking == "random":
        return np.random.default_rng(seed).choice(eligible, size, replace=False)
    rank = (
        np.nanmean(importance, axis=0)
        if ranking == "importance"
        else np.nanmean(np.abs(x), axis=0)
    )
    return eligible[np.argsort(-rank[eligible], kind="stable")[:size]]


def _fit(build, signal, names, config, knobs, seed):
    selected = _rank(
        build,
        signal,
        config["min_valid"],
        knobs["n_clusters"],
        config["group_size"],
        knobs["ranking"],
        seed,
    )
    quantizer = quantize(
        build[:, selected],
        tuple(names[j] for j in selected),
        knobs["method"],
        knobs["n_clusters"],
        seed,
    )
    return selected, quantizer


def _frozen(selected, fit, knobs):
    return {
        "columns": selected.tolist(),
        "units": list(fit.units),
        "centers": [x.tolist() for x in fit.centers],
        "parameters": knobs,
        "denominator": prod(fit.sizes.values()),
    }


def _unpack(frozen):
    return Quantizer(
        tuple(frozen["units"]), tuple(np.asarray(x) for x in frozen["centers"])
    )


def _sets(records):
    clean = np.flatnonzero([r["edit"] is None for r in records])
    guided = np.flatnonzero([r["guided"] for r in records])
    variants = defaultdict(list)
    for i, r in enumerate(records):
        if r["edit"] is not None:
            variants[r["parent_row"]].append(i)
    return clean, guided, variants


def _correlation(x, y, metric="spearman"):
    x, y = np.asarray(x), np.asarray(y)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    return float((spearmanr if metric == "spearman" else pearsonr)(x, y).statistic)


def _representativeness(records, clean, size, n, rng):
    labels = np.array([r["category"] for r in records], dtype=str)
    domains = np.unique(labels[clean])
    if len(domains) < 2 or len(clean) < size:
        return []
    pools = {category: clean[labels[clean] == category] for category in domains}
    result = []
    for i in range(n):
        dominant = pools[domains[i % len(domains)]]
        target = min(
            len(dominant), round(size * np.linspace(1 / len(domains), 1.0, 7)[i % 7])
        )
        first = rng.choice(dominant, target, replace=False)
        rest = np.setdiff1d(clean, first)
        # Draw other categories approximately uniformly whenever feasible.
        other = rest[labels[rest] != domains[i % len(domains)]]
        if len(other) >= size - target:
            rest = other
        suite = np.concatenate((first, rng.choice(rest, size - target, replace=False)))
        p = np.unique(labels[suite], return_counts=True)[1] / size
        evenness = float(-np.sum(p * np.log(p)) / np.log(len(domains)))
        result.append((suite, evenness))
    return result


def _novelty(ids, fault, rng, fraction):
    """Prioritize new complete tuples with seeded tie breaks, then any remainder."""
    n = len(ids)
    budget = max(1, int(n * fraction))
    order = rng.permutation(n)
    seen = set()
    novel = []
    for i in order:
        t = tuple(ids[i])
        if min(t) >= 0 and t not in seen:
            novel.append(i)
            seen.add(t)
    seen_positions = set(novel)
    ordered = novel + [i for i in order if i not in seen_positions]
    denom = min(budget, int(fault.sum()))
    return {
        "utility": int(fault[ordered[:budget]].sum()) / denom if denom else None,
        "faults_first": int(fault[ordered[:budget]].sum()),
        "budget": budget,
        "total_faults": int(fault.sum()),
        "random_faults_first": int(fault[order[:budget]].sum()),
    }


def _utility(ids, sizes, records, config, seed):
    rng = np.random.default_rng(seed)
    clean, guided, _ = _sets(records)
    # One item per parent on the fixed validation candidate pool: prefer the
    # predetermined importance-guided edit when it is eligible.
    eligible = {records[i]["parent_row"]: i for i in guided}
    pool = np.asarray([eligible.get(int(i), int(i)) for i in clean])
    f = _novelty(
        ids[pool],
        np.asarray([records[i]["fault"] for i in pool]),
        rng,
        config["selection_fraction"],
    )
    suites = _representativeness(
        records, clean, min(config["suite_size"], len(clean)), 28, rng
    )
    d = _correlation(
        [coverage(ids[subset], sizes)["coverage"] for subset, _ in suites],
        [external for _, external in suites],
    )
    parent = np.asarray([records[i]["parent_row"] for i in guided], dtype=int)
    paired = (ids[guided] >= 0).all(1) & (ids[parent] >= 0).all(1)
    stability = (
        float(np.all(ids[guided[paired]] == ids[parent[paired]], axis=1).mean())
        if paired.any()
        else None
    )
    return {
        "fault_yield": f["utility"],
        "diversity": d,
        "stability": stability,
        "valid_rate": float((ids >= 0).all(1).mean()),
        "yield_details": f,
    }


def resumable_search(
    space, default, objective, path, fingerprint, seed, n_init, n_iter
):
    """Resume deterministic BO by replaying recorded objective values from disk."""
    history = (
        read(path) if path.exists() else {"fingerprint": fingerprint, "trials": {}}
    )
    if history["fingerprint"] != fingerprint:
        raise ValueError(
            "Persisted trials refer to a different validation pool or budget"
        )

    def trial(knobs):
        digest = key(knobs)
        if digest not in history["trials"]:
            history["trials"][digest] = {"config": knobs, **objective(knobs)}
            json_result(path, history)
        return history["trials"][digest]

    candidates = [dict(zip(space, values)) for values in product(*space.values())]
    if not 1 <= n_init + n_iter <= len(candidates):
        raise ValueError("Trial budget must fit the finite search space")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        bo, _ = run_bo(
            space,
            lambda cfg: trial(cfg)["score"],
            random_state=seed,
            backend="sklearn",
            n_init=n_init,
            n_iter=n_iter,
        )
    rng = np.random.default_rng(seed)
    random = [
        trial(candidates[i])
        for i in rng.choice(len(candidates), n_init + n_iter, replace=False)
    ]
    ordered = [trial(p) for p, _ in bo.history]

    def winner(trials):
        feasible = sorted(
            [e for e in trials if e["feasible"]], key=lambda e: -e["score"]
        )
        return feasible[0] if feasible else None, feasible[:4]

    best, finalists = winner(ordered)
    rand, _ = winner(random)
    result = {
        "bo": best,
        "random_search": rand,
        "default": trial(default),
        "finalists": finalists,
        "backend": bo.backend,
        "bo_attempts": len(ordered),
        "random_attempts": len(random),
        "bo_history": [
            {"config": e["config"], "score": e["score"], "feasible": e["feasible"]}
            for e in ordered
        ],
        "random_history": [
            {"config": e["config"], "score": e["score"], "feasible": e["feasible"]}
            for e in random
        ],
    }
    history["complete"] = result
    json_result(path, history)
    return result


def search(folder: Path, config: dict, seed: int):
    """Select and persist all representations and clustering without opening test data."""
    from .measure import trace_files

    if folder.joinpath("frozen.json").exists():
        snapshot = read(folder / "frozen.json")
        if snapshot["config_hash"] != key(config):
            raise ValueError("Test lock has a different experiment configuration")
        return {"frozen_sha256": snapshot["sha256"], "already_locked": True}
    b, build = _load(folder, "build")
    val, validation = _load(folder, "bo_val")
    if (
        b["split_hash"] != val["split_hash"]
        or b["dictionary_sha256"] != val["dictionary_sha256"]
    ):
        raise ValueError(
            "Build and validation must share the locked split and dictionary"
        )
    t = config["search"]
    ref = None
    modes = ["sae", "native", "frozen_sae"]
    if (trace_files(folder, "build") / "header.json").exists():
        build_graphs = read_traces(folder, "build", b["records"])
        val_graphs = read_traces(folder, "bo_val", val["records"])
        g = config["graphs"]
        namespace = key(
            [b["model"], config["models"]["plt"], b["task"], b["split_hash"], g]
        )
        ref = catalogue(
            build_graphs,
            namespace,
            limit=g["catalogue_size"],
            threshold=g["edge_threshold"],
            min_prevalence=g["min_prevalence"],
        )
        json_result(folder / "catalogue.json", ref)
        if ref["items"]:
            build["circuit"] = circuit_matrix(build_graphs, ref)
            validation["circuit"] = circuit_matrix(val_graphs, ref)
            score = _circuit_scores(ref)
            build["importance_circuit"] = score["importance_weight"]
            modes.append("circuit")
    locked = {
        "config_hash": key(config),
        "split_hash": b["split_hash"],
        "build_hash": b["content_hash"],
        "validation_hash": val["content_hash"],
        "checkpoint_sha256": b["dictionary_sha256"],
        "catalogue_sha256": ref["sha256"] if ref else None,
        "model": b["model"],
        "seeds": {},
    }
    with threadpool_limits(limits=1):
        for rep in modes:
            is_circuit = rep == "circuit"
            indices = (
                [
                    i
                    for i, u in enumerate(ref["items"])
                    if u["kind"] in {"edge", "path"}
                    and u["nodes"][-1].startswith("target:")
                ]
                if is_circuit
                else list(range(build[rep].shape[1]))
            )
            prefix = key(
                [
                    b["model"],
                    b["hook"],
                    None if rep == "native" else b["dictionary_sha256"],
                ]
            )
            names = [
                ref["items"][j]["id"] if is_circuit else f"{prefix}:{rep}:{j}"
                for j in indices
            ]
            a = build[rep][:, indices]
            scores = build[f"importance_{rep}"][:, indices]
            v = validation[rep][:, indices]
            for rng_seed in config["seeds"]:

                def objective(knobs):
                    started = perf_counter()
                    try:
                        chosen, q = _fit(a, scores, names, t, knobs, rng_seed)
                        ids = q.assign(v[:, chosen])
                        terms = _utility(ids, q.sizes, val["records"], t, rng_seed)
                        elapsed = perf_counter() - started
                        if (
                            terms["valid_rate"] < t["min_valid"]
                            or elapsed > t["max_seconds_per_trial"]
                        ):
                            raise ValueError(
                                f"Validation validity/cost failed: {terms['valid_rate']:.3f}, {elapsed:.3g}s"
                            )
                        w = t["weights"]
                        # An undefined term contributes a neutral score. Its raw value
                        # remains null in trial logs for interpretation.
                        d = terms["diversity"]
                        f = terms["fault_yield"]
                        s = terms["stability"]
                        j = (
                            w["fault_yield"] * (0.5 if f is None else f)
                            + w["diversity"] * (0.5 if d is None else (d + 1) / 2)
                            + w["stability"] * (0.5 if s is None else s)
                            + w["time"] * min(1, elapsed / t["max_seconds_per_trial"])
                        )
                        frozen = _frozen(np.asarray(indices)[chosen], q, knobs)
                        return {
                            "score": j,
                            "feasible": True,
                            "terms": terms,
                            "fit": frozen,
                            "seconds": elapsed,
                        }
                    except ValueError as exc:
                        return {
                            "score": -2.0,
                            "feasible": False,
                            "reason": str(exc),
                            "seconds": perf_counter() - started,
                        }

                outcomes = locked["seeds"].setdefault(str(rng_seed), {})
                if rep in {"sae", "circuit"}:
                    digest = key(
                        [
                            locked["build_hash"],
                            locked["validation_hash"],
                            locked["checkpoint_sha256"],
                            locked["catalogue_sha256"],
                            t,
                            rep,
                            rng_seed,
                        ]
                    )
                    outcome = resumable_search(
                        t["space"],
                        t["default"],
                        objective,
                        folder / f"trials-{rep}-{rng_seed}.json",
                        digest,
                        rng_seed,
                        t["n_init"],
                        t["n_iter"],
                    )
                    outcomes[rep] = {
                        k: outcome[k]
                        for k in ("bo", "default", "random_search", "finalists")
                    }
                else:
                    outcomes[rep] = {"default": objective(t["default"])}
                outcomes[rep]["random_units"] = objective(
                    {**t["default"], "ranking": "random"}
                )
    locked["sha256"] = key(locked)
    json_result(folder / "frozen.json", locked)
    return {
        "frozen_sha256": locked["sha256"],
        "catalogue_sha256": locked["catalogue_sha256"],
        "feasible_best": {
            s: {
                r: arms.get("bo", arms["default"]) is not None
                and arms.get("bo", arms["default"])["feasible"]
                for r, arms in reps.items()
            }
            for s, reps in locked["seeds"].items()
        },
    }


def _interval(values, rng, resamples):
    good = np.asarray(
        [x for x in values if x is not None and np.isfinite(x)], dtype=float
    )
    if not len(good):
        return {"mean": None, "sd": None, "ci95": None, "n": 0}
    boot = rng.choice(good, (resamples, len(good)), replace=True).mean(axis=1)
    return {
        "mean": float(good.mean()),
        "sd": float(good.std(ddof=1)) if len(good) > 1 else None,
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "n": len(good),
    }


def _rq2(ids, sizes, records, rng, resamples, *, independent_random=False):
    clean, guided, variants = _sets(records)
    parents = np.asarray([records[i]["parent_row"] for i in guided], dtype=int)
    now = np.asarray(
        [
            rng.choice(
                [j for j in variants[parent] if not independent_random or j != i]
            )
            for i, parent in zip(guided, parents)
        ],
        dtype=int,
    )
    orig = coverage(ids[clean], sizes)
    imp = coverage(ids[np.r_[clean, guided]], sizes)
    random = coverage(ids[np.r_[clean, now]], sizes)
    if len(parents):
        # Parent bootstrap, retaining both edits for each selected parent.
        rest = np.setdiff1d(clean, parents)
        sampled = []
        for _ in range(resamples):
            k = rng.integers(len(parents), size=len(parents))
            common = (
                np.r_[rng.choice(rest, len(rest), replace=True), parents[k]]
                if len(rest)
                else parents[k]
            )
            sampled.append(
                coverage(ids[np.r_[common, guided[k]]], sizes)["coverage"]
                - coverage(ids[np.r_[common, now[k]]], sizes)["coverage"]
            )
        ci = np.quantile(sampled, [0.025, 0.975]).tolist()
    else:
        ci = None
    return {
        "clean": orig,
        "guided_union": imp,
        "random_union": random,
        "delta": imp["coverage"] - random["coverage"] if len(parents) else None,
        "ci95": ci,
        "edited_parents": len(parents),
        "guided_rows": guided.tolist(),
        "random_rows": now.tolist(),
        "random_pool": "independent_edits" if independent_random else "all_valid_edits",
        "guided_faults": sum(records[i]["fault"] for i in guided),
        "random_faults": sum(records[i]["fault"] for i in now),
    }


def _rq3(ids, sizes, records, rng, protocol, suite_size):
    by_parent = defaultdict(list)
    for i, record in enumerate(records):
        by_parent[record["parent"]].append(i)
    # One verified fault or correct edit per parent. Include naturally
    # incorrect originals when no valid label-preserving edit flips that parent.
    negatives = {}
    positives = {}
    correct_edits = {}
    for parent, rows in by_parent.items():
        right = [i for i in rows if not records[i]["fault"]]
        wrong = [i for i in rows if records[i]["fault"]]
        if right:
            negatives[parent] = right[0]
            edits = [i for i in right if records[i]["edit"] is not None]
            if edits:
                correct_edits[parent] = edits[0]
        if wrong:
            positives[parent] = wrong[-1]
    suites = []
    means = []
    n = suite_size
    r = protocol["replicates_per_seed"]
    for rate in protocol["fault_percentages"]:
        m = round(n * rate / 100)
        group = []
        for _ in range(r):
            if len(positives) < m:
                break
            fault = rng.choice(list(positives), m, replace=False).tolist()
            remaining = [p for p in negatives if p not in fault]
            matched = [p for p in correct_edits if p not in fault]
            if len(remaining) < n - m:
                break
            clean = rng.choice(remaining, n - m, replace=False).tolist()
            bad = [positives[p] for p in fault]
            base = [negatives[p] for p in clean]
            suite = coverage(ids[base + bad], sizes)
            counter = [p for p in matched if p not in clean]
            control = (
                coverage(
                    ids[
                        base
                        + [
                            correct_edits[p]
                            for p in rng.choice(counter, m, replace=False)
                        ]
                    ],
                    sizes,
                )
                if len(counter) >= m
                else None
            )
            group.append(
                {
                    "fault_pct": 100 * m / n,
                    "coverage": suite["coverage"],
                    "covered": suite["covered"],
                    "total": suite["total"],
                    "correct_edit_control": control["coverage"] if control else None,
                }
            )
        values = [x["coverage"] for x in group]
        interval = _interval(values, rng, protocol["bootstrap_resamples"])
        means.append(
            {
                "fault_pct": rate,
                **interval,
                "control_mean": _interval(
                    [x["correct_edit_control"] for x in group], rng, 60
                )["mean"],
            }
        )
        suites.extend(group)
    valid = [m for m in means if m["mean"] is not None]
    slope = (
        float(
            np.polyfit([q["fault_pct"] for q in valid], [q["mean"] for q in valid], 1)[
                0
            ]
        )
        if len(valid) > 1
        else None
    )
    return {
        "levels": means,
        "suite_size": n,
        "fault_parents_available": len(positives),
        "correct_edit_parents_available": len(correct_edits),
        "coverage_slope": slope,
        "spearman": _correlation(
            [m["fault_pct"] for m in valid], [m["mean"] for m in valid]
        ),
        "suites": suites,
    }


def _rq4(ids, sizes, records, rng, protocol, suite_size):
    clean, _, _ = _sets(records)
    suites = _representativeness(
        records,
        clean,
        min(suite_size, len(clean)),
        protocol["replicates_per_seed"],
        rng,
    )
    y = [div for _, div in suites]
    x = [coverage(ids[s], sizes)["coverage"] for s, _ in suites]
    out = {}
    for m in ("pearson", "spearman"):
        value = _correlation(x, y, m)
        boot = []
        for _ in range(protocol["bootstrap_resamples"] if value is not None else 0):
            k = rng.integers(len(x), size=len(x))
            r = _correlation(np.asarray(x)[k], np.asarray(y)[k], m)
            if r is not None:
                boot.append(r)
        out[m] = value
        out[m + "_ci95"] = np.quantile(boot, [0.025, 0.975]).tolist() if boot else None
    return {
        **out,
        "suite_size": min(suite_size, len(clean)),
        "suites": [{"coverage": v, "evenness": d} for v, d in zip(x, y)],
    }


def _probe(folder, frozen, test, matrices):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    build, fit_values = _load(folder, "build")
    build_rows = [r for r in build["records"] if r["edit"] is None]
    clean, _, _ = _sets(test["records"])
    y = [r["label"] for r in build_rows]
    truth = [test["records"][i]["label"] for i in clean]
    first = frozen["seeds"][next(iter(frozen["seeds"]))]
    summary = {}
    for rep in ("native", "sae", "frozen_sae"):
        record = first[rep].get("bo", first[rep]["default"])
        if record is None or not record["feasible"] or len(set(y)) < 2:
            continue
        chosen = record["fit"]["columns"]
        a = fit_values[rep][:, chosen]
        b = matrices[rep][clean][:, chosen]
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        estimator.fit(a, y)
        acc = float(balanced_accuracy_score(truth, estimator.predict(b)))
        exemplars = []
        for j, identity in enumerate(record["fit"]["units"]):
            ranked = np.argsort(-b[:, j], kind="stable")
            high = ranked[:3]
            opposing = [i for i in ranked[::-1] if truth[i] == truth[ranked[0]]][:3]

            def describe(ids):
                return [
                    {
                        "parent": test["records"][clean[i]]["parent"],
                        "label": truth[i],
                        "score": float(b[i, j]),
                    }
                    for i in ids
                ]

            exemplars.append(
                {
                    "unit": identity,
                    "highest": describe(high),
                    "low_same_label": describe(opposing),
                }
            )
        summary[rep] = {
            "balanced_accuracy": acc,
            "units": len(chosen),
            "build_parents": len(y),
            "test_parents": len(truth),
            "top_and_counterexamples": exemplars,
        }
    return summary


def evaluate(folder, config, seed, device):
    """Score frozen defaults, BO and controls on the locked final split."""
    from .intervene import rq1

    final, fetched = _load(folder, "test")
    frozen = read(folder / "frozen.json")
    if (
        frozen["split_hash"] != final["split_hash"]
        or frozen["checkpoint_sha256"] != final["dictionary_sha256"]
    ):
        raise ValueError(
            "Locked test cache provenance differs from the frozen validation configuration"
        )
    if len(final["records"]) == 0:
        raise ValueError("No locked test examples")
    t = config["evaluation"]
    ref = None
    graphs = None
    if frozen["catalogue_sha256"]:
        ref = read(folder / "catalogue.json")
        if ref["sha256"] != frozen["catalogue_sha256"]:
            raise ValueError("Frozen catalogue differs")
        graphs = read_traces(folder, "test", final["records"])
        fetched["circuit"] = circuit_matrix(graphs, ref)
    rows = []
    method_assignments = {}
    p = folder / "heldout.json"
    if p.exists():
        previous = read(p)
        if (
            previous["frozen_sha256"] != frozen["sha256"]
            or previous["row_hash"] != final["content_hash"]
        ):
            raise ValueError("Existing final output has a different lock")
        return {
            "locked_sha256": frozen["sha256"],
            "existing_rows": len(previous["results"]),
        }
    requested = read(folder / "split.json")
    if final["parents"] != len(requested["splits"]["test"]):
        raise ValueError("Test subset incomplete. Finish collection before evaluating")
    with threadpool_limits(limits=1):
        for s, reps in frozen["seeds"].items():
            for rep, arms in reps.items():
                for arm, o in arms.items():
                    if arm == "finalists":
                        continue
                    base = {"seed": int(s), "representation": rep, "selection": arm}
                    if o is None or not o["feasible"]:
                        rows.append(
                            {
                                **base,
                                "missing": True,
                                "reason": o.get("reason") if o else "No feasible trial",
                            }
                        )
                        continue
                    fit = o["fit"]
                    q = _unpack(fit)
                    start = perf_counter()
                    actual = fetched[rep][:, fit["columns"]]
                    ids = q.assign(actual)
                    result = coverage(ids, q.sizes)
                    cost = perf_counter() - start
                    rng = np.random.default_rng(int(s))
                    records = final["records"]
                    r2 = _rq2(
                        ids,
                        q.sizes,
                        records,
                        rng,
                        t["bootstrap_resamples"],
                        independent_random=final["task"] == "imagenet",
                    )
                    r3 = _rq3(ids, q.sizes, records, rng, t, t["rq3_suite_size"])
                    r4 = _rq4(
                        ids, q.sizes, records, rng, t, config["search"]["suite_size"]
                    )
                    clean, guided, _ = _sets(records)
                    edits = {records[i]["parent_row"]: i for i in guided}
                    pool = np.asarray([edits.get(int(i), int(i)) for i in clean])
                    early = _novelty(
                        ids[pool],
                        np.asarray([records[i]["fault"] for i in pool]),
                        np.random.default_rng(int(s)),
                        config["search"]["selection_fraction"],
                    )
                    rows.append(
                        {
                            **base,
                            "fit": fit,
                            "total_pool": result,
                            "rq2": r2,
                            "rq3": r3,
                            "rq4": r4,
                            "valid_fraction": result["valid"] / len(ids),
                            "assignment_seconds": cost,
                            "heldout_early_yield": early,
                            "tested_unit_activation_coverage": float(
                                np.any(
                                    np.isfinite(actual) & (actual != 0), axis=0
                                ).mean()
                            ),
                            "tested_unit_state_coverage": sum(
                                np.unique(col[col >= 0]).size for col in ids.T
                            )
                            / sum(q.sizes.values()),
                        }
                    )
                    method_assignments[f"{s}_{rep}_{arm}"] = ids
    node_edge_path = {}
    graph_summary = None
    if ref is not None:
        for kind in ("node", "edge", "path"):
            columns = [j for j, u in enumerate(ref["items"]) if u["kind"] == kind]
            strengths = fetched["circuit"][:, columns]
            hits = np.where(np.isnan(strengths), np.nan, strengths > 0)
            weights = np.asarray([ref["items"][j]["weight"] for j in columns])
            node_edge_path[kind] = catalogue_coverage(hits, weights)
        graph_metadata = [g.meta for g in graphs if g is not None]
        graph_summary = {"succeeded": len(graph_metadata), "requested": len(graphs)}
        for metric in (
            "seconds",
            "error_mass_fraction",
            "replacement_score",
            "completeness",
            "retained_active_fraction",
        ):
            graph_summary[metric] = _interval(
                [g.get(metric) for g in graph_metadata],
                np.random.default_rng(seed),
                400,
            )
        warm = [g["seconds"] for g in graph_metadata[1:] if "seconds" in g]
        graph_summary["warm_trace_seconds_per_row"] = (
            float(np.mean(warm)) if warm else None
        )
        known = {
            kind: {u["label"] for u in ref["items"] if u["kind"] == kind}
            for kind in ("node", "edge", "path")
        }
        seen = {kind: set() for kind in known}
        role_collisions = []
        identity_collisions = []
        feature_labels = []
        for graph in graphs:
            if graph is None:
                feature_labels.append(None)
                continue
            features = [n for n in graph.nodes if n.kind == "feature"]
            if features:
                role_collisions.append(
                    1 - len({n.canonical for n in features}) / len(features)
                )
                identity_collisions.append(
                    1 - len({(n.layer, n.index) for n in features}) / len(features)
                )
            observed = observations(graph, ref["threshold"])
            for label in observed:
                seen[label.split("|", 1)[0]].add(label)
            feature_labels.append(
                {label for label in observed if label.startswith("node|feature:")}
            )
        graph_summary["observed_novelty"] = {
            kind: {"observed": len(ids), "outside_catalogue": len(ids - known[kind])}
            for kind, ids in seen.items()
        }
        graph_summary["feature_position_collision"] = {
            "role_aware": float(np.mean(role_collisions)) if role_collisions else None,
            "role_agnostic": float(np.mean(identity_collisions))
            if identity_collisions
            else None,
        }
        _, edits, _ = _sets(final["records"])
        position_overlaps = {"role_aware": [], "role_agnostic": []}
        for idx in edits:
            parent = final["records"][idx]["parent_row"]
            a, b = feature_labels[parent], feature_labels[idx]
            if a is None or b is None or not (a | b):
                continue
            position_overlaps["role_aware"].append(len(a & b) / len(a | b))
            a = {label.rsplit(":", 1)[0] for label in a}
            b = {label.rsplit(":", 1)[0] for label in b}
            position_overlaps["role_agnostic"].append(len(a & b) / len(a | b))
        graph_summary["guided_edit_feature_jaccard"] = {
            mode: _interval(values, np.random.default_rng(seed), 400)
            for mode, values in position_overlaps.items()
        }
        by_kind = {}
        for kind in ("edge", "path"):
            columns = [u["kind"] == kind for u in ref["items"]]
            matrix = fetched["circuit"][:, columns]
            similarities = []
            for idx in edits:
                parent = final["records"][idx]["parent_row"]
                a, b = matrix[parent], matrix[idx]
                valid = np.isfinite(a) & np.isfinite(b)
                union = int(((a[valid] > 0) | (b[valid] > 0)).sum())
                if union:
                    similarities.append(
                        int(((a[valid] > 0) & (b[valid] > 0)).sum()) / union
                    )
            by_kind[kind] = _interval(similarities, np.random.default_rng(seed), 400)
        graph_summary["guided_edit_jaccard"] = by_kind

    def save(path):
        with path.open("wb") as file:
            np.savez_compressed(file, **method_assignments)

    atomic(folder / "heldout-assignments.npz", save)
    side = {
        "frozen_sha256": frozen["sha256"],
        "split_sha256": final["split_hash"],
        "row_hash": final["content_hash"],
        "results": rows,
        "catalogue": node_edge_path,
        "probe": _probe(folder, frozen, final, fetched),
        "graph_summary": graph_summary,
    }
    json_result(folder / "heldout-coverage.json", side)
    side["rq1"] = rq1(folder, config, requested, frozen, final, graphs, ref, device)
    json_result(p, side)
    return {
        "locked_sha256": frozen["sha256"],
        "results": len(rows),
        "test_parents": final["parents"],
        "completed": sum(not r.get("missing") for r in rows),
        "rq1_pairs": len(side["rq1"]["rows"]),
    }


def _write_csv(path, rows):
    if not rows:
        return
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        export = csv.DictWriter(file, fieldnames=names)
        export.writeheader()
        export.writerows(rows)


def report(root: Path):
    """Build final CSV tables and plots from the saved experiment JSON."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    tables = {f"rq{i}": [] for i in range(6)}
    tables["bo"] = []
    tables["catalogue"] = []
    tables["early_yield"] = []
    rows3 = defaultdict(list)
    rng = np.random.default_rng(20261206)
    for task in ("sst2", "ioi", "imagenet"):
        folder = root / task
        file = folder / "heldout.json"
        coverage_file = folder / "heldout-coverage.json"
        if file.exists() or coverage_file.exists():
            data = read(file if file.exists() else coverage_file)
            by_method = defaultdict(list)
            for r in data["results"]:
                by_method[(r["representation"], r["selection"])].append(r)
            for (rep, arm), all_rows in by_method.items():
                valid = [r for r in all_rows if not r.get("missing")]
                keys = {
                    "task": task,
                    "representation": rep,
                    "selection": arm,
                    "n_seeds": len(valid),
                }
                if not valid:
                    for rq in ("rq2", "rq3", "rq4"):
                        tables[rq].append(
                            {
                                **keys,
                                "status": " | ".join(
                                    sorted(
                                        set(
                                            r.get("reason") or "unavailable"
                                            for r in all_rows
                                        )
                                    )
                                ),
                            }
                        )
                    continue
                r2s = [r["rq2"] for r in valid]

                def summary(values):
                    a = _interval(values, rng, 400)
                    return a["mean"], a["sd"]

                mean_delta, sd_delta = summary([r["delta"] for r in r2s])
                tables["rq2"].append(
                    {
                        **keys,
                        "status": "evaluated",
                        "covered_clean_mean": summary(
                            [r["clean"]["covered"] for r in r2s]
                        )[0],
                        "covered_random_union_mean": summary(
                            [r["random_union"]["covered"] for r in r2s]
                        )[0],
                        "covered_guided_union_mean": summary(
                            [r["guided_union"]["covered"] for r in r2s]
                        )[0],
                        "denominators": ",".join(
                            map(str, [r["clean"]["total"] for r in r2s])
                        ),
                        "clean_pct_mean": summary(
                            [100 * r["clean"]["coverage"] for r in r2s]
                        )[0],
                        "random_pct_mean": summary(
                            [100 * r["random_union"]["coverage"] for r in r2s]
                        )[0],
                        "guided_pct_mean": summary(
                            [100 * r["guided_union"]["coverage"] for r in r2s]
                        )[0],
                        "delta_pp_mean": 100 * mean_delta
                        if mean_delta is not None
                        else None,
                        "delta_pp_sd": 100 * sd_delta if sd_delta is not None else None,
                        "edited_parents": r2s[0]["edited_parents"],
                        "assignment_valid_fraction": summary(
                            [r["valid_fraction"] for r in valid]
                        )[0],
                        "ever_nonzero_unit_fraction": summary(
                            [r["tested_unit_activation_coverage"] for r in valid]
                        )[0],
                        "observed_state_fraction": summary(
                            [r["tested_unit_state_coverage"] for r in valid]
                        )[0],
                    }
                )
                for level in valid[0]["rq3"]["levels"]:
                    rate = level["fault_pct"]
                    levels = [
                        entry
                        for r in valid
                        for entry in r["rq3"]["levels"]
                        if entry["fault_pct"] == rate
                    ]
                    m, sd = summary([entry["mean"] for entry in levels])
                    control = summary([entry["control_mean"] for entry in levels])[0]
                    row = {
                        **keys,
                        "fault_pct": rate,
                        "suite_size": valid[0]["rq3"]["suite_size"],
                        "status": "evaluated"
                        if m is not None
                        else "insufficient labelled pool",
                        "coverage_mean": m,
                        "coverage_sd": sd,
                        "correct_edit_control_mean": control,
                        "slope_mean": summary(
                            [r["rq3"]["coverage_slope"] for r in valid]
                        )[0],
                        "fault_parents": valid[0]["rq3"]["fault_parents_available"],
                    }
                    tables["rq3"].append(row)
                    if (
                        arm == ("default" if rep == "native" else "bo")
                        and m is not None
                    ):
                        rows3[task, rep].append((rate, m, sd or 0))
                corr = {}
                for metric in ("pearson", "spearman"):
                    corr[metric + "_mean"], corr[metric + "_sd"] = summary(
                        [r["rq4"][metric] for r in valid]
                    )
                tables["rq4"].append(
                    {**keys, **corr, "suite_size": valid[0]["rq4"]["suite_size"]}
                )
                tables["rq5"].append(
                    {
                        **keys,
                        "phase": "assignment",
                        "seconds": summary([r["assignment_seconds"] for r in valid])[0],
                    }
                )
                if "heldout_early_yield" in valid[0]:
                    yield_rows = [r["heldout_early_yield"] for r in valid]
                    delta = [
                        r["faults_first"] - r["random_faults_first"] for r in yield_rows
                    ]
                    a = _interval(delta, rng, 400)
                    tables["early_yield"].append(
                        {
                            **keys,
                            "candidate_budget": yield_rows[0]["budget"],
                            "pool_faults": yield_rows[0]["total_faults"],
                            "prioritized_faults_mean": summary(
                                [r["faults_first"] for r in yield_rows]
                            )[0],
                            "random_faults_mean": summary(
                                [r["random_faults_first"] for r in yield_rows]
                            )[0],
                            "delta_mean": a["mean"],
                            "delta_sd": a["sd"],
                        }
                    )
            for kind, stats in data["catalogue"].items():
                tables["catalogue"].append({"task": task, "kind": kind, **stats})
            for rep, probe in data.get("probe", {}).items():
                tables["rq0"].append(
                    {
                        "task": task,
                        "method": rep + " sparse probe",
                        **{
                            k: v
                            for k, v in probe.items()
                            if k != "top_and_counterexamples"
                        },
                    }
                )
            for rep, metric in data.get("rq1", {}).get("online_profile", {}).items():
                tables["rq5"].append(
                    {
                        "task": task,
                        "representation": rep,
                        "phase": "warm online forward and pooling",
                        **metric,
                    }
                )
            if data.get("graph_summary"):
                graphs = data["graph_summary"]
                total = {
                    k: graphs[k]["mean"]
                    for k in (
                        "error_mass_fraction",
                        "replacement_score",
                        "completeness",
                        "retained_active_fraction",
                    )
                }
                tables["rq0"].append(
                    {"task": task, "method": "test trace fidelity", **total}
                )
                tables["rq5"].append(
                    {
                        "task": task,
                        "representation": "circuit",
                        "phase": "warm exact graph",
                        "succeeded": graphs["succeeded"],
                        "seconds_per_batch": graphs["warm_trace_seconds_per_row"],
                    }
                )
            interventions = data.get("rq1", {}).get("rows", [])
            groups = defaultdict(list)
            for row in interventions:
                groups[row["rep"], row["dose"]].append(row)
            for (rep, dose), group in sorted(groups.items()):
                effects = defaultdict(list)
                for row in group:
                    for mode in ("top", "random", "bottom"):
                        score = (
                            row[f"{mode}_drop"]
                            if rep == "circuit"
                            else row["scores"][mode]["margin_drop"]
                        )
                        effects[mode].append(score)
                    if rep != "circuit":
                        effects["accuracy_drop"].append(
                            float(row["original_correct"])
                            - float(row["scores"]["top"]["correct"])
                        )
                    else:
                        if row.get("correct"):
                            effects["accuracy_drop"].append(
                                float(row["correct"]["original"])
                                - float(row["correct"]["top"])
                            )
                        if row["relative_recovery"] is not None:
                            effects["scope_recovery"].append(row["relative_recovery"])
                effects["top_minus_random"] = [
                    a - b for a, b in zip(effects["top"], effects["random"])
                ]
                effects["absolute_top_minus_random"] = [
                    abs(a) - abs(b) for a, b in zip(effects["top"], effects["random"])
                ]
                stats = {}
                for mode, values in effects.items():
                    s = _interval(values, rng, 400)
                    stats.update({f"{mode}_{k}": v for k, v in s.items() if k != "n"})
                tables["rq1"].append(
                    {
                        "task": task,
                        "representation": rep,
                        "dose": dose,
                        "pairs": len(group),
                        **stats,
                    }
                )
        sanity = folder / "sae-sanity-detail.json"
        if sanity.exists():
            s = read(sanity)
            for variant, r in s["reconstruction"].items():
                tables["rq0"].append(
                    {"task": task, "method": variant, **r, **s["fidelity"][variant]}
                )
        c = folder / "circuit-sanity-detail.json"
        if c.exists():
            s = read(c)
            fields = {
                k: v
                for k, v in s["first_graph"].items()
                if k
                in {
                    "replacement_score",
                    "completeness",
                    "error_mass_fraction",
                    "backend",
                    "raw_nodes",
                    "raw_edges",
                }
            }
            fields["n_validation"] = s["n_validation"]
            fields["coverage_eligible_fraction"] = s["valid_fraction"]
            fields["scope_recovery"] = _interval(
                [v["relative_recovery"] for v in s["causal_checks"]], rng, 400
            )["mean"]
            if "plt_fidelity" in s:
                fields.update(s["plt_fidelity"])
            tables["rq0"].append({"task": task, "method": "circuit", **fields})
        for path in sorted(folder.glob("trials-*.json")):
            data = read(path)
            if "complete" not in data:
                continue
            _, rep, seed = path.stem.split("-")
            for arm in ("bo", "random_search", "default"):
                r = data["complete"][arm]
                if r:
                    tables["bo"].append(
                        {
                            "task": task,
                            "representation": rep,
                            "seed": seed,
                            "selection": arm,
                            "score": r["score"],
                            "feasible": r["feasible"],
                            "fit": str(r["config"]),
                            "seconds": r["seconds"],
                            "denominator": r.get("fit", {}).get("denominator"),
                            "attempts": data["complete"][
                                f"{'random' if arm == 'random_search' else arm}_attempts"
                            ]
                            if arm != "default"
                            else 1,
                        }
                    )
        for phase in ("train-sae", "collect", "trace"):
            for path in sorted(folder.glob(f"{phase}-*.json")):
                result = read(path)
                if "provenance" not in result:
                    continue
                metrics = result["metrics"]
                info = {
                    k: v
                    for k, v in metrics.items()
                    if k
                    in {
                        "peak_cuda_alloc_mib",
                        "peak_cuda_reserved_mib",
                        "peak_rss_mib",
                        "artifact_bytes",
                        "positions_per_second",
                        "rows_per_second",
                        "succeeded",
                    }
                }
                tables["rq5"].append(
                    {
                        "task": task,
                        "phase": path.stem,
                        "seconds": result["seconds"],
                        **info,
                    }
                )
    for name, rows in tables.items():
        _write_csv(root / f"{name}.csv", rows)
    if rows3:
        fig, axes = plt.subplots(
            1, 3, figsize=(11, 3.3), layout="constrained", sharey=False
        )
        for ax, task in zip(axes, ("sst2", "ioi", "imagenet")):
            for (chosen, rep), values in sorted(rows3.items()):
                if chosen == task:
                    x, y, z = np.asarray(values).T
                    ax.errorbar(
                        x, y * 100, yerr=z * 100, label=rep, marker="o", capsize=2
                    )
            ax.set(
                title=task,
                xlabel="Verified fault ratio (%)",
                ylabel="Combination coverage (%)",
            )
            if ax.has_data():
                ax.legend()
        fig.savefig(root / "fault-ratio.pdf", bbox_inches="tight")
        plt.close(fig)
    primary = {"native": "default", "sae": "bo", "circuit": "bo"}
    tasks = ("sst2", "ioi", "imagenet")
    if any(r.get("status") == "evaluated" for r in tables["rq2"]):
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), layout="constrained")
        specs = (
            (
                "rq1",
                "top_minus_random_mean",
                None,
                "RQ1  Signed margin effect vs random",
            ),
            ("rq2", "delta_pp_mean", "delta_pp_sd", "RQ2  Guided coverage gain (pp)"),
            ("rq4", "spearman_mean", "spearman_sd", "RQ4  Coverage–evenness Spearman"),
        )
        for ax, (table, value, deviation, title) in zip(axes, specs):
            for j, (rep, policy) in enumerate(primary.items()):
                selected = {
                    r["task"]: r
                    for r in tables[table]
                    if r["representation"] == rep
                    and r.get("selection", policy) == policy
                    and r.get(value) is not None
                    and (table != "rq1" or r["dose"] == 4)
                }
                order = [t for t in tasks if t in selected]
                if order:
                    ax.errorbar(
                        [tasks.index(t) + (j - 1) * 0.18 for t in order],
                        [selected[t][value] for t in order],
                        yerr=[selected[t].get(deviation) or 0 for t in order],
                        fmt="o",
                        capsize=2,
                        label=rep,
                    )
            ax.axhline(0, color="0.65", linewidth=0.8)
            ax.set_xticks(range(len(tasks)), ["SST-2", "IOI", "ImageNet"])
            ax.set_title(title, fontsize=9)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        fig.savefig(root / "importance-diversity-correlation.pdf", bbox_inches="tight")
        plt.close(fig)
    feasible = [row for row in tables["bo"] if row["feasible"]]
    if feasible:
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), layout="constrained")
        for ax, task in zip(axes, tasks):
            for kind in sorted(set(r["representation"] for r in feasible)):
                vals = sorted(
                    (
                        r
                        for r in feasible
                        if r["representation"] == kind and r["task"] == task
                    ),
                    key=lambda r: (r["seconds"], -r["score"]),
                )
                if not vals:
                    continue
                points = ax.scatter(
                    [r["seconds"] for r in vals],
                    [r["score"] for r in vals],
                    label=kind,
                    alpha=0.65,
                )
                frontier = []
                for row in vals:
                    if not frontier or row["score"] > frontier[-1]["score"]:
                        frontier.append(row)
                ax.step(
                    [r["seconds"] for r in frontier],
                    [r["score"] for r in frontier],
                    where="post",
                    color=points.get_facecolors()[0],
                )
            ax.set(
                xlabel="Fit and validation time (s)",
                ylabel="Validation objective",
                title=task,
            )
            if ax.has_data():
                ax.legend()
        fig.savefig(root / "validation-utility-cost.pdf", bbox_inches="tight")
        plt.close(fig)
    return {"rows": {k: len(v) for k, v in tables.items()}}

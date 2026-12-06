"""RQ1 on the original backbone and scoped circuit interventions."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .adapters import pool, position_indices, tap
from .artifacts import WEIGHTS, json_result, read, sha
from .circuits import load_tracer
from .data import examples
from .measure import circuit_interventions, collection_files, load_variant
from .sae import ablated, load_adapter, load_sae
from .validation import option_ids


@torch.no_grad()
def _paired_controls(draw, ranking, top, dose, ae, value, mask):
    active = (value.float() if ae is None else ae.encode(value))[mask]

    def delta_norms(groups):
        groups = torch.as_tensor(np.ascontiguousarray(groups), device=active.device)
        values = active[:, groups]
        if ae is None:
            return values.square().sum((0, 2)).sqrt().cpu().numpy()
        # Inner products of decoder directions capture cancellation within a dose.
        atoms = ae.decoder.weight.T[groups]
        coefficients = values.transpose(0, 1)
        energy = (coefficients.mT @ coefficients) * (atoms @ atoms.mT)
        return (energy.sum((1, 2)).clamp_min(0).sqrt() * ae.scale).cpu().numpy()

    cost = float(delta_norms([top])[0])
    live = active.ne(0).any(dim=0).cpu().numpy()
    eligible = ranking[live[ranking] & ~np.isin(ranking, top)]
    if cost <= 1e-8 or len(eligible) < dose:
        return None
    # Test groups in seeded random order and bottom-rank order within the
    # predeclared rescaling band. Continue past incompatible groups.
    orders = {
        "random": draw.permutation(eligible),
        "bottom": eligible[::-1],
    }
    selected = {}
    for name, order in orders.items():
        groups = order[: len(order) // dose * dose].reshape(-1, dose)
        norms = delta_norms(groups)
        matched = np.flatnonzero(
            (norms > 1e-8) & (norms >= cost / 5) & (norms <= cost / 0.2)
        )
        if not len(matched):
            return None
        first = matched[0]
        selected[name] = (groups[first].tolist(), cost / float(norms[first]))
    return {"top": (top, 1.0), **selected}, cost


def _correct(logits, options, gold):
    return (
        int(logits.argmax()) == gold
        if options is None
        else int(logits[0, options[0]].argmax()) == gold
    )


def _online(adapter, examples, dictionary):
    payload = [ex.payload if adapter.kind == "text" else ex.image() for ex in examples]
    x, mask = adapter.encode(payload, max_tokens=96)
    device = adapter.device
    result = {}
    with torch.no_grad():
        for name, sae in (("native", None), ("sae", dictionary)):
            for repeat in range(5):
                if repeat == 2:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    start = perf_counter()
                _, activation = adapter.collect(x, mask, tuple(e.id for e in examples))
                values = (
                    activation.values if sae is None else sae.encode(activation.values)
                )
                _ = pool(values, mask, adapter.pooling)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            result[name] = {
                "seconds_per_batch": elapsed / 3,
                "items_per_second": 3 * len(x) / elapsed,
                "valid_positions_per_second": 3 * int(mask.sum()) / elapsed,
                "peak_alloc_mib": torch.cuda.max_memory_allocated(device) / 2**20
                if device.type == "cuda"
                else None,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20
                if device.type == "cuda"
                else None,
            }
    return result


def rq1(
    folder,
    config,
    manifest,
    locked,
    test,
    graphs,
    reference,
    device,
    *,
    pooled_position_only=False,
):
    """Measure signed dose response on fixed test parents with matched controls."""
    path = folder / "heldout-rq1.json"
    scope = "pooled_position" if pooled_position_only else "all_valid_positions"
    if path.exists():
        saved = read(path)
        if (
            saved["locked_sha256"] == locked["sha256"]
            and saved["row_hash"] == test["content_hash"]
            and saved.get("intervention_scope", "all_valid_positions") == scope
        ):
            return saved
        raise ValueError("Existing RQ1 results have different provenance")
    kind = "vision" if test["task"] == "imagenet" else "text"
    adapter = load_adapter(kind, config, device)
    checkpoint = (
        WEIGHTS
        / "dictionaries"
        / folder.parent.name
        / f"{kind}-{config['seeds'][0]}.pt"
    )
    if sha(checkpoint) != test["dictionary_sha256"]:
        raise ValueError("RQ1 dictionary differs from the evaluated activations")
    dictionaries = {"sae": load_sae(checkpoint, device), "native": None}
    rows = examples(manifest, "test", config)
    online = _online(adapter, rows[:4], dictionaries["sae"])
    corpus = {e.id: e for e in rows}
    bfolder = collection_files(folder, "build")[1]
    with np.load(bfolder) as file:
        rankings = {}
        for rep in dictionaries:
            scores = file[f"importance_{rep}"].mean(0)
            values = file[rep]
            valid = np.array(
                [np.unique(col[np.isfinite(col)]).size >= 2 for col in values.T]
            )
            rankings[rep] = np.argsort(-scores, kind="stable")
            rankings[rep] = rankings[rep][valid[rankings[rep]]]
    protocol = config["evaluation"]
    cases = [i for i, r in enumerate(test["records"]) if r["edit"] is None]
    n = min(len(cases), protocol["rq1_examples"])
    parent_rng = np.random.default_rng(config["split_seed"])
    cohorts = np.array_split(
        parent_rng.choice(cases, n, replace=False), len(config["seeds"])
    )
    result = []
    unavailable = []
    tasks = []
    for seed, indices in zip(config["seeds"], cohorts):
        rng = np.random.default_rng(seed)
        for i in indices:
            record = test["records"][int(i)]
            sample = corpus[record["parent"]]
            x, mask = load_variant(adapter, sample, None)
            positions = mask
            if pooled_position_only:
                index = (
                    position_indices(mask)
                    if kind == "text"
                    else torch.zeros(len(mask), dtype=torch.long, device=mask.device)
                )
                positions = torch.zeros_like(mask).scatter_(1, index[:, None], True)
            opts = option_ids(adapter, [sample])
            with torch.no_grad(), tap(adapter.hook) as hidden:
                logits = adapter.forward(x, mask)
            c, f = record["chosen"], record["foil"]
            orig = float(logits[0, c] - logits[0, f])
            target_correct = _correct(logits, opts, sample.label)
            for rep, ae in dictionaries.items():
                winner = locked["seeds"][str(seed)][rep][
                    "bo" if rep == "sae" else "default"
                ]
                if not winner or not winner["feasible"]:
                    continue
                for dose in protocol["rq1_doses"]:
                    ids = winner["fit"]["columns"]
                    top = ids[:dose]
                    pair = (
                        _paired_controls(
                            rng, rankings[rep], top, dose, ae, hidden[0], positions
                        )
                        if len(top) == dose
                        else None
                    )
                    if not pair:
                        unavailable.append(
                            {
                                "seed": seed,
                                "parent": sample.id,
                                "rep": rep,
                                "dose": dose,
                                "reason": "No equal-norm nonzero controls within scale range",
                            }
                        )
                        continue
                    controls, norm = pair
                    scored = {}
                    for name, (subset, scale) in controls.items():
                        changed = ablated(
                            adapter,
                            x,
                            mask,
                            subset,
                            ae,
                            scale=scale,
                            intervention_mask=positions,
                        )
                        scored[name] = {
                            "margin_drop": orig - float(changed[0, c] - changed[0, f]),
                            "correct": _correct(changed, opts, sample.label),
                            "scale": scale,
                            "features": subset,
                        }
                    result.append(
                        {
                            "seed": seed,
                            "parent": sample.id,
                            "rep": rep,
                            "dose": dose,
                            "original_correct": target_correct,
                            "original_margin": orig,
                            "intervention_norm": norm,
                            "scores": scored,
                        }
                    )
            if graphs is not None and graphs[i] is not None:
                tasks.append((seed, i, sample))
    del dictionaries
    tracer = load_tracer(device) if kind == "text" and tasks else None
    for seed, i, sample in tasks:
        record = test["records"][int(i)]
        x, mask = load_variant(adapter, sample, None)
        for dose in protocol["rq1_doses"]:
            checked = circuit_interventions(
                adapter,
                tracer,
                x,
                mask,
                graphs[i],
                reference,
                record["chosen"],
                record["foil"],
                dose,
                int(seed),
                option_ids(adapter, [sample]),
                sample.label,
            )
            if checked:
                result.append(
                    {
                        "seed": seed,
                        "parent": sample.id,
                        "rep": "circuit",
                        "dose": dose,
                        **checked,
                    }
                )
            else:
                unavailable.append(
                    {
                        "seed": seed,
                        "parent": sample.id,
                        "rep": "circuit",
                        "dose": dose,
                        "reason": "Insufficient live catalogue features or matched controls",
                    }
                )
    result = {
        "rows": result,
        "unavailable": unavailable,
        "parents": n,
        "intervention_scope": scope,
        "online_profile": online,
        "locked_sha256": locked["sha256"],
        "row_hash": test["content_hash"],
    }
    json_result(path, result)
    return result

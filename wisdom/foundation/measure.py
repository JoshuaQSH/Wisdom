"""Shared scored test inputs, activation caches and exact traced graphs."""

from __future__ import annotations

from contextlib import nullcontext
import gzip
import json
import resource
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import choose, contrast, pool, tap
from .artifacts import atomic, json_result, key, read, sha
from .circuits import Trace, choose_nodes, load_tracer, trace_text, trace_vision
from .data import examples
from .sae import feature_rows, load_adapter, load_sae
from .validation import option_ids


def _target_accuracy(logits, label, options):
    return (
        bool(int(logits.argmax()) == label)
        if options is None
        else bool(int(logits[options[0]].argmax()) == label)
    )


def _metrics(device, start, count):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    return {
        "seconds": seconds,
        "example_rows": count,
        "rows_per_second": count / max(seconds, 1e-12),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_cuda_alloc_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.startswith("cuda")
        else None,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20
        if device.startswith("cuda")
        else None,
    }


def _observe(adapter, x, mask, options):
    """Evaluate once with gradients both at the representation and at the input."""
    embedding = adapter.model.get_input_embeddings() if adapter.kind == "text" else None
    embedding_tap = (
        tap(embedding, lambda e: e.requires_grad_(True)) if embedding else nullcontext()
    )
    if embedding is None:
        x = x.requires_grad_(True)
    with torch.enable_grad(), embedding_tap as emb, tap(adapter.hook) as hidden:
        out = adapter.forward(x, mask)
        chosen, foil = choose(out.detach(), options)
        margin = contrast(out, chosen, foil)
        g_hidden, g_input = torch.autograd.grad(
            margin.sum(), (hidden[0], emb[0] if embedding else x)
        )
    return (
        out[0].detach(),
        int(chosen[0]),
        int(foil[0]),
        hidden[0].detach(),
        g_hidden.detach(),
        g_input.detach(),
    )


def _image_edit(x, edits):
    mask = torch.zeros(14 * 14, device=x.device, dtype=torch.bool)
    mask[edits["patches"]] = True
    mask = mask.reshape(14, 14).repeat_interleave(16, 0).repeat_interleave(16, 1)
    noise = (
        torch.randn(
            x.shape,
            generator=torch.Generator().manual_seed(edits["seed"]),
            dtype=torch.float32,
        ).to(x.device)
        * 0.5
    )
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    changed = (x + noise).clamp(-mean / std, (1 - mean) / std)
    return torch.where(mask, changed, x)


def load_variant(adapter, ex, edit):
    """Reconstruct exactly the input described by a cached row."""
    if adapter.kind == "text":
        prompt = ex.payload if edit is None else ex.edits[edit["variant"]]
        return adapter.encode([prompt], max_tokens=96)
    x, mask = adapter.encode([ex.image()])
    return (x if edit is None else _image_edit(x, edit)), mask


def _edits(adapter, ex, x, g):
    if adapter.kind == "vision":
        saliency = F.avg_pool2d(g.abs().sum(1, keepdim=True), 16, 16).reshape(-1)
        patches = saliency.argsort(descending=True, stable=True)[:4].tolist()
        seed = int(key(ex.id)[:12], 16)
        rand = np.random.default_rng(seed)
        arms = [
            patches,
            *[rand.choice(196, 4, replace=False).tolist() for _ in range(2)],
        ]
        edits = [{"patches": sorted(items), "seed": seed} for items in arms]
        return edits, 0
    base = x[0].tolist()
    embed = adapter.model.get_input_embeddings().weight.detach()
    valid = []
    for j, edit in enumerate(ex.edits):
        alt = adapter.tokens(edit, 96)
        pos = [i for i, (a, b) in enumerate(zip(base, alt)) if a != b]
        if len(base) == len(alt) and len(pos) == 1:
            i = pos[0]
            score = (
                (g[0, i].float() * (embed[alt[i]] - embed[base[i]]).float())
                .sum()
                .abs()
                .item()
            )
            valid.append(({"variant": j}, score))
    best = max(range(len(valid)), key=lambda i: valid[i][1]) if valid else None
    return [edit for edit, _ in valid], best


def collection_files(folder, split):
    return folder / f"rows-{split}.json", folder / f"activations-{split}.npz"


def collect(kind, config, manifest, split, device, checkpoint, folder, cap=None):
    """Score the shared clean and matched edit pool and cache representation scalars."""
    if split == "test" and not (folder / "frozen.json").exists():
        raise ValueError(
            "Freeze validation configuration before collecting the locked test split"
        )
    gate_file = folder / "sae-sanity-detail.json"
    if not gate_file.exists():
        raise ValueError("Run the real SAE sanity gate first")
    gate = read(gate_file)
    checksum = sha(checkpoint)
    if (
        not gate["noop_exact"]
        or gate["reconstruction"]["trained"]["mse"]
        >= gate["reconstruction"]["frozen"]["mse"]
        or gate["test_intervention_max_logit_change"] <= 0
        or gate["checkpoint_sha256"] != checksum
    ):
        raise ValueError("The SAE sanity gate does not validate this checkpoint")
    adapter = load_adapter(kind, config, device)
    learned = load_sae(checkpoint, device)
    frozen = load_sae(checkpoint, device, frozen=True)
    reps = {"native": None, "sae": learned, "frozen_sae": frozen}
    mats = {k: [] for k in reps}
    importances = {k: [] for k in reps}
    records = []
    data = examples(manifest, split, config)[:cap]
    start = perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    for ex in data:
        x, mask = load_variant(adapter, ex, None)
        opts = option_ids(adapter, [ex])
        logits, c, f, a, g, inp_grad = _observe(adapter, x, mask, opts)
        edits, guided = _edits(adapter, ex, x.detach(), inp_grad)
        variants = [None, *edits] if split != "build" else [None]
        first_record = len(records)
        for j, edit in enumerate(variants):
            if j == 0:
                a_j, out = a, logits
                for name, sae in reps.items():
                    pooled, importance = feature_rows(a, g, mask, adapter.pooling, sae)
                    mats[name].append(pooled[0])
                    importances[name].append(importance[0])
            else:
                x_j, mask_j = load_variant(adapter, ex, edit)
                pred, acts = adapter.collect(x_j, mask_j, (ex.id,))
                a_j, out = acts.values, pred[0]
                with torch.no_grad():
                    for name, sae in reps.items():
                        encoded = a_j.float() if sae is None else sae.encode(a_j)
                        mats[name].append(
                            pool(encoded, mask_j, adapter.pooling)[0].cpu().numpy()
                        )
            records.append(
                {
                    "id": f"{ex.id}::{j}",
                    "parent": ex.id,
                    "category": ex.category,
                    "label": ex.label,
                    "edit": edit,
                    "chosen": c,
                    "foil": f,
                    "fault": not _target_accuracy(out, ex.label, opts),
                    "margin": float(out[c] - out[f]),
                    "token_or_patch_count": int(mask.sum()),
                    "guided": guided is not None and j == guided + 1,
                    "parent_row": first_record,
                }
            )
        if len(records) % 75 < len(variants):
            print(f"{split} collected {len(records)} rows", flush=True)
    meta = {
        "split": split,
        "split_hash": manifest["sha256"],
        "task": manifest["task"],
        "dictionary_sha256": checksum,
        "model": adapter.revision,
        "hook": adapter.hook_id,
        "parents": len(data),
        "records": records,
        "metrics": _metrics(device, start, len(records)),
    }
    meta["content_hash"] = key(meta["records"])
    meta["metrics"].update(
        {
            "faults": sum(r["fault"] for r in records),
            "parents_with_edits": sum(r["guided"] for r in records),
            "token_or_patch_positions": sum(r["token_or_patch_count"] for r in records),
        }
    )
    meta["metrics"]["positions_per_second"] = (
        meta["metrics"]["token_or_patch_positions"] / meta["metrics"]["seconds"]
    )
    jpath, apath = collection_files(folder, split)

    def write(path):
        with path.open("wb") as file:
            np.savez_compressed(
                file,
                **{k: np.asarray(v) for k, v in mats.items()},
                **{f"importance_{k}": np.asarray(v) for k, v in importances.items()},
            )

    atomic(apath, write)
    json_result(jpath, meta)
    return {
        **meta["metrics"],
        "rows_sha256": meta["content_hash"],
        "checkpoint_sha256": meta["dictionary_sha256"],
        "artifact_bytes": apath.stat().st_size + jpath.stat().st_size,
    }


def trace_files(folder, split):
    return folder / f"graphs-{split}"


def trace(kind, config, manifest, split, device, folder, cap=None):
    """Cache per-item graph tensors in numbered, atomic chunks that can resume."""
    sanity = folder / "circuit-sanity-detail.json"
    if not sanity.exists() or not any(
        abs(r["top_drop"]) > 1e-6 for r in read(sanity)["causal_checks"]
    ):
        raise ValueError("Run the real circuit sanity gate first")
    row_meta = read(collection_files(folder, split)[0])
    data = {e.id: e for e in examples(manifest, split, config)}
    records = row_meta["records"][:cap]
    root = trace_files(folder, split)
    root.mkdir(exist_ok=True)
    full_graph_id = key(
        [
            row_meta["content_hash"],
            config["graphs"],
            config["models"]["plt"],
            row_meta["model"],
        ]
    )
    header = root / "header.json"
    existing_id = read(header)["graph_id"] if header.exists() else None
    reference = None
    graph_id = full_graph_id
    if kind == "text" and split == "test" and existing_id != full_graph_id:
        frozen = read(folder / "frozen.json")
        if frozen["catalogue_sha256"]:
            reference = read(folder / "catalogue.json")
            if reference["sha256"] != frozen["catalogue_sha256"]:
                raise ValueError("Frozen catalogue differs")
            graph_id = key([full_graph_id, reference["sha256"]])
    if existing_id is not None and existing_id != graph_id:
        raise ValueError(f"Existing graph cache differs at {root}")
    json_result(
        header,
        {
            "graph_id": graph_id,
            "split_hash": manifest["sha256"],
            "row_hash": row_meta["content_hash"],
            "omission_catalogue": reference["sha256"] if reference is not None else None,
        },
    )
    step = 12
    pending = any(
        not (root / f"{start:05}.json.gz").exists()
        for start in range(0, len(records), step)
    )
    adapter = load_adapter(kind, config, device) if pending else None
    tracer = load_tracer(device) if pending and kind == "text" else None
    start = perf_counter()
    succeeded = 0
    failures = []
    for offset in range(0, len(records), step):
        path = root / f"{offset:05}.json.gz"
        group = row_meta["records"][offset : offset + step]
        if path.exists():
            with gzip.open(path, "rt") as file:
                traces = json.load(file)
        else:
            traces = []
            for record in group:
                try:
                    x, mask = load_variant(
                        adapter, data[record["parent"]], record["edit"]
                    )
                    c, f = record["chosen"], record["foil"]
                    if kind == "text":
                        graph = trace_text(
                            tracer, x[0, mask[0]], c, f, config["graphs"],
                            reference=reference,
                        )
                    else:
                        graph = trace_vision(
                            adapter,
                            x,
                            mask,
                            c,
                            f,
                            cap=config["graphs"]["max_feature_nodes"],
                        )
                    traces.append({"id": record["id"], "trace": graph.serialize()})
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    traces.append(
                        {"id": record["id"], "error": str(exc), "trace": None}
                    )
                    if isinstance(exc, torch.OutOfMemoryError):
                        torch.cuda.empty_cache()

            def write(path):
                with gzip.open(path, "wt", compresslevel=2) as file:
                    json.dump(traces, file, allow_nan=False, separators=(",", ":"))

            atomic(path, write)
            print(f"{split} traced {offset + len(group)}/{len(records)}", flush=True)
        counted = traces[: max(0, min(len(records) - offset, step))]
        succeeded += sum(row["trace"] is not None for row in counted)
        failures.extend(
            {"id": row["id"], "reason": row.get("error")}
            for row in counted
            if row["trace"] is None
        )
        if offset == 0 and not succeeded:
            raise RuntimeError(f"Every trace in the first chunk failed: {failures[0]}")
    metrics = {
        **_metrics(device, start, len(records)),
        "succeeded": succeeded,
        "failed": failures,
        "graph_id": graph_id,
        "artifact_bytes": sum(p.stat().st_size for p in root.glob("*.json.gz")),
    }
    return metrics


def read_traces(folder, split, records):
    """Load trace records in exact measurement order and keep failures as missing."""
    root = trace_files(folder, split)
    all_rows = {}
    for path in sorted(root.glob("*.json.gz")):
        with gzip.open(path, "rt") as file:
            for row in json.load(file):
                all_rows[row["id"]] = (
                    Trace.deserialize(row["trace"])
                    if row["trace"] is not None
                    else None
                )
    if not all_rows:
        return [None] * len(records)
    if len(set(r["id"] for r in records).difference(all_rows)):
        raise ValueError(f"Trace cache incomplete for {split}")
    return [all_rows[r["id"]] for r in records]


def circuit_interventions(
    adapter,
    tracer,
    x,
    mask,
    graph,
    reference,
    c,
    f,
    dose,
    seed,
    options=None,
    label=None,
):
    """Paired ablations on real activation coordinates and a scoped keep-only run."""
    top, random, bottom = choose_nodes(graph, reference, dose, seed)
    if len(top) != dose or len(random) != dose or len(bottom) != dose:
        return None
    scope = [n for n in graph.nodes if n.kind == "feature"]
    if tracer is None:
        # The graph provides the observable CLS activation at the actual MLP.
        # Keep the intervention scope small and shared across comparisons.
        ranked = sorted(
            scope, key=lambda n: abs(graph.meta["features"][n.index]), reverse=True
        )
        scope = list(dict.fromkeys([*ranked[:64], *top]))
    retain = [n for n in scope if n not in top]
    if tracer is not None:
        ids = x[0, mask[0]]

        def run(nodes, freeze):
            pairs = [(n.layer, n.position, n.index, 0.0) for n in nodes]
            logits, _ = tracer.feature_intervention(
                ids, pairs, freeze_attention=freeze, return_activations=False
            )
            return logits[0, -1]

        baseline, changed = run([], True), run(top, True)
        frozen_drop = float((baseline[c] - baseline[f]) - (changed[c] - changed[f]))
    else:
        block = adapter.model.encoder.layers[-1]

        def run(nodes, _):
            indices = [n.index for n in nodes]

            def remove(y):
                edited = y.clone()
                edited[:, 0, indices] = 0
                return edited

            with torch.no_grad(), tap(block.mlp[1], remove):
                out = adapter.forward(x, mask)
            return out[0]

        frozen_drop = None
    outs = {
        name: run(nodes, False)
        for name, nodes in (
            ("original", []),
            ("top", top),
            ("random", random),
            ("bottom", bottom),
            ("corrupt", scope),
            ("keep", retain),
        )
    }
    margins = {name: float(logits[c] - logits[f]) for name, logits in outs.items()}
    original, corrupt, keep = margins["original"], margins["corrupt"], margins["keep"]
    with torch.no_grad():
        prediction = adapter.forward(x, mask)
    reference_margin = float(prediction[0, c] - prediction[0, f])
    denom = original - corrupt
    return {
        "reference_margin": reference_margin,
        "original_margin": original,
        "top_drop": original - margins["top"],
        "random_drop": original - margins["random"],
        "bottom_drop": original - margins["bottom"],
        "frozen_attention_top_drop": frozen_drop,
        "scope_removed_margin": corrupt,
        "scope_keep_only_margin": keep,
        "scope_size": len(scope),
        "relative_recovery": (keep - corrupt) / denom if abs(denom) > 0.05 else None,
        "correct": {
            name: _target_accuracy(logits, label, options)
            for name, logits in outs.items()
        }
        if label is not None
        else None,
        "top_nodes": [n.canonical for n in top],
        "random_nodes": [n.canonical for n in random],
    }

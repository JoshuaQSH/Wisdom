"""Signed sample-local attribution graphs and frozen circuit catalogues."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .adapters import tap
from .artifacts import WEIGHTS, key


@dataclass(frozen=True)
class Node:
    kind: str
    layer: int
    position: int
    index: int
    role: str

    @property
    def canonical(self) -> str:
        return f"{self.kind}:{self.layer}:{self.index}:{self.role}"


@dataclass
class Trace:
    nodes: list[Node]
    edges: list[tuple[int, int, float]]
    omitted: set[str]
    meta: dict

    def __post_init__(self):
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("A sample trace requires distinct node instances")
        n = len(self.nodes)
        for src, dst, strength in self.edges:
            if not (
                0 <= src < n and 0 <= dst < n and src != dst and np.isfinite(strength)
            ):
                raise ValueError("Trace has an invalid signed edge")

    def serialize(self) -> dict:
        return {
            "nodes": [
                [n.kind, n.layer, n.position, n.index, n.role] for n in self.nodes
            ],
            "edges": self.edges,
            "omitted": sorted(self.omitted),
            "meta": self.meta,
        }

    @classmethod
    def deserialize(cls, item: dict):
        return cls(
            [Node(*n) for n in item["nodes"]],
            [tuple(e) for e in item["edges"]],
            set(item["omitted"]),
            item["meta"],
        )


def _position(pos, length):
    return "last" if pos == length - 1 else ("initial" if pos == 0 else "context")


def from_tracer(graph, reference: dict | None = None) -> Trace:
    """Convert signed edges, optionally retaining omissions for a frozen catalogue."""
    from circuit_tracer.graph import compute_graph_scores

    matrix = graph.adjacency_matrix.detach().float().cpu()
    inds = graph.active_features.detach().cpu().numpy()
    selected = graph.selected_features.cpu().numpy()
    length, layers = len(graph.input_tokens), graph.cfg.n_layers

    def feature(row):
        layer, pos, i = row
        return Node("feature", layer, pos, i, _position(pos, length))

    nodes = [feature(row) for row in inds[selected].tolist()]
    nodes += [
        Node("error", j, p, 0, _position(p, length))
        for j in range(layers)
        for p in range(length)
    ]
    nodes += [Node("embedding", -1, p, 0, _position(p, length)) for p in range(length)]
    targets = len(graph.logit_targets)
    if targets != 1 or matrix.shape != (len(nodes) + 1, len(nodes) + 1):
        raise ValueError("Expected a graph for one explicit output contrast")
    nodes.append(Node("target", layers, length - 1, 0, "response"))
    total = matrix.abs().sum(1).clamp_min(1e-12)
    n = len(selected)
    # Keep all raw feature-to-feature and feature-to-target weights. Log masses
    # of error and embedding inputs regardless of coverage eligibility.
    restricted = matrix[:, :n]
    keep = torch.arange(len(nodes))
    restricted = restricted[(keep < n) | (keep == len(nodes) - 1)]
    dst, src = restricted.nonzero(as_tuple=True)
    actual_dst = torch.where(dst == n, len(nodes) - 1, dst)
    edges = [
        (int(s), int(d), float(w))
        for s, d, w in zip(src, actual_dst, restricted[dst, src])
    ]
    omitted_mask = np.ones(len(inds), dtype=bool)
    if reference is not None:
        names = {
            name
            for item in reference["items"]
            for name in item["nodes"]
            if name.startswith("feature:")
        }
        indices = np.asarray(
            [int(name.split(":")[2]) for name in names], dtype=inds.dtype
        )
        omitted_mask = np.isin(inds[:, 2], indices)
    omitted_mask[selected] = False
    omitted = {feature(raw).canonical for raw in inds[omitted_mask].tolist()}
    if reference is not None:
        omitted.intersection_update(names)
    replacement, completeness = compute_graph_scores(graph)
    error = float(matrix[-1, n : n + layers * length].abs().sum() / total[-1])
    masses = {
        "feature": float(matrix[-1, :n].abs().sum()),
        "error": float(matrix[-1, n : n + layers * length].abs().sum()),
        "embedding": float(matrix[-1, n + layers * length : -1].abs().sum()),
    }
    return Trace(
        nodes,
        edges,
        omitted,
        {
            "backend": "circuit-tracer-0.5.5-transformerlens",
            "raw_nodes": len(nodes),
            "raw_edges": int(matrix.count_nonzero()),
            "active_features": len(inds),
            "selected_features": n,
            "incoming_mass": total.tolist(),
            "features": graph.activation_values.detach()
            .float()
            .cpu()[selected]
            .tolist(),
            "error_mass_fraction": error,
            "target_masses": masses,
            "replacement_score": replacement if np.isfinite(replacement) else None,
            "completeness": completeness if np.isfinite(completeness) else None,
            "omission_catalogue": reference["sha256"] if reference is not None else None,
        },
    )


def load_tracer(device: str):
    """Use the public Circuit-Tracer API with a compatible frozen local PLT."""
    from circuit_tracer import ReplacementModel

    tracer = ReplacementModel.from_pretrained(
        "Qwen/Qwen3-0.6B",
        str(WEIGHTS / "qwen3-plt"),
        device=torch.device(device),
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        backend="transformerlens",
        lazy_decoder=False,
        local_files_only=True,
        revision="c1899de289a04d12100db370d81485cdf75e47ca",
    )
    return tracer.eval()


def trace_text(
    model,
    ids: torch.Tensor,
    chosen: int,
    foil: int,
    config: dict,
    raw_path=None,
    *,
    reference: dict | None = None,
) -> Trace:
    """Trace one explicit prediction margin in an unpadded prompt."""
    from circuit_tracer import attribute
    from circuit_tracer.attribution.targets import CustomTarget

    if ids.ndim != 1 or len(ids) < 2 or chosen == foil:
        raise ValueError("Need one unpadded sequence and distinct target tokens")
    direction = model.W_U[:, chosen] - model.W_U[:, foil]
    start = perf_counter()
    graph = attribute(
        ids,
        model,
        attribution_targets=[CustomTarget("chosen minus alternative", 1.0, direction)],
        max_feature_nodes=config["max_feature_nodes"],
        batch_size=config["backward_batch"],
    )
    if raw_path:
        graph.to_pt(str(raw_path))
    trace = from_tracer(graph, reference)
    trace.meta.update(
        {
            "target": [chosen, foil],
            "seconds": perf_counter() - start,
            "cap": config["max_feature_nodes"],
            "retained_active_fraction": len(graph.selected_features)
            / max(1, len(graph.active_features)),
        }
    )
    return trace


def trace_vision(
    adapter, inputs, mask, chosen: int, foil: int, *, cap: int = 32
) -> Trace:
    """Native ViT circuit at CLS in the final MLP.

    LN2 coordinate to MLP preactivation edges use exact linear contributions.
    MLP output to target edges use the local Jacobian through final LN and
    the classifier. Interventions use the actual backbone.
    """
    start = perf_counter()
    layer = len(adapter.model.encoder.layers) - 1
    block = adapter.model.encoder.layers[layer]
    leaves = []

    def leaf(x):
        leaves.append(x.detach().requires_grad_(True))
        return leaves[-1]

    with torch.enable_grad(), tap(block.ln_2) as values, tap(block.mlp[1], leaf):
        logits = adapter.forward(inputs, mask)
        margin = logits[0, chosen] - logits[0, foil]
        (gradient,) = torch.autograd.grad(margin, leaves[0])
    with torch.no_grad():
        x = values[0][0, 0].float()
        hidden = leaves[0][0, 0].detach().float()
        direct = (hidden * gradient[0, 0].float()).cpu().numpy()
        inputs_to_hidden = block.mlp[0].weight.detach().float() * x
        norm_in = inputs_to_hidden.abs().sum(1).cpu().tolist()
        unit_count, channel_count = len(hidden), len(x)
        nodes = [Node("coordinate", layer, 0, j, "cls") for j in range(channel_count)]
        nodes += [Node("feature", layer, 0, j, "cls") for j in range(unit_count)]
        nodes.append(Node("target", layer + 1, 0, 0, "cls"))
        total = float(np.abs(direct).sum())
        edges = [
            (channel_count + j, len(nodes) - 1, float(strength))
            for j, strength in enumerate(direct)
            if strength
        ]
        # Materialize input edges for the strongest target-connected channels.
        # Every MLP-to-target edge is available. Input edges of omitted paths
        # remain unknown in catalogue lookup.
        keep = np.argsort(-np.abs(direct), kind="stable")[:cap]
        for j in keep:
            contributions = inputs_to_hidden[j]
            at = contributions.abs().topk(6).indices.tolist()
            edges.extend(
                (i, channel_count + int(j), float(contributions[i])) for i in at
            )
        return Trace(
            nodes,
            edges,
            set(),
            {
                "backend": "torchvision-vit-final-cls-mlp",
                "target": [chosen, foil],
                "seconds": perf_counter() - start,
                "raw_nodes": len(nodes),
                "raw_edges": len(edges),
                "selected_features": unit_count,
                "active_features": int(np.count_nonzero(direct)),
                "incoming_mass": [1.0] * channel_count + norm_in + [max(total, 1e-12)],
                "path_sources": [int(j) for j in keep],
                "input_edge_cap": 6,
                "cap": cap,
                "features": hidden.tolist(),
                "margin": float(margin.detach()),
            },
        )


def observations(
    trace: Trace, threshold: float
) -> dict[str, tuple[tuple[str, ...], float]]:
    """Find canonical nodes, signed edges and coherent two-edge paths."""
    target = len(trace.nodes) - 1
    incoming = defaultdict(list)
    hits: dict[str, tuple[tuple[str, ...], float]] = {}
    masses = trace.meta["incoming_mass"]

    def record(kind, names, strength):
        identity = f"{kind}|" + "|".join(names)
        if identity not in hits or strength > hits[identity][1]:
            hits[identity] = (tuple(n for n in names if n not in {"+", "-"}), strength)

    for src, dst, value in trace.edges:
        score = abs(value) / max(1e-12, masses[dst])
        if score < threshold or value == 0:
            continue
        sign = "+" if value > 0 else "-"
        incoming[dst].append((src, sign, score))
        a, b = trace.nodes[src].canonical, trace.nodes[dst].canonical
        record("edge", (a, sign, b), score)
        record("node", (a,), score)
        record("node", (b,), score)
    for mid, sign2, score2 in incoming[target]:
        for src, sign1, score1 in incoming[mid]:
            record(
                "path",
                (
                    trace.nodes[src].canonical,
                    sign1,
                    trace.nodes[mid].canonical,
                    sign2,
                    trace.nodes[target].canonical,
                ),
                min(score1, score2),
            )
    return hits


def catalogue(
    traces: list[Trace | None],
    namespace: str,
    *,
    limit: int,
    threshold: float,
    min_prevalence: int,
) -> dict:
    """Freeze build-only identities, prevalence and nonnegative coverage weights."""
    pool = defaultdict(list)
    for trace in traces:
        if trace is not None:
            for identity, (parts, weight) in observations(trace, threshold).items():
                pool[identity].append(weight)
    items = []
    for kind in ("node", "edge", "path"):
        group = [
            (label, values)
            for label, values in pool.items()
            if label.startswith(kind + "|") and len(values) >= min_prevalence
        ]
        group.sort(key=lambda it: (-sum(it[1]), it[0]))
        for label, values in group[:limit]:
            # Edge/path identity retains direction and the sign at every step.
            parts = tuple(
                part for part in label.split("|")[1:] if part not in {"+", "-"}
            )
            items.append(
                {
                    "id": key([namespace, label]),
                    "label": label,
                    "nodes": parts,
                    "kind": kind,
                    "weight": float(sum(values)),
                    "prevalence": len(values),
                    "magnitude": float(np.mean(values)),
                }
            )
    data = {
        "namespace": namespace,
        "threshold": threshold,
        "items": items,
        "build_traces": len(traces),
    }
    data["sha256"] = key(data)
    return data


def circuit_matrix(traces: list[Trace | None], reference: dict) -> np.ndarray:
    """Return matched strengths, exact zeros, or NaN for unavailable observations."""
    result = np.full((len(traces), len(reference["items"])), np.nan)
    for i, trace in enumerate(traces):
        if trace is None:
            continue
        scope = trace.meta.get("omission_catalogue")
        if scope is not None and scope != reference.get("sha256"):
            raise ValueError("Trace omission metadata uses a different frozen catalogue")
        found = observations(trace, reference["threshold"])
        for j, item in enumerate(reference["items"]):
            label = item["label"]
            if label in found:
                result[i, j] = found[label][1]
            elif not trace.omitted.intersection(item["nodes"]):
                # Vision input-edge truncation can hide an otherwise admissible path.
                is_partial_vision = (
                    "path_sources" in trace.meta
                    and item["nodes"][0].startswith("coordinate:")
                    and item["kind"] in {"edge", "path"}
                )
                if not is_partial_vision:
                    result[i, j] = 0.0
    return result


def choose_nodes(
    trace: Trace, reference: dict, count: int, seed: int
) -> tuple[list[Node], list[Node], list[Node]]:
    """Select important live nodes and size/layer/activation-matched controls."""
    rng = np.random.default_rng(seed)
    rank = defaultdict(float)
    for item in reference["items"]:
        if item["kind"] in {"edge", "path"} and item["nodes"][-1].startswith("target:"):
            for name in item["nodes"][:-1]:
                rank[name] += item["weight"]
    live = [n for n in trace.nodes if n.kind == "feature"]
    # Use explicit node instances, with their original positions, for intervention.
    top = [
        n
        for n in sorted(
            live, key=lambda n: (-rank[n.canonical], n.layer, n.position, n.index)
        )
        if rank[n.canonical] > 0
    ][:count]
    # Match layer and endpoint role where eligible. Pick controls near the
    # target-edge magnitude when the node is connected to the contrast.
    activation = {
        node: abs(value) for node, value in zip(live, trace.meta.get("features", []))
    }

    def controls(random: bool):
        chosen = []
        for node in top:
            available = [
                n
                for n in live
                if n.layer == node.layer
                and n.role == node.role
                and n not in top
                and n not in chosen
            ]
            if not available:
                return []
            available.sort(
                key=lambda n: (
                    abs(activation.get(n, 0) - activation.get(node, 0)),
                    n.position,
                    n.index,
                )
            )
            if random:
                match = available[: min(5, len(available))]
                chosen.append(match[int(rng.integers(len(match)))])
            else:
                chosen.append(
                    min(
                        available[: max(1, len(available) // 2)],
                        key=lambda n: rank[n.canonical],
                    )
                )
        return chosen

    return top, controls(True), controls(False)

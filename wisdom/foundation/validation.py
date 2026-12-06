"""Real-model engineering gates and fidelity diagnostics."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .adapters import choose, tap
from .artifacts import DATA, RESULTS, WEIGHTS, json_result, sha
from .circuits import (
    Trace,
    catalogue,
    circuit_matrix,
    load_tracer,
    trace_text,
    trace_vision,
)
from .data import articles, examples
from .sae import ablated, load_adapter, load_sae, pretrained_sae, reconstruction


def option_ids(adapter, batch) -> torch.Tensor | None:
    """Map the predefined two text options to single token IDs."""
    if adapter.kind == "vision":
        return None
    candidates = [
        [
            adapter.tokenizer.encode(text, add_special_tokens=False)
            for text in ex.options
        ]
        for ex in batch
    ]
    if any(len(token) != 1 for row in candidates for token in row):
        raise ValueError("Choice verbalizers must each be one token")
    return torch.tensor(
        [[x[0] for x in row] for row in candidates], device=adapter.device
    )


def fidelity(original, restored, zero, label, mask=None):
    """Summed loss/accuracy and KL on a fixed collection of valid targets."""

    def measured(logits):
        if mask is not None:
            logits = logits[:, :-1][mask[:, 1:]]
        logits = logits.float()
        return F.cross_entropy(logits, label, reduction="sum").item(), logits

    o, orig = measured(original)
    r, recon = measured(restored)
    z, _ = measured(zero)
    kl = (
        (orig.softmax(-1) * (orig.log_softmax(-1) - recon.log_softmax(-1))).sum().item()
    )
    return {
        "orig": o,
        "recon": r,
        "zero": z,
        "kl": kl,
        "correct_original": int((orig.argmax(-1) == label).sum()),
        "correct_recon": int((recon.argmax(-1) == label).sum()),
        "count": label.numel(),
    }


def _summation(stats):
    totals = {k: sum(s[k] for s in stats) for k in stats[0]}
    n = totals.pop("count")
    denom = totals["zero"] - totals["orig"]
    return {
        **{k: v / n for k, v in totals.items()},
        "count": n,
        "loss_recovery": (totals["zero"] - totals["recon"]) / denom
        if denom > 1e-8
        else None,
    }


@torch.no_grad()
def plt_fidelity(tracer, ids, reference_logits, options, label):
    """Compare full PLT replacement, zero-MLP and original forward on one prompt."""
    features = {}
    signed = []

    def save(layer):
        def hook(values, hook):
            features[layer] = values
            return values

        return hook

    def substitute(layer, zero):
        def hook(output, hook):
            if zero:
                return torch.zeros_like(output)
            restored = tracer.transcoders[layer](features[layer])
            signed.append(
                (
                    (restored - output).float().square().mean().item(),
                    output.float().square().mean().item(),
                )
            )
            return restored

        return hook

    def run(zero):
        hooks = []
        for layer in range(tracer.cfg.n_layers):
            hooks.extend(
                (
                    (f"blocks.{layer}.{tracer.feature_input_hook}", save(layer)),
                    (
                        f"blocks.{layer}.{tracer.original_feature_output_hook}",
                        substitute(layer, zero),
                    ),
                )
            )
        with tracer.hooks(fwd_hooks=hooks):
            return tracer(ids)[0, -1:, :].float()

    original = tracer(ids)[0, -1:, :].float()
    reconstructed, zero = run(False), run(True)
    options = options[0]
    losses = [
        F.cross_entropy(x[:, options], torch.tensor([label], device=ids.device)).item()
        for x in (original, reconstructed, zero)
    ]
    kl = (
        (
            original.softmax(-1)
            * (original.log_softmax(-1) - reconstructed.log_softmax(-1))
        )
        .sum()
        .item()
    )
    return {
        "orig_loss": losses[0],
        "recon_loss": losses[1],
        "zero_loss": losses[2],
        "kl": kl,
        "orig_correct": int(int(original[0, options].argmax()) == label),
        "recon_correct": int(int(reconstructed[0, options].argmax()) == label),
        "normalized_mlp_mse": sum(x for x, _ in signed)
        / max(1e-12, sum(y for _, y in signed)),
        "max_native_tracer_logit_error": float(
            (original - reference_logits.float()).abs().max()
        ),
    }


def sae_sanity(kind, config, manifest, profile, device, checkpoint, folder):
    """Check the saved dictionary on real held-out activations and original logits."""
    adapter = load_adapter(kind, config, device)
    model = load_sae(checkpoint, device)
    frozen = load_sae(checkpoint, device, frozen=True)
    bank = torch.load(
        RESULTS / profile / f"{kind}-train-bank.pt",
        weights_only=True,
        map_location="cpu",
    )
    dictionaries = {"trained": model, "frozen": frozen}
    if (
        adapter.revision == "c1899de289a04d12100db370d81485cdf75e47ca"
        and adapter.hook_id == "model.layers.14"
        and (WEIGHTS / "pretrained-sae/sae.safetensors").is_file()
    ):
        dictionaries["pretrained_topk"] = pretrained_sae(device)
    sizes = {k: reconstruction(m, bank["val"]) for k, m in dictionaries.items()}
    detail = {k: [] for k in dictionaries}
    started = perf_counter()
    if kind == "text":
        heldout = set(bank["parents"]["val"])
        payload = [
            v
            for i, v in articles(DATA / config["datasets"]["wikitext"])
            if str(i) in heldout
        ][:12]
    else:
        payload = examples(manifest, "sae_val", config)[:16]
    noop = True
    for i in range(0, len(payload), 2):
        batch = payload[i : i + 2]
        if kind == "text":
            x, mask = adapter.encode(batch, max_tokens=96)
            y = x[:, 1:][mask[:, 1:]]
        else:
            x, mask = adapter.encode([e.image() for e in batch])
            y = torch.tensor([e.label for e in batch], device=adapter.device)
        seq = kind == "text"
        with torch.no_grad():
            original = adapter.forward(x, mask, sequence=seq)
            with tap(adapter.hook, lambda value: value):
                unchanged = adapter.forward(x, mask, sequence=seq)
        noop = noop and torch.equal(unchanged, original)
        zero = ablated(adapter, x, mask, [], mode="zero", sequence=seq)
        for label, sae in dictionaries.items():
            recon = ablated(adapter, x, mask, [], sae, mode="reconstruct", sequence=seq)
            detail[label].append(
                fidelity(original, recon, zero, y, mask if seq else None)
            )
    row = examples(manifest, "build", config)[0]
    x, mask = adapter.encode([row.payload] if kind == "text" else [row.image()])
    with torch.no_grad(), tap(adapter.hook) as acts:
        baseline = adapter.forward(x, mask)
    z = model.encode(acts[0])
    feature = int(z.abs().amax(dim=(0, 1)).argmax())
    edited = ablated(adapter, x, mask, [feature], model)
    result = {
        "fidelity": {k: _summation(rows) for k, rows in detail.items()},
        "reconstruction": sizes,
        "noop_exact": noop,
        "test_intervention_max_logit_change": float((edited - baseline).abs().max()),
        "checkpoint_sha256": sha(checkpoint),
        "calibration_bank": bank["id"],
        "seconds": perf_counter() - started,
    }
    if "pretrained_topk" in sizes:
        result["pretrained_sha256"] = sha(WEIGHTS / "pretrained-sae/sae.safetensors")
    json_result(folder / "sae-sanity-detail.json", result)
    if (
        not noop
        or result["test_intervention_max_logit_change"] == 0
        or sizes["trained"]["mse"] >= sizes["frozen"]["mse"]
    ):
        raise RuntimeError("SAE real sanity gate failed. See sae-sanity-detail.json")
    return result


def circuit_sanity(kind, config, manifest, device, folder):
    """Real trace round-trip, disjoint catalogue lookup and component intervention."""
    from .measure import circuit_interventions

    adapter = load_adapter(kind, config, device)
    tracer = load_tracer(device) if kind == "text" else None
    graphs = []
    checks = []
    fidelity_rows = []
    for i, row in enumerate(
        examples(manifest, "build", config)[:6]
        + examples(manifest, "bo_val", config)[:4]
    ):
        x, mask = adapter.encode(
            [row.payload] if kind == "text" else [row.image()], max_tokens=64
        )
        with torch.no_grad():
            logits = adapter.forward(x, mask)
            options = option_ids(adapter, [row])
            chosen, foil = choose(logits, options)
        chosen, foil = int(chosen[0]), int(foil[0])
        if kind == "text":
            graph = trace_text(
                tracer,
                x[0, mask[0]],
                chosen,
                foil,
                config["graphs"],
                raw_path=(
                    folder / "tracer-raw-build.pt"
                    if i == 0 and manifest["task"] == "ioi"
                    else None
                ),
            )
        else:
            graph = trace_vision(adapter, x, mask, chosen, foil)
        graphs.append(Trace.deserialize(graph.serialize()))
        if i == 5:
            ref = catalogue(
                graphs, adapter.revision, limit=32, threshold=1e-4, min_prevalence=1
            )
        if i >= 6:
            check = circuit_interventions(
                adapter, tracer, x, mask, graphs[-1], ref, chosen, foil, 1, 41
            )
            if check:
                checks.append(check)
            if kind == "text":
                fidelity_rows.append(
                    plt_fidelity(tracer, x[0, mask[0]], logits, options, row.label)
                )
    strengths = circuit_matrix(graphs[-4:], ref)
    json_result(folder / "sanity-catalogue.json", ref)
    json_result(folder / "sanity-graph.json", graphs[0].serialize())
    result = {
        "n_build": 6,
        "n_validation": 4,
        "n_cat": strengths.shape[1],
        "valid_fraction": float(np.isfinite(strengths).mean()),
        "causal_checks": checks,
        "first_graph": {
            k: v
            for k, v in graphs[0].meta.items()
            if k not in {"incoming_mass", "path_sources", "features"}
        },
    }
    if fidelity_rows:
        summary = {
            k: float(np.mean([row[k] for row in fidelity_rows]))
            for k in fidelity_rows[0]
        }
        diff = summary["zero_loss"] - summary["orig_loss"]
        summary["loss_recovery"] = (
            (summary["zero_loss"] - summary["recon_loss"]) / diff
            if diff > 1e-8
            else None
        )
        result["plt_fidelity"] = summary
        result["plt_fidelity_rows"] = fidelity_rows
    json_result(folder / "circuit-sanity-detail.json", result)
    if (
        not strengths.shape[1]
        or not checks
        or not any(abs(x["top_drop"]) > 1e-6 for x in checks)
    ):
        raise RuntimeError(
            "Circuit real sanity gate failed. See circuit-sanity-detail.json"
        )
    return result

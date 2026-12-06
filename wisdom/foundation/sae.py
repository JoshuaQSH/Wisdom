"""Fit a residual SAE and measure error-preserving feature importance."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from models_info.sae import SparseAutoencoder
from .adapters import ModelAdapter, pool, tap
from .artifacts import DATA, WEIGHTS, atomic, key, read, sha
from .data import articles, examples


def load_adapter(
    kind: str, config: dict, device: str, hook: str | None = None
) -> ModelAdapter:
    """Load the pinned, frozen backbone using weights in the project."""
    if kind == "text":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = WEIGHTS / "qwen3-0.6b"
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=dtype,
            local_files_only=True,
            attn_implementation="eager",
        ).to(device)
        return ModelAdapter(
            model.eval().requires_grad_(False),
            config["models"]["text"]["revision"],
            hook or config["training"]["qwen_hook"],
            kind,
            tokenizer,
        )
    if kind == "vision":
        from torchvision.models import ViT_B_16_Weights, vit_b_16

        model = vit_b_16()
        model.load_state_dict(
            torch.load(
                WEIGHTS / "vit-b-16/vit_b_16-c867db91.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        return ModelAdapter(
            model.eval().to(device).requires_grad_(False),
            config["models"]["vision"]["sha256"],
            hook or config["training"]["vision_hook"],
            kind,
            preprocess=ViT_B_16_Weights.IMAGENET1K_V1.transforms(),
        )
    raise ValueError(f"Unknown backbone kind {kind}")


def _chunks(items, size):
    return (items[i : i + size] for i in range(0, len(items), size))


def activation_bank(
    adapter: ModelAdapter, config: dict, manifest: dict | None, path: Path
) -> dict:
    """Cache a bounded train/validation set of masked backbone vectors and parent IDs."""
    t = config["training"]
    bank_id = key(
        [
            adapter.revision,
            adapter.hook_id,
            t,
            manifest and manifest["sha256"],
            config["split_seed"],
        ]
    )
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if previous["id"] != bank_id:
            raise ValueError(f"Activation bank provenance differs at {path}")
        return previous
    started = perf_counter()
    source = DATA / config["datasets"]["wikitext"]
    if adapter.kind == "text":
        docs = sorted(
            articles(source), key=lambda row: key([config["split_seed"], row[0]])
        )
        nval = max(12, len(docs) // 6)
        groups = {"train": docs[nval:], "val": docs[:nval]}
        source_hash = sha(source)
    else:
        groups = {
            part: [(e.id, e) for e in examples(manifest, f"sae_{part}", config)]
            for part in ("train", "val")
        }
        source_hash = manifest["sha256"]
    result = {
        "id": bank_id,
        "source_hash": source_hash,
        "parents": {},
        "hook": adapter.hook_id,
        "revision": adapter.revision,
    }
    for part, dataset in groups.items():
        want = t[f"{part}_activations"]
        matrices, ids = [], []
        count = 0
        for batch in _chunks(dataset, 4 if adapter.kind == "text" else 12):
            payload = [x if adapter.kind == "text" else x.image() for _, x in batch]
            x, mask = adapter.encode(payload, max_tokens=t["tokens_per_doc"])
            with torch.no_grad(), tap(adapter.hook) as vectors:
                if adapter.kind == "text":
                    adapter.model.model(
                        input_ids=x, attention_mask=mask.long(), use_cache=False
                    )
                else:
                    adapter.model(x)
            activation_mask = mask.clone()
            if adapter.kind == "text":
                activation_mask[:, 0] = False
            values = vectors[0][activation_mask].float().cpu()
            matrices.append(values[: want - count])
            ids.extend(str(i) for i, _ in batch)
            count += len(values)
            if count >= want:
                break
        result[part] = torch.cat(matrices)
        result["parents"][part] = ids
    if len(result["train"]) < 2000 or len(result["val"]) < 200:
        raise ValueError("Activation bank has too few valid positions")
    result["seconds"] = perf_counter() - started
    atomic(path, lambda p: torch.save(result, p))
    return result


def reconstruction(
    model: SparseAutoencoder, values: torch.Tensor, batch_size: int = 512
) -> dict:
    """Held-out reconstruction, measured sparsity and feature prevalence."""
    x = values.float()
    variance = (x - x.mean(dim=0)).square().mean().item()
    prevalence = torch.zeros(model.width)
    squared, nonzero = 0.0, 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for rows in x.split(batch_size):
            z = model.encode(rows.to(device))
            squared += (rows.to(device) - model.decode(z)).square().sum().item()
            active = z > 0
            prevalence += active.sum(0).cpu()
            nonzero += active.sum().item()
    mse = squared / x.numel()
    counts = prevalence / len(x)
    return {
        "mse": mse,
        "explained_variance": 1 - mse / variance if variance else None,
        "measured_l0": nonzero / len(x),
        "dead_rate": (counts == 0).float().mean().item(),
        "rare_rate_below_0.1pct": (counts < 0.001).float().mean().item(),
        "positions": len(x),
    }


def train_sae(
    bank: dict,
    config: dict,
    seed: int,
    device: str,
    checkpoint: Path,
    *,
    relu: bool = False,
) -> dict:
    """Train/resume TopK or ReLU/L1 using paired initialization and fixed train scaling."""
    t = config["training"]
    train = bank["train"]
    d = train.shape[1]
    architecture = dict(
        input_dim=d, width=d * t["expansion"], topk=None if relu else t["topk"]
    )
    torch.manual_seed(seed)
    random = torch.Generator().manual_seed(seed)
    model = SparseAutoencoder(**architecture).to(device)
    with torch.no_grad():
        model.scale.copy_(train.square().mean().sqrt().clamp_min(1e-8))
        model.decoder.bias.copy_(train.mean(0).to(device) / model.scale)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    fingerprint = key([bank["id"], t, seed, relu, str(device)])
    previous = (
        torch.load(checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.exists()
        else None
    )
    step = 0
    total_seconds = 0.0
    if previous:
        if previous["id"] != fingerprint:
            raise ValueError(f"Checkpoint fingerprint differs at {checkpoint}")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        random.set_state(previous["rng"])
        total_seconds = previous["seconds"]
        step = previous["step"]
    fit = train.to(device)
    start = perf_counter()
    for i in range(step, t["steps"]):
        indices = torch.randint(
            len(train), (t["batch_activations"],), generator=random
        ).to(device)
        x = fit[indices]
        z = model.encode(x)
        loss = ((model.decode(z) - x) / model.scale).square().mean()
        if relu:
            loss = loss + t["relu_l1"] * z.abs().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite SAE loss at step {i}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.normalize_decoder()
        if (i + 1) % 100 == 0 or i + 1 == t["steps"]:
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            state = {
                "id": fingerprint,
                "architecture": architecture,
                "model": model.state_dict(),
                "initial": initial,
                "optimizer": optimizer.state_dict(),
                "rng": random.get_state(),
                "revision": bank["revision"],
                "hook": bank["hook"],
                "bank_id": bank["id"],
                "seed": seed,
                "step": i + 1,
                "seconds": total_seconds + perf_counter() - start,
            }
            atomic(checkpoint, lambda p: torch.save(state, p))
    trained = reconstruction(model, bank["val"])
    model.load_state_dict(initial)
    control = reconstruction(model, bank["val"])
    return {
        "trained": trained,
        "frozen": control,
        "seconds": state["seconds"] if step < t["steps"] else total_seconds,
        "checkpoint_sha256": sha(checkpoint),
        "bank_id": bank["id"],
        "steps": t["steps"],
    }


def load_sae(path: Path, device, *, frozen: bool = False) -> SparseAutoencoder:
    state = torch.load(path, weights_only=True, map_location="cpu")
    sae = SparseAutoencoder(**state["architecture"])
    sae.load_state_dict(state["initial" if frozen else "model"])
    return sae.eval().requires_grad_(False).to(device)


def pretrained_sae(device) -> SparseAutoencoder:
    """Read a matching residual-output TopK dictionary in EleutherAI Sparsify layout."""
    from safetensors.torch import load_file

    path = WEIGHTS / "pretrained-sae"
    cfg = read(path / "cfg.json")
    state = load_file(path / "sae.safetensors")
    if (
        cfg["activation"] != "topk"
        or cfg.get("transcode")
        or cfg.get("skip_connection")
    ):
        raise ValueError("Expected a residual TopK dictionary")
    width, d = state["encoder.weight"].shape
    model = SparseAutoencoder(d, width, cfg["k"])
    with torch.no_grad():
        model.encoder.weight.copy_(state["encoder.weight"])
        model.encoder.bias.copy_(state["encoder.bias"])
        model.decoder.bias.copy_(state["b_dec"])
        model.decoder.weight.copy_(state["W_dec"].T)
    return model.eval().requires_grad_(False).to(device)


def feature_rows(
    activation, gradient, mask, policy: str, sae: SparseAutoencoder | None
) -> tuple[np.ndarray, np.ndarray]:
    """Pool feature scalars and absolute activation-times-gradient importance."""
    with torch.no_grad():
        if sae is None:
            z, dz = activation.float(), gradient.float()
        else:
            z = sae.encode(activation)
            # dx/dz is the decoder in the error-preserving hook x+W_dec(z'-z).
            dz = F.linear(gradient.float(), sae.decoder.weight.T) * sae.scale
        return (
            pool(z, mask, policy).cpu().numpy(),
            pool((z * dz).abs(), mask, policy).cpu().numpy(),
        )


def ablated(
    adapter,
    x,
    mask,
    indices,
    sae=None,
    *,
    mode="ablate",
    scale=1.0,
    sequence=False,
    intervention_mask=None,
):
    """Run an original backbone with a selected feature subset removed or kept."""

    def edit(value):
        if sae is None:
            z = value
        else:
            z = sae.encode(value)
        if mode == "reconstruct":
            return sae.decode(z).to(value)
        if mode == "zero":
            return torch.zeros_like(value)
        keep = torch.ones(z.shape[-1], device=z.device, dtype=torch.bool)
        keep[list(indices)] = False
        if mode == "keep":
            keep = ~keep
        positions = mask if intervention_mask is None else (intervention_mask & mask)
        delta = -z * (~keep).to(z) * positions[..., None] * scale
        return value + (delta if sae is None else sae.delta(delta).to(value))

    with torch.no_grad(), tap(adapter.hook, edit):
        return adapter.forward(x, mask, sequence=sequence)

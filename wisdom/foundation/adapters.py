"""Position-aware collection and interventions for token and patch backbones."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ActivationBatch:
    values: Tensor
    mask: Tensor
    sample_ids: tuple[str, ...]
    roles: tuple[str, ...]
    hook_id: str
    revision: str

    def __post_init__(self):
        if self.values.ndim != 3 or self.values.shape[:2] != self.mask.shape:
            raise ValueError("Expected activations [B,T,D] and a [B,T] mask")
        if self.mask.dtype != torch.bool or len(self.sample_ids) != len(self.values):
            raise ValueError("Expected Boolean mask and one sample ID per row")
        if len(self.roles) != self.values.shape[1]:
            raise ValueError("Expected one role per position")
        if self.values.device != self.mask.device:
            raise ValueError("Activation and mask devices differ")

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype


def position_indices(mask: Tensor) -> Tensor:
    """Last true index per row, with -1 for a row with no valid positions."""
    return torch.where(mask, torch.arange(mask.shape[1], device=mask.device), -1).amax(
        dim=1
    )


def pool(values: Tensor, mask: Tensor, policy: str = "last") -> Tensor:
    """Reduce [B,T,D] to [B,D]. Empty rows remain NaN."""
    if values.ndim != 3 or values.shape[:2] != mask.shape:
        raise ValueError("Pooling mask must align with [B,T,D]")
    indices = position_indices(mask)
    rows = torch.arange(len(values), device=values.device)
    if policy == "last":
        result = values[rows, indices.clamp_min(0)]
    elif policy == "cls":
        result = values[:, 0]
        indices = torch.where(mask[:, 0], 0, -1)
    elif policy == "mean":
        result = values.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(
            1, keepdim=True
        ).clamp_min(1)
    elif policy == "max":
        result = values.masked_fill(~mask[..., None], -torch.inf).amax(1)
    else:
        raise ValueError(f"Unknown pooling policy {policy}")
    return result.masked_fill((indices < 0)[:, None], float("nan"))


@contextmanager
def tap(module: nn.Module, edit: Callable[[Tensor], Tensor] | None = None):
    """Capture the tensor at a hook and optionally replace it for a scoped call."""
    captured: list[Tensor] = []

    def hook(_module, _args, output):
        value = output[0] if isinstance(output, tuple) else output
        if not isinstance(value, Tensor):
            raise TypeError(
                "Tap expects a tensor or tuple whose first element is a tensor"
            )
        captured.append(value)
        if edit is None:
            return None
        changed = edit(value)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    handle = module.register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


@dataclass(frozen=True)
class ModelAdapter:
    model: nn.Module
    revision: str
    hook_id: str
    kind: str
    tokenizer: object | None = None
    preprocess: Callable | None = None

    @property
    def hook(self) -> nn.Module:
        return self.model.get_submodule(self.hook_id)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def pooling(self) -> str:
        return "last" if self.kind == "text" else "cls"

    def encode(self, examples, *, max_tokens: int = 192) -> tuple[Tensor, Tensor]:
        if self.kind == "text":
            return self.pad([self.tokens(s, max_tokens) for s in examples])
        images = torch.stack([self.preprocess(item) for item in examples]).to(
            self.device
        )
        tokens = self.model.encoder.pos_embedding.shape[1]
        return images, torch.ones(
            len(images), tokens, device=self.device, dtype=torch.bool
        )

    def tokens(self, text: str, max_tokens: int) -> list[int]:
        """Prepend the same valid initial sentinel for original and tracer forwards."""
        pieces = self.tokenizer.encode(text, add_special_tokens=False)
        return [self.tokenizer.pad_token_id, *pieces[-(max_tokens - 1) :]]

    def pad(self, sequences: list[list[int]]) -> tuple[Tensor, Tensor]:
        """Right-pad pre-tokenized examples without marking pad tokens valid."""
        if not sequences or any(len(seq) == 0 for seq in sequences):
            raise ValueError("Each prompt must contain at least one token")
        width = max(map(len, sequences))
        ids = torch.full(
            (len(sequences), width), self.tokenizer.pad_token_id, dtype=torch.long
        )
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i, seq in enumerate(sequences):
            ids[i, : len(seq)] = torch.as_tensor(seq)
            mask[i, : len(seq)] = True
        return ids.to(self.device), mask.to(self.device)

    def forward(
        self, inputs: Tensor, mask: Tensor, *, sequence: bool = False
    ) -> Tensor:
        if self.kind == "text":
            output = self.model(
                input_ids=inputs, attention_mask=mask.long(), use_cache=False
            ).logits
            return output if sequence else pool(output, mask, "last")
        if sequence:
            raise ValueError("Sequence logits only apply to language models")
        return self.model(inputs)

    def collect(
        self, inputs: Tensor, mask: Tensor, sample_ids: tuple[str, ...]
    ) -> tuple[Tensor, ActivationBatch]:
        with torch.no_grad(), tap(self.hook) as values:
            logits = self.forward(inputs, mask)
        if len(values) != 1:
            raise RuntimeError("The configured hook must fire exactly once")
        roles = (
            ("token",) * mask.shape[1]
            if self.kind == "text"
            else ("cls",) + ("patch",) * (mask.shape[1] - 1)
        )
        return logits, ActivationBatch(
            values[0], mask, sample_ids, roles, self.hook_id, self.revision
        )


def contrast(logits: Tensor, chosen: Tensor, foil: Tensor) -> Tensor:
    """Per-example signed logit margin for a fixed prediction/alternative pair."""
    return logits.gather(1, chosen[:, None]).squeeze(1) - logits.gather(
        1, foil[:, None]
    ).squeeze(1)


def choose(logits: Tensor, options: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Freeze the model's top two predictions, optionally among task options."""
    if options is None:
        ids = logits.topk(2, dim=1).indices
    else:
        ids = options.gather(1, logits.gather(1, options).topk(2, dim=1).indices)
    return ids[:, 0], ids[:, 1]

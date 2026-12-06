"""Small centered sparse autoencoder for backbone activations."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SparseAutoencoder(nn.Module):
    """Encode [..., input_dim] into [..., width] and decode to input space.

    The decoder bias centers the encoder input. Scalar normalization is set
    from training activations. Pass topk=None for the ReLU/L1 control.
    """

    def __init__(self, input_dim: int, width: int, topk: int | None):
        super().__init__()
        if min(input_dim, width) < 1 or (topk is not None and not 1 <= topk <= width):
            raise ValueError("Require positive dimensions and 1 <= topk <= width")
        self.input_dim, self.width, self.topk = input_dim, width, topk
        self.encoder = nn.Linear(input_dim, width)
        self.decoder = nn.Linear(width, input_dim)
        self.register_buffer("scale", torch.tensor(1.0))
        with torch.no_grad():
            self.normalize_decoder()
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()
            self.decoder.bias.zero_()

    def encode(self, x: Tensor) -> Tensor:
        positive = self.encoder(
            x.to(self.encoder.weight) / self.scale - self.decoder.bias
        ).relu()
        if self.topk is None:
            return positive
        values, indices = positive.topk(self.topk, dim=-1, sorted=False)
        return torch.zeros_like(positive).scatter(-1, indices, values)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z) * self.scale

    def delta(self, z: Tensor) -> Tensor:
        """Map a latent intervention to the original activation coordinates."""
        return F.linear(z, self.decoder.weight) * self.scale

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.decoder.weight.div_(self.decoder.weight.norm(dim=0).clamp_min(1e-12))

    def architecture(self) -> dict:
        return {"input_dim": self.input_dim, "width": self.width, "topk": self.topk}

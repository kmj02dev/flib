from __future__ import annotations

import torch
from torch import nn


class LinearClassifier(nn.Module):
    """Apply a linear classifier to flattened batched inputs."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.linear = nn.Linear(input_dim, num_classes, bias=bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits for a batch of inputs."""
        flattened = torch.flatten(inputs, start_dim=1)
        return self.linear(flattened)

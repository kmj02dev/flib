from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn

ActivationFactory = Callable[[], nn.Module]


class MLP(nn.Module):
    """Build a configurable multilayer perceptron for flattened inputs."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        num_classes: int,
        dropout: float = 0.0,
        activation: ActivationFactory = nn.ReLU,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0).")

        dimensions = tuple(hidden_dims)
        if any(dimension <= 0 for dimension in dimensions):
            raise ValueError("All hidden dimensions must be positive.")

        self.input_dim = input_dim
        self.hidden_dims = dimensions
        self.num_classes = num_classes
        self.dropout = dropout

        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in dimensions:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            activation_layer = activation()
            if not isinstance(activation_layer, nn.Module):
                raise TypeError("activation must return an nn.Module instance.")
            layers.append(activation_layer)
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits for a batch of inputs."""
        flattened = torch.flatten(inputs, start_dim=1)
        return self.layers(flattened)

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ..node import TorchNode
from ..types import ModelUpdate


def clone_model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a model state to CPU memory."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def node_as_update(node: TorchNode, num_samples: int) -> ModelUpdate:
    """Represent a node model as an aggregation update."""
    return ModelUpdate(
        node_id=node.node_id,
        state_dict=clone_model_state(node.model),
        num_samples=num_samples,
        base_version=node.model_version,
    )


def consensus_distance(
    nodes: Sequence[TorchNode],
    mean_state: dict[str, torch.Tensor],
) -> float:
    """Compute the RMS distance from the mean network model."""
    squared_error = 0.0
    value_count = 0

    for node in nodes:
        node_state = clone_model_state(node.model)
        for name, mean_tensor in mean_state.items():
            if not mean_tensor.is_floating_point():
                continue
            difference = node_state[name] - mean_tensor
            squared_error += difference.square().sum().item()
            value_count += difference.numel()

    return (squared_error / value_count) ** 0.5

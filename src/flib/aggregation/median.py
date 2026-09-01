from __future__ import annotations

from collections.abc import Sequence

import torch

from ..types import ModelState, ModelUpdate
from .base import Aggregator
from .utils import validate_updates


class Median(Aggregator):
    """Compute a coordinate-wise median of model updates."""

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelState:
        """Return the coordinate-wise median model state."""
        validate_updates(updates)
        aggregated_state: ModelState = {}

        for name, reference in updates[0].state_dict.items():
            if reference.is_complex():
                raise TypeError("Median does not support complex model parameters.")
            if reference.is_floating_point():
                values = torch.stack(
                    [update.state_dict[name] for update in updates]
                )
                aggregated_state[name] = values.median(dim=0).values
            else:
                largest = max(
                    range(len(updates)),
                    key=lambda index: updates[index].num_samples,
                )
                aggregated_state[name] = updates[largest].state_dict[name].clone()

        return aggregated_state

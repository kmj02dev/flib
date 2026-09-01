from __future__ import annotations

from collections.abc import Sequence

import torch

from ..types import ModelState, ModelUpdate
from .base import Aggregator
from .utils import validate_updates


class FedAvg(Aggregator):
    def aggregate(
        self,
        updates: Sequence[ModelUpdate],
    ) -> ModelState:
        """Compute a sample-weighted average of model states."""
        validate_updates(updates)
        total_samples = sum(update.num_samples for update in updates)
        coefficients = [update.num_samples / total_samples for update in updates]
        state_names = updates[0].state_dict.keys()
        aggregated_state: ModelState = {}

        for name in state_names:
            reference = updates[0].state_dict[name]

            if reference.is_floating_point() or reference.is_complex():
                accumulator = torch.zeros_like(reference)
                for coefficient, update in zip(coefficients, updates):
                    accumulator.add_(
                        update.state_dict[name],
                        alpha=coefficient,
                    )
                aggregated_state[name] = accumulator
            else:
                largest = max(
                    range(len(updates)),
                    key=lambda index: updates[index].num_samples,
                )
                aggregated_state[name] = updates[largest].state_dict[name].clone()

        return aggregated_state

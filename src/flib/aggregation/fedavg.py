from __future__ import annotations

from collections.abc import Sequence

import torch

from ..types import ModelUpdate
from .base import Aggregator


class FedAvg(Aggregator):
    def aggregate(
        self,
        updates: Sequence[ModelUpdate],
    ) -> dict[str, torch.Tensor]:
        """Compute a sample-weighted average of model states."""
        if not updates:
            raise ValueError("At least one model update is required.")

        self._validate_updates(updates)
        total_samples = sum(update.num_samples for update in updates)
        coefficients = [update.num_samples / total_samples for update in updates]
        state_names = updates[0].state_dict.keys()
        aggregated_state: dict[str, torch.Tensor] = {}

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

    @staticmethod
    def _validate_updates(updates: Sequence[ModelUpdate]) -> None:
        """Validate compatible keys, shapes, and data types."""
        reference = updates[0].state_dict
        reference_names = set(reference)

        for update in updates[1:]:
            if set(update.state_dict) != reference_names:
                raise ValueError("All updates must contain the same parameters.")

            for name, tensor in update.state_dict.items():
                expected = reference[name]
                if tensor.shape != expected.shape:
                    raise ValueError(f"Parameter {name!r} has an incompatible shape.")
                if tensor.dtype != expected.dtype:
                    raise ValueError(f"Parameter {name!r} has an incompatible dtype.")

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..types import ModelState, ModelUpdate
from .base import Aggregator
from .utils import validate_updates


class TrimmedMean(Aggregator):
    """Compute a coordinate-wise mean after trimming extreme values."""

    def __init__(self, trim_ratio: float = 0.1) -> None:
        if not 0.0 <= trim_ratio < 0.5:
            raise ValueError("trim_ratio must be in the range [0.0, 0.5).")
        self.trim_ratio = trim_ratio

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelState:
        """Return a coordinate-wise trimmed mean model state."""
        validate_updates(updates)
        trim_count = int(len(updates) * self.trim_ratio)
        aggregated_state: ModelState = {}

        for name, reference in updates[0].state_dict.items():
            if reference.is_complex():
                raise TypeError(
                    "TrimmedMean does not support complex model parameters."
                )
            if reference.is_floating_point():
                values = torch.stack(
                    [update.state_dict[name] for update in updates]
                )
                sorted_values = values.sort(dim=0).values
                if trim_count:
                    sorted_values = sorted_values[trim_count:-trim_count]
                aggregated_state[name] = sorted_values.mean(dim=0)
            else:
                largest = max(
                    range(len(updates)),
                    key=lambda index: updates[index].num_samples,
                )
                aggregated_state[name] = updates[largest].state_dict[name].clone()

        return aggregated_state

    def state_dict(self) -> dict[str, Any]:
        """Return the configured trim ratio."""
        return {"trim_ratio": self.trim_ratio}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the configured trim ratio."""
        if "trim_ratio" in state:
            trim_ratio = float(state["trim_ratio"])
            if not 0.0 <= trim_ratio < 0.5:
                raise ValueError("trim_ratio must be in the range [0.0, 0.5).")
            self.trim_ratio = trim_ratio

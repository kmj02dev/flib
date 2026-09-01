from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ..types import ModelState, ModelUpdate


class Aggregator(ABC):
    @abstractmethod
    def aggregate(
        self,
        updates: Sequence[ModelUpdate],
    ) -> ModelState:
        """Aggregate model updates into a model state."""
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        """Return aggregator state for checkpointing."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore aggregator state from a checkpoint."""

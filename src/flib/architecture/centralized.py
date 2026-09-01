from __future__ import annotations

from typing import Any

from ..types import RoundContext, RoundResult
from .base import Architecture
from .utils import clone_model_state


class Centralized(Architecture):
    def run_round(self, context: RoundContext) -> RoundResult:
        """Train selected clients and aggregate them at one coordinator."""
        self._require_initialized()
        assert self.evaluator is not None
        evaluator = self.evaluator
        selected = evaluator.select(self.nodes, context.clients_per_round)
        global_state = clone_model_state(evaluator.model)

        for node in selected:
            node.model.load_state_dict(global_state)
            node.model_version = evaluator.model_version

        updates = [node.train(context.local_epochs) for node in selected]
        aggregated_state = self.aggregator.aggregate(updates)
        evaluator.model.load_state_dict(aggregated_state)
        evaluator.model_version += 1
        evaluation = evaluator.evaluate()

        return RoundResult(
            context=context,
            evaluation=evaluation,
            selected_node_ids=tuple(node.node_id for node in selected),
            metadata={
                "mean_train_loss": sum(
                    update.metrics.get("train_loss", 0.0) for update in updates
                )
                / len(updates),
            },
        )

    def state_dict(self) -> dict[str, Any]:
        """Return centralized runtime state."""
        return self._common_state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore centralized runtime state."""
        self._load_common_state(state)

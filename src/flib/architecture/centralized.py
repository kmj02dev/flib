from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..node import Node
from ..types import RoundContext, RoundResult
from .base import Architecture
from .utils import apply_model_state, clone_model_state, validate_model_compatibility


class Centralized(Architecture):
    def __init__(self, coordinator: Node, clients: Sequence[Node]) -> None:
        if not clients:
            raise ValueError("At least one client node is required.")
        self.coordinator = coordinator
        self.clients = list(clients)
        super().__init__([coordinator, *clients])
        validate_model_compatibility(self.nodes)

    @property
    def training_nodes(self) -> Sequence[Node]:
        """Return centralized client nodes."""
        return self.clients

    @property
    def evaluation_nodes(self) -> Sequence[Node]:
        """Return the coordinator used for evaluation."""
        return (self.coordinator,)

    def run_round(self, context: RoundContext) -> RoundResult:
        """Train selected clients and aggregate them at the coordinator."""
        self._require_initialized()
        selected = self._select_nodes(
            self.coordinator,
            self.clients,
            context.clients_per_round,
        )
        coordinator_state = clone_model_state(self.coordinator.model)

        for node in selected:
            apply_model_state(
                node,
                coordinator_state,
                self.coordinator.model_version,
            )

        updates = [node.train(context.local_epochs) for node in selected]
        aggregated_state = self.coordinator.aggregate(updates)

        for node in self.clients:
            apply_model_state(
                node,
                aggregated_state,
                self.coordinator.model_version,
            )

        evaluation = self.coordinator.evaluate()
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
        state = self._common_state_dict()
        state["coordinator"] = self.coordinator.node_id
        state["clients"] = tuple(node.node_id for node in self.clients)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore centralized runtime state."""
        expected_clients = tuple(node.node_id for node in self.clients)
        if state.get("coordinator") != self.coordinator.node_id:
            raise ValueError("Checkpoint coordinator does not match this architecture.")
        if tuple(state.get("clients", ())) != expected_clients:
            raise ValueError("Checkpoint clients do not match this architecture.")
        self._load_common_state(state)

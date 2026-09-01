from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..node import Node
from ..types import ModelUpdate, RoundContext, RoundResult
from .base import Architecture
from .utils import (
    apply_model_state,
    clone_model_state,
    validate_model_compatibility,
)


class Hierarchical(Architecture):
    def __init__(
        self,
        cloud: Node,
        groups: Mapping[Node, Sequence[Node]],
    ) -> None:
        if not groups:
            raise ValueError("At least one edge group is required.")
        if any(not clients for clients in groups.values()):
            raise ValueError("Edge groups must not be empty.")

        self.cloud = cloud
        self.groups = {edge: tuple(clients) for edge, clients in groups.items()}
        self.edges = list(self.groups)
        self.clients = [
            client for clients in self.groups.values() for client in clients
        ]
        super().__init__([cloud, *self.edges, *self.clients])
        validate_model_compatibility(self.nodes)

    @property
    def training_nodes(self) -> Sequence[Node]:
        """Return all client nodes connected to edges."""
        return self.clients

    @property
    def evaluation_nodes(self) -> Sequence[Node]:
        """Return the cloud node used for evaluation."""
        return (self.cloud,)

    def run_round(self, context: RoundContext) -> RoundResult:
        """Aggregate clients at edges and edge updates at the cloud."""
        self._require_initialized()
        cloud_state = clone_model_state(self.cloud.model)
        cloud_version = self.cloud.model_version
        edge_updates: list[ModelUpdate] = []
        selected_ids: list[str] = []

        for edge, clients in self.groups.items():
            apply_model_state(edge, cloud_state, cloud_version)
            edge_state = clone_model_state(edge.model)
            for client in clients:
                apply_model_state(client, edge_state, edge.model_version)

            updates = [client.train(context.local_epochs) for client in clients]
            aggregated_edge_state = edge.aggregate(updates)
            selected_ids.extend(client.node_id for client in clients)
            edge_updates.append(
                ModelUpdate(
                    node_id=edge.node_id,
                    state_dict=aggregated_edge_state,
                    num_samples=sum(update.num_samples for update in updates),
                    base_version=cloud_version,
                )
            )

        self.cloud.aggregate(edge_updates)
        evaluation = self.cloud.evaluate()
        return RoundResult(
            context=context,
            evaluation=evaluation,
            selected_node_ids=tuple(selected_ids),
            metadata={
                "groups": tuple(edge.node_id for edge in self.edges),
            },
        )

    def state_dict(self) -> dict[str, Any]:
        """Return hierarchical runtime state."""
        state = self._common_state_dict()
        state["cloud"] = self.cloud.node_id
        state["groups"] = {
            edge.node_id: tuple(client.node_id for client in clients)
            for edge, clients in self.groups.items()
        }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore hierarchical runtime state."""
        expected_groups = {
            edge.node_id: tuple(client.node_id for client in clients)
            for edge, clients in self.groups.items()
        }
        if state.get("cloud") != self.cloud.node_id:
            raise ValueError("Checkpoint cloud node does not match this architecture.")
        if state.get("groups") != expected_groups:
            raise ValueError("Checkpoint groups do not match this architecture.")
        self._load_common_state(state)

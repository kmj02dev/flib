from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..node import Node
from ..topology import Topology
from ..types import EvaluationResult, ModelUpdate, RoundContext, RoundResult
from .base import Architecture
from .utils import (
    average_evaluations,
    clone_update,
    consensus_distance,
    validate_model_compatibility,
)


class Decentralized(Architecture):
    def __init__(self, nodes: Sequence[Node], topology: Topology) -> None:
        super().__init__(nodes)
        self.topology = topology
        validate_model_compatibility(self.nodes)

    @property
    def training_nodes(self) -> Sequence[Node]:
        """Return all decentralized peer nodes."""
        return self.nodes

    @property
    def evaluation_nodes(self) -> Sequence[Node]:
        """Return all peers used for network evaluation."""
        return self.nodes

    def run_round(self, context: RoundContext) -> RoundResult:
        """Train peers and synchronously aggregate neighbor snapshots."""
        self._require_initialized()
        selected = self._select_nodes(
            self.nodes[0],
            self.nodes,
            context.clients_per_round,
        )
        selected_ids = [node.node_id for node in selected]

        round_updates = {
            node.node_id: node.train(context.local_epochs) for node in selected
        }
        neighborhoods: dict[str, list[ModelUpdate]] = {}
        for node in selected:
            neighbor_ids = self.topology.neighbors(node.node_id, selected_ids)
            if any(neighbor_id not in round_updates for neighbor_id in neighbor_ids):
                raise ValueError("Topology returned a node outside the current round.")
            neighborhoods[node.node_id] = [
                clone_update(round_updates[node.node_id]),
                *[
                    clone_update(round_updates[neighbor_id])
                    for neighbor_id in neighbor_ids
                    if neighbor_id != node.node_id
                ],
            ]

        for node in selected:
            node.aggregate(neighborhoods[node.node_id])

        evaluation = average_evaluations(
            [node.evaluate() for node in self.evaluation_nodes]
        )
        metrics = dict(evaluation.metrics)
        metrics["consensus_distance"] = consensus_distance(self.nodes)

        return RoundResult(
            context=context,
            evaluation=EvaluationResult(metrics, evaluation.num_samples),
            selected_node_ids=tuple(selected_ids),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return decentralized runtime state."""
        state = self._common_state_dict()
        state["topology"] = type(self.topology).__name__
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore decentralized runtime state."""
        if state.get("topology") != type(self.topology).__name__:
            raise ValueError("Checkpoint topology does not match this architecture.")
        self._load_common_state(state)

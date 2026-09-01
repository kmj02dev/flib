from __future__ import annotations

from typing import Any

from ..aggregation import Aggregator
from ..topology import Topology
from ..types import EvaluationResult, RoundContext, RoundResult
from .base import Architecture
from .utils import consensus_distance, node_as_update


class Decentralized(Architecture):
    def __init__(self, aggregator: Aggregator, topology: Topology) -> None:
        super().__init__(aggregator)
        self.topology = topology

    def run_round(self, context: RoundContext) -> RoundResult:
        """Train peers and synchronously aggregate neighbor updates."""
        self._require_initialized()
        assert self.evaluator is not None
        evaluator = self.evaluator
        selected = evaluator.select(self.nodes, context.clients_per_round)
        selected_ids = [node.node_id for node in selected]
        updates = {node.node_id: node.train(context.local_epochs) for node in selected}
        next_states = {}

        for node in selected:
            neighbor_ids = self.topology.neighbors(node.node_id, selected_ids)
            neighborhood = [updates[node.node_id]] + [
                updates[neighbor_id] for neighbor_id in neighbor_ids
            ]
            next_states[node.node_id] = self.aggregator.aggregate(neighborhood)

        for node in selected:
            node.model.load_state_dict(next_states[node.node_id])
            node.model_version += 1

        network_updates = []
        for node in self.nodes:
            assert node.train_loader is not None
            network_updates.append(
                node_as_update(
                    node,
                    len(node.train_loader.dataset),  # type: ignore[arg-type]
                )
            )
        mean_state = self.aggregator.aggregate(network_updates)
        evaluator.model.load_state_dict(mean_state)
        evaluator.model_version = context.round_number
        evaluation = evaluator.evaluate()
        metrics = dict(evaluation.metrics)
        metrics["consensus_distance"] = consensus_distance(
            self.nodes,
            mean_state,
        )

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
        self._load_common_state(state)

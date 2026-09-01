from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ..aggregation import Aggregator
from ..config import ExperimentConfig
from ..node import TorchNode
from ..types import ModelUpdate, RoundContext, RoundResult
from .base import Architecture
from .utils import clone_model_state


class Hierarchical(Architecture):
    def __init__(
        self,
        aggregator: Aggregator,
        client_groups: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
    ) -> None:
        super().__init__(aggregator)
        if isinstance(client_groups, Mapping):
            self.client_groups = {
                str(name): tuple(node_ids) for name, node_ids in client_groups.items()
            }
        else:
            self.client_groups = {
                f"group-{index}": tuple(node_ids)
                for index, node_ids in enumerate(client_groups, start=1)
            }
        if not self.client_groups:
            raise ValueError("At least one client group is required.")
        self.edge_states: dict[str, dict[str, torch.Tensor]] = {}

    def initialize(
        self,
        nodes: Sequence[TorchNode],
        evaluator: TorchNode,
        config: ExperimentConfig,
    ) -> None:
        """Initialize and validate externally supplied client groups."""
        super().initialize(nodes, evaluator, config)
        node_ids = {node.node_id for node in nodes}
        grouped_ids = [
            node_id for group in self.client_groups.values() for node_id in group
        ]

        if len(grouped_ids) != len(set(grouped_ids)):
            raise ValueError("A client cannot appear in more than one group.")
        if set(grouped_ids) != node_ids:
            raise ValueError("Client groups must contain every node exactly once.")
        if any(not group for group in self.client_groups.values()):
            raise ValueError("Client groups must not be empty.")

        initial_state = clone_model_state(evaluator.model)
        self.edge_states = {
            name: {key: tensor.clone() for key, tensor in initial_state.items()}
            for name in self.client_groups
        }

    def run_round(self, context: RoundContext) -> RoundResult:
        """Aggregate clients at edges and edge models at the cloud."""
        self._require_initialized()
        assert self.evaluator is not None
        evaluator = self.evaluator
        nodes_by_id = {node.node_id: node for node in self.nodes}
        cloud_state = clone_model_state(evaluator.model)
        edge_updates = []
        selected_ids: list[str] = []

        for group_name, group_ids in self.client_groups.items():
            group_nodes = [nodes_by_id[node_id] for node_id in group_ids]
            for node in group_nodes:
                node.model.load_state_dict(cloud_state)
                node.model_version = evaluator.model_version

            updates = [node.train(context.local_epochs) for node in group_nodes]
            edge_state = self.aggregator.aggregate(updates)
            self.edge_states[group_name] = edge_state
            selected_ids.extend(group_ids)
            edge_updates.append(
                ModelUpdate(
                    node_id=group_name,
                    state_dict=edge_state,
                    num_samples=sum(update.num_samples for update in updates),
                    base_version=evaluator.model_version,
                )
            )

        cloud_model_state = self.aggregator.aggregate(edge_updates)
        evaluator.model.load_state_dict(cloud_model_state)
        evaluator.model_version += 1
        evaluation = evaluator.evaluate()

        return RoundResult(
            context=context,
            evaluation=evaluation,
            selected_node_ids=tuple(selected_ids),
            metadata={"groups": tuple(self.client_groups)},
        )

    def state_dict(self) -> dict[str, Any]:
        """Return hierarchical runtime and edge states."""
        state = self._common_state_dict()
        state["edge_states"] = self.edge_states
        state["client_groups"] = self.client_groups
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore hierarchical runtime and edge states."""
        self._load_common_state(state)
        self.edge_states = state["edge_states"]

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ..config import ExperimentConfig
from ..node import Node
from ..types import RoundContext, RoundResult


class Architecture(ABC):
    def __init__(self, nodes: Sequence[Node]) -> None:
        if not nodes:
            raise ValueError("At least one node is required.")
        if len({node.node_id for node in nodes}) != len(nodes):
            raise ValueError("Node IDs must be unique within an architecture.")

        self.nodes = list(nodes)
        self.config: ExperimentConfig | None = None
        self.initialized = False

    @property
    def name(self) -> str:
        """Return the architecture name."""
        return type(self).__name__

    @property
    @abstractmethod
    def training_nodes(self) -> Sequence[Node]:
        """Return nodes that perform local training."""
        raise NotImplementedError

    @property
    @abstractmethod
    def evaluation_nodes(self) -> Sequence[Node]:
        """Return nodes that perform round evaluation."""
        raise NotImplementedError

    def initialize(self, config: ExperimentConfig) -> None:
        """Attach experiment configuration to the supplied nodes."""
        self.config = config
        self.initialized = True

    @abstractmethod
    def run_round(self, context: RoundContext) -> RoundResult:
        """Run one federated learning round."""
        raise NotImplementedError

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Return architecture state for checkpointing."""
        raise NotImplementedError

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore architecture state from a checkpoint."""
        raise NotImplementedError

    def _common_state_dict(self) -> dict[str, Any]:
        self._require_initialized()
        return {
            "nodes": {node.node_id: node.state_dict() for node in self.nodes},
        }

    def _load_common_state(self, state: dict[str, Any]) -> None:
        self._require_initialized()
        node_states = state["nodes"]
        for node in self.nodes:
            if node.node_id not in node_states:
                raise ValueError(f"Missing state for node {node.node_id!r}.")
            node.load_state_dict(node_states[node.node_id])

    def _select_nodes(
        self,
        selector: Node,
        candidates: Sequence[Node],
        count: int,
    ) -> list[Node]:
        if count == len(candidates):
            return list(candidates)

        selected = selector.select(candidates, count)
        selected_ids = {node.node_id for node in selected}
        candidate_ids = {node.node_id for node in candidates}
        if len(selected_ids) != count or not selected_ids <= candidate_ids:
            raise ValueError("Node selection returned invalid candidates.")
        return [node for node in candidates if node.node_id in selected_ids]

    def _require_initialized(self) -> None:
        if not self.initialized:
            raise RuntimeError("Architecture must be initialized before use.")

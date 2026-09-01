from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ..aggregation import Aggregator
from ..config import ExperimentConfig
from ..node import TorchNode
from ..types import RoundContext, RoundResult


class Architecture(ABC):
    def __init__(self, aggregator: Aggregator) -> None:
        self.aggregator = aggregator
        self.nodes: list[TorchNode] = []
        self.evaluator: TorchNode | None = None
        self.config: ExperimentConfig | None = None
        self.initialized = False

    @property
    def name(self) -> str:
        """Return the architecture name."""
        return type(self).__name__

    def initialize(
        self,
        nodes: Sequence[TorchNode],
        evaluator: TorchNode,
        config: ExperimentConfig,
    ) -> None:
        """Attach runtime nodes and experiment configuration."""
        if not nodes:
            raise ValueError("At least one training node is required.")
        if len({node.node_id for node in nodes}) != len(nodes):
            raise ValueError("Node IDs must be unique.")

        self.nodes = list(nodes)
        self.evaluator = evaluator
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
        assert self.evaluator is not None
        return {
            "nodes": {node.node_id: node.state_dict() for node in self.nodes},
            "evaluator": self.evaluator.state_dict(),
            "aggregator": self.aggregator.state_dict(),
        }

    def _load_common_state(self, state: dict[str, Any]) -> None:
        self._require_initialized()
        assert self.evaluator is not None
        node_states = state["nodes"]
        for node in self.nodes:
            if node.node_id not in node_states:
                raise ValueError(f"Missing state for node {node.node_id!r}.")
            node.load_state_dict(node_states[node.node_id])

        self.evaluator.load_state_dict(state["evaluator"])
        self.aggregator.load_state_dict(state.get("aggregator", {}))

    def _require_initialized(self) -> None:
        if not self.initialized or self.evaluator is None:
            raise RuntimeError("Architecture must be initialized before use.")

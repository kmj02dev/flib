from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeAlias

import torch

ModelState: TypeAlias = dict[str, torch.Tensor]


def _validate_metrics(metrics: dict[str, float]) -> None:
    for name, value in metrics.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Metric names must be non-empty strings.")
        if not isinstance(value, (int, float)):
            raise TypeError(f"Metric {name!r} must be numeric.")


@dataclass
class ModelUpdate:
    node_id: str
    state_dict: ModelState
    num_samples: int
    base_version: int = 0
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must be a non-empty string.")
        if not self.state_dict:
            raise ValueError("state_dict must not be empty.")
        if self.num_samples < 1:
            raise ValueError("num_samples must be at least 1.")
        if self.base_version < 0:
            raise ValueError("base_version cannot be negative.")
        if not all(
            isinstance(name, str) and isinstance(tensor, torch.Tensor)
            for name, tensor in self.state_dict.items()
        ):
            raise TypeError("state_dict must map strings to tensors.")
        _validate_metrics(self.metrics)


@dataclass
class NodeState:
    node_id: str
    model_state_dict: ModelState
    optimizer_state_dict: dict[str, Any]
    model_version: int = 0
    local_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    random_state: tuple[Any, ...] | None = None

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must be a non-empty string.")
        if self.model_version < 0 or self.local_step < 0:
            raise ValueError("Node counters cannot be negative.")


@dataclass(frozen=True)
class RoundContext:
    round_number: int
    total_rounds: int
    local_epochs: int
    clients_per_round: int
    seed: int

    def __post_init__(self) -> None:
        if self.round_number < 1:
            raise ValueError("round_number must be at least 1.")
        if self.total_rounds < self.round_number:
            raise ValueError("total_rounds cannot be less than round_number.")
        if self.local_epochs < 1 or self.clients_per_round < 1:
            raise ValueError("Round counts must be at least 1.")


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    num_samples: int

    def __post_init__(self) -> None:
        if self.num_samples < 0:
            raise ValueError("num_samples cannot be negative.")
        _validate_metrics(self.metrics)


@dataclass
class RoundResult:
    context: RoundContext
    evaluation: EvaluationResult
    selected_node_ids: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> dict[str, float]:
        return self.evaluation.metrics


@dataclass
class ExperimentResult:
    architecture: str
    rounds: list[RoundResult]
    final_metrics: dict[str, float]
    completed_rounds: int
    checkpoint_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.architecture:
            raise ValueError("architecture must be a non-empty string.")
        if self.completed_rounds < 0:
            raise ValueError("completed_rounds cannot be negative.")
        _validate_metrics(self.final_metrics)

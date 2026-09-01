from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .types import EvaluationResult, ModelState, ModelUpdate, NodeState

OptimizerFactory = Callable[[Iterable[nn.Parameter]], Optimizer]
LossFunction = Callable[[Any, Any], torch.Tensor]
MetricFunction = Callable[[Any, Any], float | torch.Tensor]
TrainStep = Callable[["TorchNode", Any], tuple[torch.Tensor, int]]
EvaluationFunction = Callable[
    ["TorchNode", DataLoader],
    EvaluationResult | Mapping[str, float],
]
NodeT = TypeVar("NodeT", bound="Node")


class AggregateFunction(Protocol):
    """Combine model updates and return a complete model state."""

    def __call__(self, updates: Sequence[ModelUpdate]) -> ModelState:
        """Return the model state produced from the supplied updates."""
        ...


class AggregationNotConfiguredError(RuntimeError):
    """Raised when a node without an aggregate function is asked to aggregate."""


def default_optimizer_factory(parameters: Iterable[nn.Parameter]) -> Optimizer:
    """Create the default local optimizer."""
    return torch.optim.SGD(parameters, lr=0.05)


def default_accuracy(outputs: Any, targets: Any) -> float:
    """Compute classification accuracy for the default workflow."""
    predictions = outputs.argmax(dim=1)
    return float((predictions == targets).float().mean().item())


class Node(ABC):
    def __init__(
        self,
        node_id: str,
        model: Any,
        aggregate_fn: AggregateFunction | None = None,
    ) -> None:
        if not node_id:
            raise ValueError("node_id must be a non-empty string.")
        self.node_id = node_id
        self.model = model
        self.aggregate_fn = aggregate_fn
        self.model_version = 0
        self.local_step = 0
        self.metadata: dict[str, Any] = {}

    @abstractmethod
    def train(self, local_epochs: int = 1) -> ModelUpdate:
        """Train the local model and return a model update."""
        raise NotImplementedError

    @abstractmethod
    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelState:
        """Aggregate updates and apply the result to this node's model."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, data_loader: Any = None) -> EvaluationResult:
        """Evaluate the current model."""
        raise NotImplementedError

    @abstractmethod
    def select(
        self,
        candidates: Sequence[NodeT],
        count: int,
    ) -> list[NodeT]:
        """Select nodes for the next operation."""
        raise NotImplementedError

    @abstractmethod
    def state_dict(self) -> NodeState:
        """Return node state for checkpointing."""
        raise NotImplementedError

    @abstractmethod
    def load_state_dict(self, state: NodeState) -> None:
        """Restore node state from a checkpoint."""
        raise NotImplementedError

    @abstractmethod
    def checkpoint(self, path: str | Path) -> Path:
        """Save this node to a standalone checkpoint."""
        raise NotImplementedError


class TorchNode(Node):
    def __init__(
        self,
        node_id: str,
        model: nn.Module,
        aggregate_fn: AggregateFunction | None = None,
        optimizer: Optimizer | None = None,
        optimizer_factory: OptimizerFactory | None = None,
        loss_fn: LossFunction | None = None,
        train_step: TrainStep | None = None,
        evaluation_fn: EvaluationFunction | None = None,
        metrics: Mapping[str, MetricFunction] | None = None,
        max_grad_norm: float | None = None,
        train_loader: DataLoader | None = None,
        eval_loader: DataLoader | None = None,
        device: torch.device | str = "cpu",
        seed: int = 0,
    ) -> None:
        super().__init__(
            node_id=node_id,
            model=model,
            aggregate_fn=aggregate_fn,
        )

        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")
        if optimizer is not None and optimizer_factory is not None:
            raise ValueError("Pass either optimizer or optimizer_factory, not both.")

        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        self.optimizer_factory = optimizer_factory or default_optimizer_factory
        self.optimizer = optimizer or self.optimizer_factory(self.model.parameters())
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        self.train_step_fn = train_step
        self.evaluation_fn = evaluation_fn
        self.metrics = (
            dict(metrics) if metrics is not None else {"accuracy": default_accuracy}
        )
        self.max_grad_norm = max_grad_norm
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self._random = random.Random(seed)

    def train(self, local_epochs: int = 1) -> ModelUpdate:
        """Train the local model and return a typed model update."""
        if self.train_loader is None:
            raise ValueError(f"{self.node_id} has no training data.")
        if local_epochs < 1:
            raise ValueError("local_epochs must be at least 1.")

        self.model.train()
        total_loss = 0.0
        total_samples = 0
        base_version = self.model_version

        for _ in range(local_epochs):
            for batch in self.train_loader:
                self.optimizer.zero_grad(set_to_none=True)
                loss, batch_size = self._run_train_step(batch)
                loss.backward()

                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm,
                    )

                self.optimizer.step()
                total_loss += float(loss.detach().item()) * batch_size
                total_samples += batch_size
                self.local_step += 1

        return ModelUpdate(
            node_id=self.node_id,
            state_dict=self._model_state_to_cpu(),
            num_samples=len(self.train_loader.dataset),  # type: ignore[arg-type]
            base_version=base_version,
            metrics={"train_loss": total_loss / total_samples},
        )

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelState:
        """Run the injected aggregate function and apply its model state."""
        if self.aggregate_fn is None:
            raise AggregationNotConfiguredError(
                f"Node {self.node_id!r} has no aggregate_fn configured."
            )

        aggregated_state = self.aggregate_fn(updates)
        if not aggregated_state:
            raise ValueError("aggregate_fn must return a non-empty model state.")

        self.model.load_state_dict(aggregated_state)
        self.model_version += 1
        return self._model_state_to_cpu()

    def evaluate(self, data_loader: DataLoader | None = None) -> EvaluationResult:
        """Evaluate the current model with an injected or default function."""
        loader = data_loader if data_loader is not None else self.eval_loader
        if loader is None:
            raise ValueError(f"{self.node_id} has no evaluation data.")

        if self.evaluation_fn is not None:
            result = self.evaluation_fn(self, loader)
            if isinstance(result, EvaluationResult):
                return result
            return EvaluationResult(
                metrics={name: float(value) for name, value in result.items()},
                num_samples=len(loader.dataset),  # type: ignore[arg-type]
            )

        self.model.eval()
        metric_totals = {name: 0.0 for name in self.metrics}
        total_loss = 0.0
        total_samples = 0

        with torch.inference_mode():
            for batch in loader:
                inputs, targets = self._split_batch(batch)
                inputs = self._move_to_device(inputs)
                targets = self._move_to_device(targets)
                outputs = self._forward(inputs)
                loss = self.loss_fn(outputs, targets)
                batch_size = self._batch_size(targets)

                total_loss += float(loss.item()) * batch_size
                total_samples += batch_size
                for name, metric in self.metrics.items():
                    value = metric(outputs, targets)
                    if isinstance(value, torch.Tensor):
                        value = value.detach().item()
                    metric_totals[name] += float(value) * batch_size

        values = {"loss": total_loss / total_samples}
        values.update(
            {name: total / total_samples for name, total in metric_totals.items()}
        )
        return EvaluationResult(metrics=values, num_samples=total_samples)

    def select(
        self,
        candidates: Sequence[NodeT],
        count: int,
    ) -> list[NodeT]:
        """Select available nodes with a deterministic local generator."""
        available = [
            candidate
            for candidate in candidates
            if candidate.metadata.get("available", True)
        ]
        if count < 1:
            raise ValueError("count must be at least 1.")
        if count > len(available):
            raise ValueError("count exceeds the number of available nodes.")
        return self._random.sample(available, count)

    def state_dict(self) -> NodeState:
        """Return model, optimizer, counters, and selection state."""
        return NodeState(
            node_id=self.node_id,
            model_state_dict=self._model_state_to_cpu(),
            optimizer_state_dict=self.optimizer.state_dict(),
            model_version=self.model_version,
            local_step=self.local_step,
            metadata=dict(self.metadata),
            random_state=self._random.getstate(),
        )

    def load_state_dict(self, state: NodeState) -> None:
        """Restore model, optimizer, counters, and selection state."""
        if state.node_id != self.node_id:
            raise ValueError(
                f"Checkpoint node {state.node_id!r} does not match {self.node_id!r}."
            )
        self.model.load_state_dict(state.model_state_dict)
        self.optimizer.load_state_dict(state.optimizer_state_dict)
        self.model_version = state.model_version
        self.local_step = state.local_step
        self.metadata = dict(state.metadata)
        if state.random_state is not None:
            self._random.setstate(state.random_state)

    def checkpoint(self, path: str | Path) -> Path:
        """Save this node to a standalone checkpoint."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), checkpoint_path)
        return checkpoint_path

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore this node from a standalone checkpoint."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        if not isinstance(state, NodeState):
            raise TypeError("The checkpoint does not contain a NodeState.")
        self.load_state_dict(state)

    def _run_train_step(self, batch: Any) -> tuple[torch.Tensor, int]:
        if self.train_step_fn is not None:
            return self.train_step_fn(self, batch)

        inputs, targets = self._split_batch(batch)
        inputs = self._move_to_device(inputs)
        targets = self._move_to_device(targets)
        outputs = self._forward(inputs)
        loss = self.loss_fn(outputs, targets)
        return loss, self._batch_size(targets)

    @staticmethod
    def _split_batch(batch: Any) -> tuple[Any, Any]:
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError(
                "The default step expects a two-item (inputs, targets) batch."
            )
        return batch[0], batch[1]

    def _move_to_device(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(self.device, non_blocking=True)
        if isinstance(value, dict):
            return {key: self._move_to_device(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(self._move_to_device(item) for item in value)
        if isinstance(value, list):
            return [self._move_to_device(item) for item in value]
        return value

    def _forward(self, inputs: Any) -> Any:
        if isinstance(inputs, dict):
            return self.model(**inputs)
        if isinstance(inputs, (tuple, list)):
            return self.model(*inputs)
        return self.model(inputs)

    @staticmethod
    def _batch_size(targets: Any) -> int:
        if isinstance(targets, torch.Tensor) and targets.ndim > 0:
            return int(targets.shape[0])
        return len(targets)

    def _model_state_to_cpu(self) -> dict[str, torch.Tensor]:
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.model.state_dict().items()
        }

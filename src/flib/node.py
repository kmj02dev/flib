from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import random
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from .aggregation import fedavg


class Node(ABC):
    def __init__(
        self,
        node_id: str,
        model: Any,
        optimizer: Any = None,
        criterion: Any = None,
        train_loader: Any = None,
        eval_loader: Any = None,
        device: Any = None,
        transport: Any = None,
    ) -> None:
        self.node_id = node_id
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.device = device
        self.transport = transport

        self.model_version = 0
        self.local_step = 0
        self.metadata: dict[str, Any] = {}

    @abstractmethod
    def train(self, local_epochs: int = 1) -> Any:
        """Train the local model and return a model update."""
        raise NotImplementedError

    @abstractmethod
    def aggregate(
        self,
        updates: Sequence[Any],
        weights: Sequence[float] | None = None,
    ) -> Any:
        """Aggregate model updates received from other nodes."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, data_loader: Any = None) -> dict[str, float]:
        """Evaluate the current model and return evaluation metrics."""
        raise NotImplementedError

    @abstractmethod
    def select(self, candidates: Sequence[Node], count: int) -> list[Node]:
        """Select nodes that will participate in the next operation."""
        raise NotImplementedError

    @abstractmethod
    def checkpoint(self, path: Any) -> Any:
        """Save the current model and node state."""
        raise NotImplementedError


class TorchNode(Node):
    def __init__(
        self,
        node_id: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        criterion: nn.Module | None = None,
        train_loader: DataLoader | None = None,
        eval_loader: DataLoader | None = None,
        device: torch.device | str = "cpu",
        transport: Any = None,
        seed: int = 0,
    ) -> None:
        super().__init__(
            node_id=node_id,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=train_loader,
            eval_loader=eval_loader,
            device=torch.device(device),
            transport=transport,
        )
        self.model = self.model.to(self.device)
        self.optimizer = self.optimizer or torch.optim.SGD(
            self.model.parameters(),
            lr=0.05,
        )
        self.criterion = self.criterion or nn.CrossEntropyLoss()
        self._random = random.Random(seed)

    def train(self, local_epochs: int = 1) -> dict[str, Any]:
        """Train the local model and return a model update."""
        if self.train_loader is None:
            raise ValueError(f"{self.node_id} has no training data.")
        if local_epochs < 1:
            raise ValueError("local_epochs must be at least 1.")

        self.model.train()
        total_loss = 0.0
        total_samples = 0
        base_version = self.model_version

        for _ in range(local_epochs):
            for features, labels in self.train_loader:
                features = features.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(features)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
                self.local_step += 1

        return {
            "node_id": self.node_id,
            "state_dict": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.model.state_dict().items()
            },
            "num_samples": len(self.train_loader.dataset),
            "base_version": base_version,
            "metrics": {
                "train_loss": total_loss / total_samples,
            },
        }

    def aggregate(
        self,
        updates: Sequence[dict[str, Any]],
        weights: Sequence[float] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Aggregate client model parameters using FedAvg."""
        return fedavg(updates, weights)

    def evaluate(self, data_loader: DataLoader | None = None) -> dict[str, float]:
        """Evaluate the current model and return loss and accuracy."""
        loader = data_loader if data_loader is not None else self.eval_loader
        if loader is None:
            raise ValueError(f"{self.node_id} has no evaluation data.")

        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.inference_mode():
            for features, labels in loader:
                features = features.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                logits = self.model(features)
                loss = self.criterion(logits, labels)

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (logits.argmax(dim=1) == labels).sum().item()
                total_samples += batch_size

        return {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples,
            "num_samples": float(total_samples),
        }

    def select(self, candidates: Sequence[Node], count: int) -> list[Node]:
        """Select available clients for the next federated round."""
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

    def checkpoint(self, path: str | Path) -> Path:
        """Save the current model and node state."""
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "node_id": self.node_id,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "model_version": self.model_version,
                "local_step": self.local_step,
                "metadata": self.metadata,
            },
            checkpoint_path,
        )
        return checkpoint_path

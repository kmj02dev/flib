from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .architecture import (
    run_centralized_fl,
    run_decentralized_fl,
    run_hierarchical_fl,
)


ArchitectureRunner = Callable[..., dict[str, Any]]
ModelFactory = Callable[[], nn.Module]


class Experiment:
    DEFAULT_RUNNERS: Mapping[str, ArchitectureRunner] = {
        "centralized": run_centralized_fl,
        "decentralized": run_decentralized_fl,
        "hierarchical": run_hierarchical_fl,
    }

    def __init__(
        self,
        model_factory: ModelFactory,
        client_datasets: Sequence[Dataset],
        test_loader: DataLoader,
        num_rounds: int = 3,
        local_epochs: int = 1,
        batch_size: int = 64,
        seed: int = 0,
        device: torch.device | str | None = None,
        checkpoint_dir: str | Path = ".",
        architectures: Sequence[str] = (
            "centralized",
            "decentralized",
            "hierarchical",
        ),
        runners: Mapping[str, ArchitectureRunner] | None = None,
    ) -> None:
        if not client_datasets:
            raise ValueError("At least one client dataset is required.")
        if num_rounds < 1:
            raise ValueError("num_rounds must be at least 1.")
        if local_epochs < 1:
            raise ValueError("local_epochs must be at least 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.model_factory = model_factory
        self.client_datasets = list(client_datasets)
        self.test_loader = test_loader
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device(
            device
            if device is not None
            else "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.architectures = tuple(name.lower() for name in architectures)
        self.runners = dict(self.DEFAULT_RUNNERS)
        if runners is not None:
            self.runners.update(
                {name.lower(): runner for name, runner in runners.items()}
            )

        unknown = [
            name
            for name in self.architectures
            if name not in self.runners
        ]
        if unknown:
            available = ", ".join(sorted(self.runners))
            raise ValueError(
                f"Unknown architectures: {', '.join(unknown)}. "
                f"Available architectures: {available}."
            )

        self.initial_state: dict[str, torch.Tensor] | None = None
        self.results: list[dict[str, Any]] = []

    def run(self) -> list[dict[str, Any]]:
        """Run every configured architecture and collect its results."""
        self._set_seed()
        initial_model = self.model_factory()
        self.initial_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in initial_model.state_dict().items()
        }
        self.results = []

        print("Federated Learning Architecture Experiment")
        print(f"Clients: {len(self.client_datasets)}")
        print(f"Rounds: {self.num_rounds}, local epochs: {self.local_epochs}")
        print(f"Device: {self.device}")

        shared_arguments = {
            "client_datasets": self.client_datasets,
            "test_loader": self.test_loader,
            "model_factory": self.model_factory,
            "initial_state": self.initial_state,
            "device": self.device,
            "num_rounds": self.num_rounds,
            "local_epochs": self.local_epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "checkpoint_dir": self.checkpoint_dir,
        }

        for architecture in self.architectures:
            result = self.runners[architecture](**shared_arguments)
            self.results.append(result)

        return self.results

    def summary(self) -> str:
        """Return a formatted summary of completed experiment results."""
        if not self.results:
            return "No experiment results are available."

        lines = [
            "[Experiment Summary]",
            f"{'Architecture':<16} {'Loss':>10} {'Accuracy':>10}",
            "-" * 38,
        ]

        for result in self.results:
            metrics = result["metrics"]
            lines.append(
                f"{result['architecture']:<16} "
                f"{metrics['loss']:>10.4f} "
                f"{metrics['accuracy']:>10.4f}"
            )

        return "\n".join(lines)

    def checkpoints(self) -> dict[str, Path]:
        """Return checkpoints indexed by architecture name."""
        return {
            result["architecture"]: Path(result["checkpoint"])
            for result in self.results
        }

    def _set_seed(self) -> None:
        """Initialize random generators used by the experiment."""
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

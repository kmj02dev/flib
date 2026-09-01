from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ._version import __version__
from .architecture import Architecture
from .callbacks import Callback
from .config import ExperimentConfig
from .node import TorchNode
from .types import ExperimentResult, RoundContext, RoundResult

ModelFactory = Callable[[], nn.Module]
NodeFactory = Callable[..., TorchNode]


class Experiment:
    def __init__(
        self,
        model_factory: ModelFactory,
        client_datasets: Sequence[Dataset],
        test_loader: DataLoader,
        architecture: Architecture,
        config: ExperimentConfig | None = None,
        callbacks: Sequence[Callback] | None = None,
        node_factory: NodeFactory = TorchNode,
        node_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not client_datasets:
            raise ValueError("At least one client dataset is required.")

        self.model_factory = model_factory
        self.client_datasets = list(client_datasets)
        self.test_loader = test_loader
        self.architecture = architecture
        self.config = config or ExperimentConfig()
        self.callbacks = list(callbacks or [])
        self.node_factory = node_factory
        self.node_kwargs = dict(node_kwargs or {})

        self.nodes: list[TorchNode] = []
        self.evaluator: TorchNode | None = None
        self.current_round = 0
        self.round_results: list[RoundResult] = []
        self.last_checkpoint: Path | None = None
        self._initialized = False

        client_count = self.config.clients_per_round
        if client_count is not None and client_count > len(self.client_datasets):
            raise ValueError("clients_per_round cannot exceed the number of clients.")

    def run(self, max_rounds: int | None = None) -> ExperimentResult:
        """Run configured rounds or a bounded number of additional rounds."""
        if max_rounds is not None and max_rounds < 1:
            raise ValueError("max_rounds must be at least 1.")

        try:
            if not self._initialized:
                self._set_seed()
                self._initialize_runtime()

            self._call_callbacks("on_experiment_start", self)
            target_round = self.config.num_rounds
            if max_rounds is not None:
                target_round = min(
                    target_round,
                    self.current_round + max_rounds,
                )

            for round_number in range(self.current_round + 1, target_round + 1):
                context = RoundContext(
                    round_number=round_number,
                    total_rounds=self.config.num_rounds,
                    local_epochs=self.config.local_epochs,
                    clients_per_round=(
                        self.config.clients_per_round or len(self.client_datasets)
                    ),
                    seed=self.config.seed,
                )
                self._call_callbacks("on_round_start", self, context)
                round_result = self.architecture.run_round(context)
                self.round_results.append(round_result)
                self.current_round = round_number
                self._call_callbacks("on_round_end", self, round_result)

                interval = self.config.checkpoint_interval
                if interval and round_number % interval == 0:
                    self.save_checkpoint(
                        Path(self.config.checkpoint_dir)
                        / f"round-{round_number:04d}.pt"
                    )

            result = self._build_result()
            self._call_callbacks("on_experiment_end", self, result)
            return result
        except Exception as error:
            self._call_callbacks("on_error", self, error)
            raise

    def resume(self) -> ExperimentResult:
        """Continue training from the current or loaded round."""
        if not self._initialized:
            raise RuntimeError("Load a checkpoint before calling resume().")
        return self.run()

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save complete experiment state to a checkpoint."""
        if not self._initialized:
            raise RuntimeError("The experiment has not been initialized.")

        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        cuda_state = None
        if torch.cuda.is_available():
            cuda_state = torch.cuda.get_rng_state_all()

        torch.save(
            {
                "flib_version": __version__,
                "architecture": type(self.architecture).__name__,
                "architecture_state": self.architecture.state_dict(),
                "current_round": self.current_round,
                "round_results": self.round_results,
                "config": self.config.to_dict(),
                "python_random_state": random.getstate(),
                "torch_random_state": torch.get_rng_state(),
                "cuda_random_state": cuda_state,
            },
            checkpoint_path,
        )
        self.last_checkpoint = checkpoint_path
        return checkpoint_path

    def load_checkpoint(self, path: str | Path) -> Experiment:
        """Restore an experiment from a checkpoint."""
        checkpoint_path = Path(path)
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        expected_architecture = type(self.architecture).__name__
        if payload["architecture"] != expected_architecture:
            raise ValueError(
                f"Checkpoint architecture {payload['architecture']!r} does not "
                f"match {expected_architecture!r}."
            )

        self.config = ExperimentConfig.from_dict(payload["config"])
        if (
            self.config.clients_per_round is not None
            and self.config.clients_per_round > len(self.client_datasets)
        ):
            raise ValueError("Checkpoint clients_per_round exceeds available clients.")

        self._set_seed()
        self._initialize_runtime(force=True)
        self.architecture.load_state_dict(payload["architecture_state"])
        self.current_round = int(payload["current_round"])
        self.round_results = list(payload["round_results"])
        self.last_checkpoint = checkpoint_path

        random.setstate(payload["python_random_state"])
        torch.set_rng_state(payload["torch_random_state"])
        cuda_state = payload.get("cuda_random_state")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_state)
        return self

    def _initialize_runtime(self, force: bool = False) -> None:
        if self._initialized and not force:
            return

        device = torch.device(self.config.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        initial_model = self.model_factory()
        initial_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in initial_model.state_dict().items()
        }
        self.nodes = []

        for index, dataset in enumerate(self.client_datasets, start=1):
            model = self.model_factory()
            model.load_state_dict(initial_state)
            generator = torch.Generator().manual_seed(self.config.seed + index)
            train_loader = DataLoader(
                dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=device.type == "cuda",
                generator=generator,
            )
            self.nodes.append(
                self.node_factory(
                    node_id=f"client-{index}",
                    model=model,
                    train_loader=train_loader,
                    device=device,
                    seed=self.config.seed + index,
                    **self.node_kwargs,
                )
            )

        evaluator_model = self.model_factory()
        evaluator_model.load_state_dict(initial_state)
        self.evaluator = self.node_factory(
            node_id="evaluator",
            model=evaluator_model,
            eval_loader=self.test_loader,
            device=device,
            seed=self.config.seed,
            **self.node_kwargs,
        )
        self.architecture.initialize(
            self.nodes,
            self.evaluator,
            self.config,
        )
        self._initialized = True

    def _build_result(self) -> ExperimentResult:
        final_metrics = (
            dict(self.round_results[-1].metrics) if self.round_results else {}
        )
        return ExperimentResult(
            architecture=self.architecture.name,
            rounds=list(self.round_results),
            final_metrics=final_metrics,
            completed_rounds=self.current_round,
            checkpoint_path=self.last_checkpoint,
        )

    def _set_seed(self) -> None:
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

    def _call_callbacks(self, method: str, *args: Any) -> None:
        for callback in self.callbacks:
            getattr(callback, method)(*args)

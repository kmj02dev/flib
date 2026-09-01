from __future__ import annotations

from typing import TYPE_CHECKING

from .types import ExperimentResult, RoundContext, RoundResult

if TYPE_CHECKING:
    from .experiment import Experiment


class Callback:
    def on_experiment_start(self, experiment: Experiment) -> None:
        """Handle experiment initialization."""

    def on_round_start(
        self,
        experiment: Experiment,
        context: RoundContext,
    ) -> None:
        """Handle the beginning of a round."""

    def on_round_end(
        self,
        experiment: Experiment,
        result: RoundResult,
    ) -> None:
        """Handle the completion of a round."""

    def on_experiment_end(
        self,
        experiment: Experiment,
        result: ExperimentResult,
    ) -> None:
        """Handle experiment completion."""

    def on_error(self, experiment: Experiment, error: Exception) -> None:
        """Handle an experiment error."""


class ConsoleLogger(Callback):
    def on_experiment_start(self, experiment: Experiment) -> None:
        """Print the experiment configuration."""
        print(f"Architecture: {experiment.architecture.name}")
        print(f"Clients: {len(experiment.client_datasets)}")
        print(
            f"Rounds: {experiment.config.num_rounds}, "
            f"local epochs: {experiment.config.local_epochs}"
        )
        print(f"Device: {experiment.config.device}")

    def on_round_start(
        self,
        experiment: Experiment,
        context: RoundContext,
    ) -> None:
        """Print the current round number."""
        print(
            f"Round {context.round_number:02d}/{context.total_rounds:02d}",
            end="",
        )

    def on_round_end(
        self,
        experiment: Experiment,
        result: RoundResult,
    ) -> None:
        """Print round metrics."""
        metrics = " | ".join(
            f"{name}={value:.4f}" for name, value in result.metrics.items()
        )
        print(f" | {metrics}")

    def on_experiment_end(
        self,
        experiment: Experiment,
        result: ExperimentResult,
    ) -> None:
        """Print final metrics."""
        metrics = ", ".join(
            f"{name}={value:.4f}" for name, value in result.final_metrics.items()
        )
        print(f"Completed {result.completed_rounds} rounds: {metrics}")

    def on_error(self, experiment: Experiment, error: Exception) -> None:
        """Print an experiment error."""
        print(f"Experiment failed: {error}")

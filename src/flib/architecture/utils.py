from __future__ import annotations

from collections.abc import Sequence

from torch import nn

from ..node import Node
from ..types import EvaluationResult, ModelState, ModelUpdate


def clone_model_state(model: nn.Module) -> ModelState:
    """Copy a model state to CPU memory."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def apply_model_state(node: Node, state: ModelState, version: int) -> None:
    """Apply a model snapshot and its version to a node."""
    node.model.load_state_dict(state)
    node.model_version = version


def clone_update(update: ModelUpdate) -> ModelUpdate:
    """Create an independent update snapshot for one aggregation call."""
    return ModelUpdate(
        node_id=update.node_id,
        state_dict={
            name: tensor.detach().cpu().clone()
            for name, tensor in update.state_dict.items()
        },
        num_samples=update.num_samples,
        base_version=update.base_version,
        metrics=dict(update.metrics),
    )


def average_evaluations(results: Sequence[EvaluationResult]) -> EvaluationResult:
    """Compute a sample-weighted mean of scalar evaluation metrics."""
    if not results:
        raise ValueError("At least one evaluation result is required.")

    metric_names = set(results[0].metrics)
    if any(set(result.metrics) != metric_names for result in results[1:]):
        raise ValueError("All evaluation results must contain the same metrics.")

    total_samples = sum(result.num_samples for result in results)
    if total_samples == 0:
        return EvaluationResult(
            metrics={name: 0.0 for name in metric_names},
            num_samples=0,
        )

    metrics = {
        name: sum(
            result.metrics[name] * result.num_samples for result in results
        )
        / total_samples
        for name in metric_names
    }
    return EvaluationResult(metrics=metrics, num_samples=total_samples)


def consensus_distance(nodes: Sequence[Node]) -> float:
    """Compute the RMS pairwise distance between node model states."""
    if len(nodes) < 2:
        return 0.0

    states = [clone_model_state(node.model) for node in nodes]
    squared_error = 0.0
    value_count = 0

    for first_index, first_state in enumerate(states[:-1]):
        for second_state in states[first_index + 1 :]:
            for name, first_tensor in first_state.items():
                if not first_tensor.is_floating_point():
                    continue
                difference = first_tensor - second_state[name]
                squared_error += difference.square().sum().item()
                value_count += difference.numel()

    return (squared_error / value_count) ** 0.5 if value_count else 0.0


def validate_model_compatibility(nodes: Sequence[Node]) -> None:
    """Validate that all nodes expose compatible model states."""
    reference = nodes[0].model.state_dict()
    for node in nodes[1:]:
        state = node.model.state_dict()
        if set(state) != set(reference):
            raise ValueError("All architecture nodes must use compatible models.")
        for name, tensor in state.items():
            expected = reference[name]
            if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
                raise ValueError(
                    "All architecture nodes must use compatible models."
                )

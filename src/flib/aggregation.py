from typing import Any, Sequence

import torch


def fedavg(
    updates: Sequence[dict[str, Any]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Aggregate model states with sample-weighted federated averaging."""
    if not updates:
        raise ValueError("At least one update is required.")

    if weights is None:
        weights = [float(update["num_samples"]) for update in updates]
    if len(weights) != len(updates):
        raise ValueError("weights and updates must have the same length.")

    total_weight = float(sum(weights))
    if total_weight <= 0:
        raise ValueError("The sum of weights must be positive.")

    coefficients = [weight / total_weight for weight in weights]
    state_names = updates[0]["state_dict"].keys()
    aggregated_state: dict[str, torch.Tensor] = {}

    for name in state_names:
        reference = updates[0]["state_dict"][name]

        if reference.is_floating_point() or reference.is_complex():
            accumulator = torch.zeros_like(reference)
            for coefficient, update in zip(coefficients, updates):
                accumulator.add_(
                    update["state_dict"][name],
                    alpha=coefficient,
                )
            aggregated_state[name] = accumulator
        else:
            largest = max(range(len(weights)), key=weights.__getitem__)
            aggregated_state[name] = (
                updates[largest]["state_dict"][name].clone()
            )

    return aggregated_state

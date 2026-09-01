from __future__ import annotations

from collections.abc import Sequence

from ..types import ModelUpdate


def validate_updates(updates: Sequence[ModelUpdate]) -> None:
    """Validate non-empty updates with compatible model state tensors."""
    if not updates:
        raise ValueError("At least one model update is required.")

    reference = updates[0].state_dict
    reference_names = set(reference)
    for update in updates[1:]:
        if set(update.state_dict) != reference_names:
            raise ValueError("All updates must contain the same parameters.")

        for name, tensor in update.state_dict.items():
            expected = reference[name]
            if tensor.shape != expected.shape:
                raise ValueError(f"Parameter {name!r} has an incompatible shape.")
            if tensor.dtype != expected.dtype:
                raise ValueError(f"Parameter {name!r} has an incompatible dtype.")

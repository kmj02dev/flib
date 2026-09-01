from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    num_rounds: int = 1
    local_epochs: int = 1
    batch_size: int = 32
    seed: int = 0
    device: str = "cpu"
    clients_per_round: int | None = None
    checkpoint_dir: Path | str = Path("checkpoints")
    checkpoint_interval: int = 0

    def __post_init__(self) -> None:
        if self.num_rounds < 1:
            raise ValueError("num_rounds must be at least 1.")
        if self.local_epochs < 1:
            raise ValueError("local_epochs must be at least 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.clients_per_round is not None and self.clients_per_round < 1:
            raise ValueError("clients_per_round must be at least 1.")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval cannot be negative.")
        if not self.device:
            raise ValueError("device must be a non-empty string.")

        object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable configuration dictionary."""
        values = asdict(self)
        values["checkpoint_dir"] = str(self.checkpoint_dir)
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExperimentConfig:
        """Create a configuration from a checkpoint dictionary."""
        return cls(**values)

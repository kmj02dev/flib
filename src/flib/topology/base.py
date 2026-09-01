from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence


class Topology(ABC):
    @abstractmethod
    def neighbors(
        self,
        node_id: str,
        node_ids: Sequence[str],
    ) -> tuple[str, ...]:
        """Return direct neighbors for a node."""
        raise NotImplementedError

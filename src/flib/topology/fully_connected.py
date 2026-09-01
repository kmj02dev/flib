from __future__ import annotations

from collections.abc import Sequence

from .base import Topology


class FullyConnected(Topology):
    def neighbors(
        self,
        node_id: str,
        node_ids: Sequence[str],
    ) -> tuple[str, ...]:
        """Return every other node in the network."""
        if node_id not in node_ids:
            raise ValueError(f"Unknown node_id: {node_id}.")
        return tuple(candidate for candidate in node_ids if candidate != node_id)

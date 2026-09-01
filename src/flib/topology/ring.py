from __future__ import annotations

from collections.abc import Sequence

from .base import Topology


class Ring(Topology):
    def neighbors(
        self,
        node_id: str,
        node_ids: Sequence[str],
    ) -> tuple[str, ...]:
        """Return the previous and next node in a ring."""
        ordered = list(node_ids)
        if node_id not in ordered:
            raise ValueError(f"Unknown node_id: {node_id}.")
        if len(ordered) <= 1:
            return ()

        index = ordered.index(node_id)
        neighbors = {
            ordered[(index - 1) % len(ordered)],
            ordered[(index + 1) % len(ordered)],
        }
        neighbors.discard(node_id)
        return tuple(candidate for candidate in ordered if candidate in neighbors)

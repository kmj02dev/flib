from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import Dataset, Subset, TensorDataset, random_split


def take_random_subset(
    dataset: Dataset,
    sample_count: int | None,
    seed: int,
) -> Dataset:
    """Take a deterministic random subset for a faster experiment."""
    if sample_count is None or sample_count >= len(dataset):  # type: ignore[arg-type]
        return dataset

    generator = torch.Generator().manual_seed(seed)
    dataset_size = len(dataset)  # type: ignore[arg-type]
    indices = torch.randperm(dataset_size, generator=generator)[:sample_count]
    return Subset(dataset, indices.tolist())


def partition_iid(
    dataset: Dataset,
    num_clients: int,
    seed: int,
) -> list[Subset]:
    """Randomly split a dataset into equally sized IID client partitions."""
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1.")
    if num_clients > len(dataset):  # type: ignore[arg-type]
        raise ValueError("num_clients cannot exceed the dataset size.")

    dataset_size = len(dataset)  # type: ignore[arg-type]
    base_size, remainder = divmod(dataset_size, num_clients)
    partition_sizes = [
        base_size + (1 if index < remainder else 0) for index in range(num_clients)
    ]
    generator = torch.Generator().manual_seed(seed)
    return list(random_split(dataset, partition_sizes, generator=generator))


def partition_dirichlet(
    dataset: Dataset,
    num_clients: int,
    alpha: float,
    seed: int,
    labels: Sequence[Any] | torch.Tensor | None = None,
    min_size: int = 1,
    max_attempts: int = 100,
) -> list[Subset]:
    """Create label-skewed partitions with class-wise Dirichlet sampling."""
    dataset_size = _validate_partition_request(dataset, num_clients)
    if alpha <= 0:
        raise ValueError("alpha must be positive.")
    if min_size < 1:
        raise ValueError("min_size must be at least 1.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    if min_size * num_clients > dataset_size:
        raise ValueError("The dataset is too small for the requested min_size.")

    label_tensor = _resolve_labels(dataset, labels)
    classes = torch.unique(label_tensor, sorted=True)

    for attempt in range(max_attempts):
        attempt_seed = seed + attempt
        torch_generator = torch.Generator().manual_seed(attempt_seed)
        random_generator = random.Random(attempt_seed)
        client_indices: list[list[int]] = [[] for _ in range(num_clients)]

        for label in classes:
            class_indices = torch.where(label_tensor == label)[0]
            permutation = torch.randperm(
                len(class_indices),
                generator=torch_generator,
            )
            class_indices = class_indices[permutation]
            proportions = _sample_dirichlet(
                alpha,
                num_clients,
                random_generator,
            )
            counts = _proportions_to_counts(
                proportions,
                len(class_indices),
            )

            offset = 0
            for client_index, count in enumerate(counts):
                selected = class_indices[offset : offset + count]
                client_indices[client_index].extend(selected.tolist())
                offset += count

        if min(len(indices) for indices in client_indices) < min_size:
            continue

        return _build_subsets(dataset, client_indices, torch_generator)

    raise RuntimeError(
        "Unable to satisfy min_size. Increase alpha or max_attempts, "
        "or reduce min_size."
    )


def partition_shards(
    dataset: Dataset,
    num_clients: int,
    shards_per_client: int,
    seed: int,
    labels: Sequence[Any] | torch.Tensor | None = None,
) -> list[Subset]:
    """Create label-skewed partitions from sorted contiguous label shards."""
    dataset_size = _validate_partition_request(dataset, num_clients)
    if shards_per_client < 1:
        raise ValueError("shards_per_client must be at least 1.")

    total_shards = num_clients * shards_per_client
    if total_shards > dataset_size:
        raise ValueError("The number of shards cannot exceed the dataset size.")

    label_tensor = _resolve_labels(dataset, labels)
    sorted_indices = torch.argsort(label_tensor, stable=True)
    shards = list(torch.tensor_split(sorted_indices, total_shards))
    generator = torch.Generator().manual_seed(seed)
    shard_order = torch.randperm(total_shards, generator=generator).tolist()
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for client_index in range(num_clients):
        start = client_index * shards_per_client
        assigned_shards = shard_order[start : start + shards_per_client]
        for shard_index in assigned_shards:
            client_indices[client_index].extend(shards[shard_index].tolist())

    return _build_subsets(dataset, client_indices, generator)


def _validate_partition_request(dataset: Dataset, num_clients: int) -> int:
    dataset_size = len(dataset)  # type: ignore[arg-type]
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1.")
    if num_clients > dataset_size:
        raise ValueError("num_clients cannot exceed the dataset size.")
    return dataset_size


def _resolve_labels(
    dataset: Dataset,
    labels: Sequence[Any] | torch.Tensor | None,
) -> torch.Tensor:
    if labels is not None:
        resolved = torch.as_tensor(labels)
    elif isinstance(dataset, Subset):
        parent_labels = _resolve_labels(dataset.dataset, None)
        resolved = parent_labels[torch.as_tensor(dataset.indices)]
    elif isinstance(dataset, TensorDataset) and len(dataset.tensors) >= 2:
        resolved = torch.as_tensor(dataset.tensors[1])
    elif hasattr(dataset, "targets"):
        resolved = torch.as_tensor(dataset.targets)
    elif hasattr(dataset, "labels"):
        resolved = torch.as_tensor(dataset.labels)
    else:
        raise ValueError(
            "Labels could not be inferred. Pass labels explicitly or expose "
            "a targets or labels attribute on the dataset."
        )

    dataset_size = len(dataset)  # type: ignore[arg-type]
    if resolved.ndim != 1:
        resolved = resolved.reshape(-1)
    if len(resolved) != dataset_size:
        raise ValueError("The number of labels must match the dataset size.")
    return resolved


def _sample_dirichlet(
    alpha: float,
    size: int,
    generator: random.Random,
) -> list[float]:
    samples = [generator.gammavariate(alpha, 1.0) for _ in range(size)]
    total = sum(samples)
    return [sample / total for sample in samples]


def _proportions_to_counts(
    proportions: Sequence[float],
    total: int,
) -> list[int]:
    raw_counts = [proportion * total for proportion in proportions]
    counts = [int(value) for value in raw_counts]
    remainder = total - sum(counts)
    order = sorted(
        range(len(proportions)),
        key=lambda index: raw_counts[index] - counts[index],
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1
    return counts


def _build_subsets(
    dataset: Dataset,
    client_indices: Sequence[Sequence[int]],
    generator: torch.Generator,
) -> list[Subset]:
    partitions = []
    for indices in client_indices:
        values = torch.as_tensor(indices, dtype=torch.long)
        permutation = torch.randperm(len(values), generator=generator)
        partitions.append(Subset(dataset, values[permutation].tolist()))
    return partitions

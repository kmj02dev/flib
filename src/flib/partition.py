import torch
from torch.utils.data import Dataset, Subset, random_split


def take_random_subset(
    dataset: Dataset,
    sample_count: int | None,
    seed: int,
) -> Dataset:
    """Take a deterministic random subset for a faster experiment."""
    if sample_count is None or sample_count >= len(dataset):
        return dataset

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:sample_count]
    return Subset(dataset, indices.tolist())


def partition_iid(
    dataset: Dataset,
    num_clients: int,
    seed: int,
) -> list[Subset]:
    """Randomly split a dataset into equally sized IID client partitions."""
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1.")
    if num_clients > len(dataset):
        raise ValueError("num_clients cannot exceed the dataset size.")

    base_size, remainder = divmod(len(dataset), num_clients)
    partition_sizes = [
        base_size + (1 if index < remainder else 0)
        for index in range(num_clients)
    ]
    generator = torch.Generator().manual_seed(seed)
    return list(random_split(dataset, partition_sizes, generator=generator))

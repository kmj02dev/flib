import torch
from torch.utils.data import TensorDataset

from flib import (
    FullyConnected,
    Ring,
    partition_dirichlet,
    partition_iid,
    partition_shards,
)


def test_iid_partition_has_no_duplicates_or_missing_samples():
    dataset = TensorDataset(torch.arange(23))

    partitions = partition_iid(dataset, num_clients=5, seed=42)
    indices = [index for partition in partitions for index in partition.indices]

    assert sorted(indices) == list(range(len(dataset)))
    assert len(indices) == len(set(indices))


def test_dirichlet_partition_is_reproducible_and_label_skewed():
    labels = torch.arange(4).repeat_interleave(50)
    dataset = TensorDataset(torch.arange(len(labels)), labels)

    first = partition_dirichlet(
        dataset,
        num_clients=4,
        alpha=0.1,
        seed=19,
        min_size=10,
    )
    second = partition_dirichlet(
        dataset,
        num_clients=4,
        alpha=0.1,
        seed=19,
        min_size=10,
    )
    indices = [index for partition in first for index in partition.indices]

    assert [partition.indices for partition in first] == [
        partition.indices for partition in second
    ]
    assert sorted(indices) == list(range(len(dataset)))
    assert len(indices) == len(set(indices))
    assert any(
        torch.bincount(labels[partition.indices], minlength=4).max().item()
        / len(partition)
        >= 0.5
        for partition in first
    )


def test_shard_partition_assigns_complete_label_shards():
    labels = torch.arange(4).repeat_interleave(20)
    dataset = TensorDataset(torch.arange(len(labels)), labels)

    partitions = partition_shards(
        dataset,
        num_clients=4,
        shards_per_client=1,
        seed=23,
    )
    indices = [index for partition in partitions for index in partition.indices]

    assert sorted(indices) == list(range(len(dataset)))
    assert all(
        torch.unique(labels[partition.indices]).numel() == 1 for partition in partitions
    )


def test_ring_topology_returns_adjacent_neighbors():
    topology = Ring()
    nodes = ["a", "b", "c", "d"]

    assert topology.neighbors("a", nodes) == ("b", "d")
    assert topology.neighbors("c", nodes) == ("b", "d")


def test_fully_connected_topology_returns_every_other_node():
    topology = FullyConnected()

    assert topology.neighbors("b", ["a", "b", "c"]) == ("a", "c")

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from flib import (
    Centralized,
    Decentralized,
    Experiment,
    ExperimentConfig,
    FedAvg,
    FullyConnected,
    Hierarchical,
    Median,
    ModelState,
    ModelUpdate,
    TorchNode,
    TrimmedMean,
)


class RecordingAggregate:
    def __init__(
        self,
        name: str,
        strategy: Callable[[Sequence[ModelUpdate]], ModelState],
        events: list[tuple[str, tuple[str, ...]]],
    ) -> None:
        self.name = name
        self.strategy = strategy
        self.events = events
        self.seen_updates: list[tuple[ModelUpdate, ...]] = []

    def __call__(self, updates: Sequence[ModelUpdate]) -> ModelState:
        snapshots = tuple(updates)
        self.seen_updates.append(snapshots)
        self.events.append(
            (self.name, tuple(update.node_id for update in snapshots))
        )
        return self.strategy(snapshots)


def make_node(
    node_id: str,
    model_factory,
    aggregate_fn=None,
) -> TorchNode:
    return TorchNode(
        node_id=node_id,
        model=model_factory(),
        aggregate_fn=aggregate_fn,
        seed=7,
    )


def make_experiment(
    architecture,
    client_datasets: Sequence[Dataset],
    test_loader: DataLoader,
    num_rounds: int = 1,
    clients_per_round: int | None = None,
) -> Experiment:
    return Experiment(
        architecture=architecture,
        client_datasets=client_datasets,
        test_loader=test_loader,
        config=ExperimentConfig(
            num_rounds=num_rounds,
            local_epochs=1,
            batch_size=4,
            seed=7,
            device="cpu",
            clients_per_round=clients_per_round,
        ),
    )


def test_centralized_uses_coordinator_aggregate(model_factory, synthetic_data):
    client_datasets, test_loader = synthetic_data
    events: list[tuple[str, tuple[str, ...]]] = []
    aggregate = RecordingAggregate("server", FedAvg().aggregate, events)
    coordinator = make_node("server", model_factory, aggregate)
    clients = [
        make_node(f"client-{index}", model_factory)
        for index in range(len(client_datasets))
    ]
    architecture = Centralized(coordinator=coordinator, clients=clients)
    experiment = make_experiment(architecture, client_datasets, test_loader)

    result = experiment.run()

    assert len(aggregate.seen_updates) == 1
    assert events == [("server", ("client-0", "client-1", "client-2"))]
    assert result.completed_rounds == 1
    coordinator_state = coordinator.model.state_dict()
    assert all(
        torch.equal(client.model.state_dict()[name], coordinator_state[name])
        for client in clients
        for name in coordinator_state
    )


def test_architecture_does_not_own_an_aggregator(model_factory):
    coordinator = make_node(
        "server",
        model_factory,
        FedAvg().aggregate,
    )
    client = make_node("client", model_factory)

    architecture = Centralized(coordinator=coordinator, clients=[client])

    assert not hasattr(architecture, "aggregator")
    assert architecture.coordinator.aggregate_fn is not None


def test_decentralized_nodes_use_independent_aggregate_functions(
    model_factory,
    synthetic_data,
):
    client_datasets, test_loader = synthetic_data
    client_datasets = client_datasets[:2]
    events: list[tuple[str, tuple[str, ...]]] = []

    def constant_aggregate(updates: Sequence[ModelUpdate]) -> ModelState:
        return {
            name: (
                torch.full_like(tensor, 999.0)
                if tensor.is_floating_point()
                else tensor.clone()
            )
            for name, tensor in updates[0].state_dict.items()
        }

    first_aggregate = RecordingAggregate("first", constant_aggregate, events)
    second_aggregate = RecordingAggregate("second", FedAvg().aggregate, events)
    nodes = [
        make_node("first", model_factory, first_aggregate),
        make_node("second", model_factory, second_aggregate),
    ]
    architecture = Decentralized(nodes=nodes, topology=FullyConnected())
    experiment = make_experiment(architecture, client_datasets, test_loader)

    experiment.run()

    assert [event[0] for event in events] == ["first", "second"]
    assert len(first_aggregate.seen_updates) == 1
    assert len(second_aggregate.seen_updates) == 1
    assert all(
        not torch.any(tensor == 999.0)
        for update in second_aggregate.seen_updates[0]
        for tensor in update.state_dict.values()
        if tensor.is_floating_point()
    )


def test_hierarchical_uses_edge_and_cloud_aggregate_functions(
    model_factory,
    synthetic_data,
):
    client_datasets, test_loader = synthetic_data
    events: list[tuple[str, tuple[str, ...]]] = []
    cloud_aggregate = RecordingAggregate("cloud", FedAvg().aggregate, events)
    edge_a_aggregate = RecordingAggregate("edge-a", Median().aggregate, events)
    edge_b_aggregate = RecordingAggregate(
        "edge-b",
        TrimmedMean(trim_ratio=0.0).aggregate,
        events,
    )
    cloud = make_node("cloud", model_factory, cloud_aggregate)
    edge_a = make_node("edge-a", model_factory, edge_a_aggregate)
    edge_b = make_node("edge-b", model_factory, edge_b_aggregate)
    clients = [
        make_node(f"client-{index}", model_factory)
        for index in range(len(client_datasets))
    ]
    architecture = Hierarchical(
        cloud=cloud,
        groups={
            edge_a: clients[:2],
            edge_b: clients[2:],
        },
    )
    experiment = make_experiment(architecture, client_datasets, test_loader)

    result = experiment.run()

    assert events == [
        ("edge-a", ("client-0", "client-1")),
        ("edge-b", ("client-2",)),
        ("cloud", ("edge-a", "edge-b")),
    ]
    assert edge_a.model_version == 1
    assert edge_b.model_version == 1
    assert cloud.model_version == 1
    assert result.rounds[0].metadata["groups"] == ("edge-a", "edge-b")

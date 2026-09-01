from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .node import TorchNode


ModelFactory = Callable[[], nn.Module]


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a model state to CPU memory."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def create_node(
    node_id: str,
    model_factory: ModelFactory,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    train_loader: DataLoader | None = None,
    eval_loader: DataLoader | None = None,
) -> TorchNode:
    """Create a node with a fresh model and a shared initial state."""
    model = model_factory()
    model.load_state_dict(initial_state)
    return TorchNode(
        node_id=node_id,
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        device=device,
        seed=seed,
    )


def create_client_nodes(
    client_datasets: Sequence[Dataset],
    model_factory: ModelFactory,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    seed: int,
) -> list[TorchNode]:
    """Create clients with reproducible loaders for one experiment."""
    clients = []
    for index, client_dataset in enumerate(client_datasets, start=1):
        loader_generator = torch.Generator().manual_seed(seed + index)
        train_loader = DataLoader(
            client_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=loader_generator,
        )
        clients.append(
            create_node(
                node_id=f"client-{index}",
                model_factory=model_factory,
                initial_state=initial_state,
                device=device,
                seed=seed + index,
                train_loader=train_loader,
            )
        )
    return clients


def state_as_update(node: TorchNode, num_samples: int) -> dict[str, Any]:
    """Represent the current node model as a weighted update."""
    return {
        "node_id": node.node_id,
        "state_dict": clone_state(node.model),
        "num_samples": num_samples,
        "base_version": node.model_version,
        "metrics": {},
    }


def average_node_states(
    nodes: Sequence[TorchNode],
    evaluator: TorchNode,
) -> dict[str, torch.Tensor]:
    """Average node models for experiment-only decentralized evaluation."""
    updates = [
        state_as_update(node, len(node.train_loader.dataset))
        for node in nodes
    ]
    return evaluator.aggregate(updates)


def consensus_distance(
    nodes: Sequence[TorchNode],
    mean_state: dict[str, torch.Tensor],
) -> float:
    """Compute the root mean square distance from the network mean model."""
    squared_error = 0.0
    value_count = 0

    for node in nodes:
        node_state = clone_state(node.model)
        for name, mean_tensor in mean_state.items():
            if not mean_tensor.is_floating_point():
                continue
            difference = node_state[name] - mean_tensor
            squared_error += difference.square().sum().item()
            value_count += difference.numel()

    return (squared_error / value_count) ** 0.5


def run_centralized_fl(
    client_datasets: Sequence[Dataset],
    test_loader: DataLoader,
    model_factory: ModelFactory,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    seed: int,
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Run centralized federated learning with a single coordinator."""
    clients = create_client_nodes(
        client_datasets,
        model_factory,
        initial_state,
        device,
        batch_size,
        seed,
    )
    coordinator = create_node(
        "central-coordinator",
        model_factory,
        initial_state,
        device,
        seed,
        eval_loader=test_loader,
    )
    history = []

    print("\n[Centralized FL]")
    for current_round in range(1, num_rounds + 1):
        selected_clients = coordinator.select(clients, len(clients))
        global_state = clone_state(coordinator.model)

        for client in selected_clients:
            client.model.load_state_dict(global_state)
            client.model_version = coordinator.model_version

        updates = [
            client.train(local_epochs=local_epochs)
            for client in selected_clients
        ]
        aggregated_state = coordinator.aggregate(updates)
        coordinator.model.load_state_dict(aggregated_state)
        coordinator.model_version += 1

        metrics = coordinator.evaluate()
        history.append(metrics)
        print(
            f"Round {current_round:02d} | "
            f"loss={metrics['loss']:.4f} | "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    checkpoint = coordinator.checkpoint(
        Path(checkpoint_dir) / "centralized_mnist_cnn.pt"
    )
    return {
        "architecture": "Centralized",
        "metrics": history[-1],
        "history": history,
        "checkpoint": checkpoint,
    }


def run_decentralized_fl(
    client_datasets: Sequence[Dataset],
    test_loader: DataLoader,
    model_factory: ModelFactory,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    seed: int,
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Run synchronous peer-to-peer FL over a ring topology."""
    nodes = create_client_nodes(
        client_datasets,
        model_factory,
        initial_state,
        device,
        batch_size,
        seed,
    )
    evaluator = create_node(
        "decentralized-evaluator",
        model_factory,
        initial_state,
        device,
        seed,
        eval_loader=test_loader,
    )
    history = []

    print("\n[Decentralized FL: Ring Gossip]")
    for current_round in range(1, num_rounds + 1):
        updates = {
            node.node_id: node.train(local_epochs=local_epochs)
            for node in nodes
        }
        next_states = {}

        for index, node in enumerate(nodes):
            neighbor_indices = {
                (index - 1) % len(nodes),
                index,
                (index + 1) % len(nodes),
            }
            neighbor_updates = [
                updates[nodes[neighbor_index].node_id]
                for neighbor_index in sorted(neighbor_indices)
            ]
            next_states[node.node_id] = node.aggregate(neighbor_updates)

        for node in nodes:
            node.model.load_state_dict(next_states[node.node_id])
            node.model_version += 1

        mean_state = average_node_states(nodes, evaluator)
        evaluator.model.load_state_dict(mean_state)
        evaluator.model_version = current_round
        metrics = evaluator.evaluate()
        distance = consensus_distance(nodes, mean_state)
        metrics["consensus_distance"] = distance
        history.append(metrics)

        print(
            f"Round {current_round:02d} | "
            f"loss={metrics['loss']:.4f} | "
            f"accuracy={metrics['accuracy']:.4f} | "
            f"consensus={distance:.6f}"
        )

    checkpoint = evaluator.checkpoint(
        Path(checkpoint_dir) / "decentralized_mnist_cnn.pt"
    )
    return {
        "architecture": "Decentralized",
        "metrics": history[-1],
        "history": history,
        "checkpoint": checkpoint,
    }


def run_hierarchical_fl(
    client_datasets: Sequence[Dataset],
    test_loader: DataLoader,
    model_factory: ModelFactory,
    initial_state: dict[str, torch.Tensor],
    device: torch.device,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    seed: int,
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Run two-level hierarchical FL with edge and cloud aggregation."""
    clients = create_client_nodes(
        client_datasets,
        model_factory,
        initial_state,
        device,
        batch_size,
        seed,
    )
    split_index = (len(clients) + 1) // 2
    client_groups = [clients[:split_index], clients[split_index:]]
    edge_nodes = [
        create_node(
            f"edge-{index}",
            model_factory,
            initial_state,
            device,
            seed + 100 + index,
        )
        for index in range(1, len(client_groups) + 1)
    ]
    cloud = create_node(
        "cloud-coordinator",
        model_factory,
        initial_state,
        device,
        seed,
        eval_loader=test_loader,
    )
    history = []

    print("\n[Hierarchical FL: Clients -> Edge -> Cloud]")
    for current_round in range(1, num_rounds + 1):
        cloud_state = clone_state(cloud.model)
        edge_updates = []

        for edge, group in zip(edge_nodes, client_groups):
            edge.model.load_state_dict(cloud_state)
            edge.model_version = cloud.model_version
            edge_state = clone_state(edge.model)

            for client in group:
                client.model.load_state_dict(edge_state)
                client.model_version = edge.model_version

            client_updates = [
                client.train(local_epochs=local_epochs)
                for client in group
            ]
            aggregated_edge_state = edge.aggregate(client_updates)
            edge.model.load_state_dict(aggregated_edge_state)
            edge.model_version += 1

            group_samples = sum(
                len(client.train_loader.dataset)
                for client in group
            )
            edge_updates.append(state_as_update(edge, group_samples))

        aggregated_cloud_state = cloud.aggregate(edge_updates)
        cloud.model.load_state_dict(aggregated_cloud_state)
        cloud.model_version += 1

        metrics = cloud.evaluate()
        history.append(metrics)
        print(
            f"Round {current_round:02d} | "
            f"loss={metrics['loss']:.4f} | "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    checkpoint = cloud.checkpoint(
        Path(checkpoint_dir) / "hierarchical_mnist_cnn.pt"
    )
    return {
        "architecture": "Hierarchical",
        "metrics": history[-1],
        "history": history,
        "checkpoint": checkpoint,
    }

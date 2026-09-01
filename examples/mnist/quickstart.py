import sys
from pathlib import Path

project_dir = Path(__file__).resolve().parents[2]
source_dir = project_dir / "src"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from flib import (
    Centralized,
    ConsoleLogger,
    Experiment,
    ExperimentConfig,
    FedAvg,
    TorchNode,
    partition_iid,
)
from flib.models import LeNet
from flib.partition import take_random_subset


def main() -> None:
    seed = 2026
    num_clients = 5
    train_samples = 8_000
    test_samples = 2_000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = project_dir / "data"

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_dataset = take_random_subset(
        datasets.MNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform,
        ),
        train_samples,
        seed,
    )
    test_dataset = take_random_subset(
        datasets.MNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=transform,
        ),
        test_samples,
        seed + 1,
    )
    client_datasets = partition_iid(train_dataset, num_clients, seed)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    server = TorchNode(
        node_id="server",
        model=LeNet(in_channels=1, num_classes=10),
        aggregate_fn=FedAvg().aggregate,
        device=device,
        seed=seed,
    )
    clients = [
        TorchNode(
            node_id=f"client-{index}",
            model=LeNet(in_channels=1, num_classes=10),
            device=device,
            seed=seed + index,
        )
        for index in range(num_clients)
    ]

    experiment = Experiment(
        architecture=Centralized(coordinator=server, clients=clients),
        client_datasets=client_datasets,
        test_loader=test_loader,
        config=ExperimentConfig(
            num_rounds=3,
            local_epochs=1,
            batch_size=64,
            seed=seed,
            device=device,
            clients_per_round=3,
            checkpoint_dir=Path(__file__).parent / "checkpoints",
        ),
        callbacks=[ConsoleLogger()],
    )
    result = experiment.run()
    checkpoint = experiment.save_checkpoint(
        Path(__file__).parent / "checkpoints" / "mnist-final.pt"
    )

    print(f"Final accuracy: {result.final_metrics['accuracy']:.4f}")
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()

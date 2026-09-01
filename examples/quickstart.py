from pathlib import Path
import sys


source_dir = Path(__file__).resolve().parents[1] / "src"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from flib import (
    Experiment,
    MNISTCNN,
    partition_iid,
    take_random_subset,
)


def main() -> None:
    seed = 2026
    num_clients = 5
    num_rounds = 3
    local_epochs = 1
    batch_size = 64

    # Set these values to None to use the complete MNIST datasets.
    train_samples = 8_000
    test_samples = 2_000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = project_dir / "data"
    checkpoint_dir = Path(__file__).resolve().parent

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    full_train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    full_test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )
    train_dataset = take_random_subset(
        full_train_dataset,
        train_samples,
        seed,
    )
    test_dataset = take_random_subset(
        full_test_dataset,
        test_samples,
        seed + 1,
    )
    client_datasets = partition_iid(train_dataset, num_clients, seed)
    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    print(f"Dataset: MNIST IID ({len(train_dataset):,} train samples)")
    print(f"Samples per client: {len(client_datasets[0]):,}\n")

    experiment = Experiment(
        model_factory=MNISTCNN,
        client_datasets=client_datasets,
        test_loader=test_loader,
        num_rounds=num_rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        seed=seed,
        device=device,
        checkpoint_dir=checkpoint_dir,
    )
    experiment.run()

    print(f"\n{experiment.summary()}")

    print("\nCheckpoints")
    for architecture, path in experiment.checkpoints().items():
        print(f"{architecture}: {path}")


if __name__ == "__main__":
    main()

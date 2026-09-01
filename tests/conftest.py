from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


@pytest.fixture
def model_factory():
    return TinyModel


@pytest.fixture
def synthetic_data():
    generator = torch.Generator().manual_seed(123)
    features = torch.randn(36, 2, generator=generator)
    labels = (features[:, 0] + features[:, 1] > 0).long()
    client_datasets = [
        TensorDataset(features[index : index + 12], labels[index : index + 12])
        for index in range(0, 36, 12)
    ]
    test_loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=12,
        shuffle=False,
    )
    return client_datasets, test_loader

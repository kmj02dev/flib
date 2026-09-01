from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import nn

from flib.models import (
    MLP,
    BasicBlock,
    LeNet,
    LinearClassifier,
    ResNet,
    resnet18,
)

ModelFactory = Callable[[], nn.Module]


def test_linear_classifier_flattens_batched_inputs() -> None:
    model = LinearClassifier(input_dim=12, num_classes=5, bias=True)

    logits = model(torch.randn(4, 3, 2, 2))

    assert logits.shape == (4, 5)


def test_mlp_uses_hidden_dimensions_activation_and_dropout() -> None:
    model = MLP(
        input_dim=12,
        hidden_dims=(9, 6, 3),
        num_classes=4,
        dropout=0.25,
        activation=nn.Tanh,
    )

    logits = model(torch.randn(5, 3, 2, 2))
    modules = list(model.layers.children())

    assert logits.shape == (5, 4)
    assert sum(isinstance(module, nn.Linear) for module in modules) == 4
    assert sum(isinstance(module, nn.Tanh) for module in modules) == 3
    assert [
        module.p for module in modules if isinstance(module, nn.Dropout)
    ] == [0.25, 0.25, 0.25]

    model_without_dropout = MLP(
        input_dim=12,
        hidden_dims=(6,),
        num_classes=4,
        dropout=0.0,
    )
    assert not any(
        isinstance(module, nn.Dropout)
        for module in model_without_dropout.modules()
    )


def test_lenet_handles_single_channel_28_pixel_inputs() -> None:
    model = LeNet(in_channels=1, num_classes=10)

    logits = model(torch.randn(3, 1, 28, 28))

    assert logits.shape == (3, 10)


def test_lenet_handles_three_channel_32_pixel_inputs() -> None:
    model = LeNet(in_channels=3, num_classes=7)

    logits = model(torch.randn(3, 3, 32, 32))

    assert logits.shape == (3, 7)


def test_resnet18_handles_cifar_sized_inputs() -> None:
    model = resnet18(
        in_channels=3,
        num_classes=10,
        small_input=True,
        base_width=16,
    )

    logits = model(torch.randn(2, 3, 32, 32))

    assert logits.shape == (2, 10)
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, nn.Identity)


def test_resnet18_handles_standard_stem_inputs() -> None:
    model = resnet18(
        in_channels=3,
        num_classes=6,
        small_input=False,
        base_width=16,
    )

    logits = model(torch.randn(2, 3, 64, 64))

    assert logits.shape == (2, 6)
    assert model.conv1.kernel_size == (7, 7)
    assert model.conv1.stride == (2, 2)
    assert isinstance(model.maxpool, nn.MaxPool2d)


def test_resnet18_accepts_custom_normalization_factory() -> None:
    model = resnet18(
        num_classes=10,
        base_width=16,
        norm_layer=lambda channels: nn.GroupNorm(8, channels),
    )

    logits = model(torch.randn(2, 3, 32, 32))

    assert logits.shape == (2, 10)
    assert any(isinstance(module, nn.GroupNorm) for module in model.modules())
    assert not any(
        isinstance(module, nn.BatchNorm2d) for module in model.modules()
    )


@pytest.mark.parametrize(
    ("factory", "input_shape"),
    [
        (lambda: LinearClassifier(12, 4), (2, 3, 2, 2)),
        (lambda: MLP(12, (8, 4), 4), (2, 3, 2, 2)),
        (lambda: LeNet(1, 4), (2, 1, 28, 28)),
        (
            lambda: resnet18(num_classes=4, base_width=8),
            (2, 3, 32, 32),
        ),
    ],
    ids=("linear", "mlp", "lenet", "resnet18"),
)
def test_reference_models_support_backward(
    factory: ModelFactory,
    input_shape: tuple[int, ...],
) -> None:
    model = factory()
    logits = model(torch.randn(input_shape))

    logits.square().mean().backward()

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert parameters
    assert all(parameter.grad is not None for parameter in parameters)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LinearClassifier(input_dim=0, num_classes=2),
        lambda: LinearClassifier(input_dim=2, num_classes=0),
        lambda: MLP(input_dim=0, hidden_dims=(4,), num_classes=2),
        lambda: MLP(input_dim=2, hidden_dims=(0,), num_classes=2),
        lambda: MLP(input_dim=2, hidden_dims=(4,), num_classes=0),
        lambda: MLP(input_dim=2, hidden_dims=(4,), num_classes=2, dropout=-0.1),
        lambda: MLP(input_dim=2, hidden_dims=(4,), num_classes=2, dropout=1.0),
        lambda: LeNet(in_channels=0, num_classes=2),
        lambda: LeNet(in_channels=1, num_classes=0),
        lambda: resnet18(in_channels=0),
        lambda: resnet18(num_classes=0),
        lambda: resnet18(base_width=0),
    ],
)
def test_reference_models_reject_invalid_configuration(
    factory: ModelFactory,
) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LinearClassifier(12, 4),
        lambda: MLP(12, (8, 4), 4, dropout=0.1, activation=nn.Tanh),
        lambda: LeNet(3, 4),
        lambda: resnet18(num_classes=4, base_width=8),
    ],
    ids=("linear", "mlp", "lenet", "resnet18"),
)
def test_model_state_loads_into_an_identical_configuration(
    factory: ModelFactory,
) -> None:
    source = factory()
    target = factory()

    target.load_state_dict(source.state_dict())

    source_state = source.state_dict()
    target_state = target.state_dict()
    assert source_state.keys() == target_state.keys()
    assert all(
        torch.equal(source_state[name], target_state[name])
        for name in source_state
    )


def test_flib_models_public_api() -> None:
    assert all(
        item is not None
        for item in (
            LinearClassifier,
            MLP,
            LeNet,
            BasicBlock,
            ResNet,
            resnet18,
        )
    )

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn

NormFactory = Callable[[int], nn.Module]


def _make_norm(norm_layer: NormFactory, channels: int) -> nn.Module:
    layer = norm_layer(channels)
    if not isinstance(layer, nn.Module):
        raise TypeError("norm_layer must return an nn.Module instance.")
    return layer


class BasicBlock(nn.Module):
    """Implement the two-convolution residual block used by ResNet18."""

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm_layer: NormFactory = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Block channel counts must be positive.")
        if stride <= 0:
            raise ValueError("stride must be positive.")

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm1 = _make_norm(norm_layer, out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.norm2 = _make_norm(norm_layer, out_channels)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                _make_norm(norm_layer, out_channels),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the residual block output."""
        identity = inputs

        output = self.conv1(inputs)
        output = self.norm1(output)
        output = self.relu(output)
        output = self.conv2(output)
        output = self.norm2(output)

        if self.downsample is not None:
            identity = self.downsample(inputs)

        output += identity
        return self.relu(output)


class ResNet(nn.Module):
    """Build a four-stage residual network with configurable input handling."""

    def __init__(
        self,
        block: type[BasicBlock],
        layers: Sequence[int],
        in_channels: int = 3,
        num_classes: int = 10,
        small_input: bool = True,
        base_width: int = 64,
        norm_layer: NormFactory = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        if base_width <= 0:
            raise ValueError("base_width must be positive.")

        stage_depths = tuple(layers)
        if len(stage_depths) != 4 or any(depth <= 0 for depth in stage_depths):
            raise ValueError("layers must contain four positive stage depths.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.small_input = small_input
        self.base_width = base_width
        self._current_channels = base_width
        self.maxpool: nn.Module
        if small_input:
            self.conv1 = nn.Conv2d(
                in_channels,
                base_width,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(
                in_channels,
                base_width,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.norm1 = _make_norm(norm_layer, base_width)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(
            block,
            base_width,
            stage_depths[0],
            stride=1,
            norm_layer=norm_layer,
        )
        self.layer2 = self._make_layer(
            block,
            base_width * 2,
            stage_depths[1],
            stride=2,
            norm_layer=norm_layer,
        )
        self.layer3 = self._make_layer(
            block,
            base_width * 4,
            stage_depths[2],
            stride=2,
            norm_layer=norm_layer,
        )
        self.layer4 = self._make_layer(
            block,
            base_width * 8,
            stage_depths[3],
            stride=2,
            norm_layer=norm_layer,
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_width * 8 * block.expansion, num_classes)
        self._initialize_weights()

    def _make_layer(
        self,
        block: type[BasicBlock],
        out_channels: int,
        blocks: int,
        stride: int,
        norm_layer: NormFactory,
    ) -> nn.Sequential:
        layers: list[nn.Module] = [
            block(
                self._current_channels,
                out_channels,
                stride=stride,
                norm_layer=norm_layer,
            )
        ]
        self._current_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self._current_channels,
                    out_channels,
                    norm_layer=norm_layer,
                )
            )
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits for a batch of images."""
        output = self.conv1(inputs)
        output = self.norm1(output)
        output = self.relu(output)
        output = self.maxpool(output)

        output = self.layer1(output)
        output = self.layer2(output)
        output = self.layer3(output)
        output = self.layer4(output)

        output = self.avgpool(output)
        output = torch.flatten(output, 1)
        return self.fc(output)


def resnet18(
    in_channels: int = 3,
    num_classes: int = 10,
    small_input: bool = True,
    base_width: int = 64,
    norm_layer: NormFactory = nn.BatchNorm2d,
) -> ResNet:
    """Construct a ResNet18 reference model without torchvision."""
    return ResNet(
        block=BasicBlock,
        layers=(2, 2, 2, 2),
        in_channels=in_channels,
        num_classes=num_classes,
        small_input=small_input,
        base_width=base_width,
        norm_layer=norm_layer,
    )

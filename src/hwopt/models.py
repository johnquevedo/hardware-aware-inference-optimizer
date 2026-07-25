from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelBundle:
    name: str
    model: nn.Module
    inputs: torch.Tensor
    labels: torch.Tensor

    def clone_model(self) -> nn.Module:
        return copy.deepcopy(self.model).eval()

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(self.inputs.shape[1:])


class TinyMLP(nn.Module):
    def __init__(self, width: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 8),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class TinyCNN(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Linear(channels * 2 * 4 * 4, 10)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(value), 1))


class ResidualMLP(nn.Module):
    def __init__(self, width: int = 256) -> None:
        super().__init__()
        self.input = nn.Linear(64, width)
        self.block = nn.Sequential(nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.output = nn.Linear(width, 12)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = self.input(value)
        return self.output(torch.relu(hidden + self.block(hidden)))


def _fixture(name: str, model: nn.Module, shape: tuple[int, ...], samples: int, seed: int) -> ModelBundle:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn((samples, *shape), generator=generator)
    model.eval()
    with torch.inference_mode():
        labels = model(inputs).argmax(dim=1)
    return ModelBundle(name=name, model=model, inputs=inputs, labels=labels)


def builtin_model(name: str, samples: int = 128) -> ModelBundle:
    """Return deterministic fixtures whose labels preserve baseline model behavior."""
    torch.manual_seed(7)
    if name == "tiny_mlp":
        return _fixture(name, TinyMLP(), (32,), samples, 11)
    if name == "tiny_cnn":
        return _fixture(name, TinyCNN(), (3, 32, 32), samples, 13)
    if name == "residual_mlp":
        return _fixture(name, ResidualMLP(), (64,), samples, 17)
    raise KeyError(f"unknown built-in model {name!r}")


BUILTIN_MODELS = ("tiny_mlp", "tiny_cnn", "residual_mlp")

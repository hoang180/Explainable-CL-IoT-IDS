"""Neural backbones and masked probability wrapper for Continual Learning IoT IDS."""
import torch
from torch import nn


class MLP(nn.Module):
    """Baseline MLP (39 -> 128 -> 64 -> 5). Kept bit-for-bit compatible with v1 checkpoints."""
    def __init__(self, features, hidden=(128, 64), dropout=0.0):
        super().__init__()
        if dropout and dropout > 0:
            self.net = nn.Sequential(
                nn.Linear(features, hidden[0]), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden[1], 5),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(features, hidden[0]), nn.ReLU(),
                nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                nn.Linear(hidden[1], 5),
            )

    def forward(self, x):
        return self.net(x)


class DeepMLP(nn.Module):
    """Deeper MLP with LayerNorm and optional Dropout (default 39 -> 256 -> 128 -> 64 -> 5)."""
    def __init__(self, features, hidden=(256, 128, 64), dropout=0.1):
        super().__init__()
        layers = []
        in_dim = features
        for h in hidden:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 5))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _ResBlock(nn.Module):
    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class ResidualMLP(nn.Module):
    """Residual MLP for tabular IoT traffic: Linear -> [ResBlock x2] -> Linear(5)."""
    def __init__(self, features, width=128, blocks=2, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.ReLU())
        self.blocks = nn.Sequential(*[_ResBlock(width, dropout=dropout) for _ in range(blocks)])
        self.head = nn.Linear(width, 5)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def build_model(arch="mlp", features=39, hidden=(128, 64), dropout=0.0):
    if arch == "mlp":
        return MLP(features, hidden=hidden, dropout=dropout)
    if arch == "deep_mlp":
        deep_hidden = tuple(hidden) if len(hidden) >= 3 else (256, 128, 64)
        return DeepMLP(features, hidden=deep_hidden, dropout=dropout)
    if arch == "res_mlp":
        width = hidden[0] if hidden else 128
        return ResidualMLP(features, width=width, blocks=2, dropout=dropout)
    raise ValueError(f"Unsupported architecture: {arch}")


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


class SeenProbabilities(nn.Module):
    """Masked probabilities over seen classes; supports arbitrary task order and temperature."""
    def __init__(self, model, seen, temperature=1.0, seen_classes=None):
        super().__init__()
        if temperature <= 0:
            raise ValueError("Temperature must be strictly positive")
        self.model = model
        self.seen = seen
        self.temperature = float(temperature)
        self.seen_classes = list(range(seen)) if seen_classes is None else list(seen_classes)

    def forward(self, x):
        logits = self.model(x)
        if self.seen_classes == list(range(len(self.seen_classes))):
            selected = logits[:, :len(self.seen_classes)]
        else:
            selected = logits[:, self.seen_classes]
        return torch.softmax(selected / self.temperature, dim=1)

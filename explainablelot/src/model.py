import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, features, hidden=(128, 64)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                                 nn.Linear(hidden[1], 5))

    def forward(self, x):
        return self.net(x)


class SeenProbabilities(nn.Module):
    """Masked probabilities; SHAP explains these uncalibrated outputs."""
    def __init__(self, model, seen):
        super().__init__()
        self.model, self.seen = model, seen

    def forward(self, x):
        return torch.softmax(self.model(x)[:, :self.seen], dim=1)

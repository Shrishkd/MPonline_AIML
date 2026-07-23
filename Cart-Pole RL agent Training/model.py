"""
Deep Q-Network (DQN) architecture.
"""

import torch
import torch.nn as nn
from typing import List


class DQN(nn.Module):
    """
    A simple fully-connected feed-forward network that maps
    an observation vector to Q-values for each discrete action.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: List[int]):
        super().__init__()

        layers: List[nn.Module] = []
        in_size = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        layers.append(nn.Linear(in_size, n_actions))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

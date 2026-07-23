"""
Experience Replay Buffer used by the DQN agent.
"""

import random
from collections import deque
from typing import Tuple

import numpy as np
import torch


# Named tuple fields: state, action, reward, next_state, done
Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    """Fixed-size circular buffer that stores (s, a, r, s', done) transitions."""

    def __init__(self, capacity: int):
        self._buf: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._buf.append((state, action, reward, next_state, done))

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, ...]:
        batch = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states      = torch.tensor(np.array(states),      dtype=torch.float32, device=device)
        actions     = torch.tensor(actions,               dtype=torch.long,    device=device).unsqueeze(1)
        rewards     = torch.tensor(rewards,               dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
        dones       = torch.tensor(dones,                 dtype=torch.float32, device=device).unsqueeze(1)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self._buf)

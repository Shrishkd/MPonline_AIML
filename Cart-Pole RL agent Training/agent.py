"""
DQN Agent — handles action selection, learning, and checkpointing.
"""

import os
import copy
import random

import torch
import torch.nn as nn
import torch.optim as optim

from model import DQN
from replay_buffer import ReplayBuffer
import config


class DQNAgent:
    """
    Double-DQN style agent with:
      - ε-greedy exploration with exponential decay
      - Experience replay
      - Periodic target-network synchronisation
    """

    def __init__(self, obs_dim: int, n_actions: int):
        self.obs_dim   = obs_dim
        self.n_actions = n_actions
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Networks ──────────────────────────────────────────────────────
        self.policy_net = DQN(obs_dim, n_actions, config.HIDDEN_SIZES).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net)
        self.target_net.eval()

        # ── Optimizer & loss ──────────────────────────────────────────────
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.LR)
        self.loss_fn   = nn.SmoothL1Loss()          # Huber loss — more stable than MSE

        # ── Replay buffer ─────────────────────────────────────────────────
        self.buffer = ReplayBuffer(config.BUFFER_CAPACITY)

        # ── Exploration ───────────────────────────────────────────────────
        self.epsilon = config.EPS_START

        # ── Counters ──────────────────────────────────────────────────────
        self.steps_done   = 0
        self.episodes_done = 0

        print(f"[Agent] Device: {self.device}")
        print(f"[Agent] Network: {self.policy_net}")

    # ──────────────────────────────────────────────────────────────────────
    # Action selection
    # ──────────────────────────────────────────────────────────────────────

    def select_action(self, state) -> int:
        """ε-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_vals  = self.policy_net(state_t)
            return int(q_vals.argmax(dim=1).item())

    # ──────────────────────────────────────────────────────────────────────
    # Learning
    # ──────────────────────────────────────────────────────────────────────

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        """
        Sample a mini-batch from the replay buffer and perform one
        gradient-descent step on the Bellman loss.
        Returns the scalar loss value, or None if buffer is too small.
        """
        if len(self.buffer) < config.BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            config.BATCH_SIZE, self.device
        )

        # Current Q-values for taken actions
        current_q = self.policy_net(states).gather(1, actions)

        # Target Q-values (Double-DQN: action selected by policy net, value from target net)
        with torch.no_grad():
            best_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            target_q     = rewards + config.GAMMA * (1.0 - dones) * \
                           self.target_net(next_states).gather(1, best_actions)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        return loss.item()

    # ──────────────────────────────────────────────────────────────────────
    # Target-network sync & epsilon decay
    # ──────────────────────────────────────────────────────────────────────

    def end_episode(self):
        """Call once at the end of each episode."""
        self.episodes_done += 1

        # Decay exploration
        self.epsilon = max(config.EPS_END, self.epsilon * config.EPS_DECAY)

        # Sync target network
        if self.episodes_done % config.TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    # ──────────────────────────────────────────────────────────────────────
    # Checkpoint management
    # ──────────────────────────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "episode":    self.episodes_done,
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer":  self.optimizer.state_dict(),
                "epsilon":    self.epsilon,
            },
            path,
        )
        print(f"[Agent] Checkpoint saved → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon       = ckpt["epsilon"]
        self.episodes_done = ckpt["episode"]
        print(f"[Agent] Checkpoint loaded ← {path}  (episode {self.episodes_done})")

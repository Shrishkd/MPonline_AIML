"""
Evaluate (and optionally render) a trained DQN agent on CartPole-v1.

Usage:
    python evaluate.py                          # uses models/best_model.pt
    python evaluate.py --model models/final_model.pt
    python evaluate.py --render                 # pops up a visual window
    python evaluate.py --episodes 20 --render
"""

import argparse

import gymnasium as gym
import numpy as np
import torch

import config
from agent import DQNAgent


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained DQN agent")
    parser.add_argument(
        "--model",    type=str, default="models/best_model.pt",
        help="Path to the model checkpoint."
    )
    parser.add_argument(
        "--episodes", type=int, default=10,
        help="Number of evaluation episodes."
    )
    parser.add_argument(
        "--render",   action="store_true",
        help="Render the environment visually."
    )
    return parser.parse_args()


def evaluate():
    args = parse_args()

    render_mode = "human" if args.render else None
    env = gym.make(config.ENV_NAME, render_mode=render_mode)

    obs_dim   = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = DQNAgent(obs_dim, n_actions)
    agent.load(args.model)
    agent.epsilon = 0.0          # pure greedy during evaluation
    agent.policy_net.eval()

    scores = []

    print(f"\nEvaluating '{args.model}' for {args.episodes} episodes …\n")

    for ep in range(1, args.episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0

        for _ in range(config.MAX_STEPS):
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        scores.append(total_reward)
        print(f"  Episode {ep:>3d}  Score: {total_reward:.0f}")

    env.close()

    print(f"\n── Summary ──────────────────────────────")
    print(f"  Mean score : {np.mean(scores):.1f}")
    print(f"  Std        : {np.std(scores):.1f}")
    print(f"  Min / Max  : {np.min(scores):.0f} / {np.max(scores):.0f}")
    print(f"─────────────────────────────────────────\n")

    return scores


if __name__ == "__main__":
    evaluate()

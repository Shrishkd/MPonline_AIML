"""
Training entry-point for the DQN Cart-Pole agent.

Usage:
    python train.py
    python train.py --resume models/checkpoint_ep200.pt
"""

import os
import argparse
from collections import deque

import gymnasium as gym
import numpy as np
from tqdm import tqdm

import config
from agent import DQNAgent
from utils import plot_training_curve, moving_average


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN on CartPole-v1")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a checkpoint .pt file to resume training from."
    )
    return parser.parse_args()


def train():
    args = parse_args()

    # ── Environment ───────────────────────────────────────────────────────
    env = gym.make(config.ENV_NAME)
    obs_dim   = env.observation_space.shape[0]   # 4
    n_actions = env.action_space.n               # 2

    # ── Agent ─────────────────────────────────────────────────────────────
    agent = DQNAgent(obs_dim, n_actions)
    if args.resume:
        agent.load(args.resume)

    start_episode = agent.episodes_done

    # ── Logging ───────────────────────────────────────────────────────────
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.PLOT_DIR,  exist_ok=True)

    all_scores:   list[float] = []
    all_losses:   list[float] = []
    recent_scores = deque(maxlen=config.SOLVE_WINDOW)
    solved = False

    print(f"\n{'='*55}")
    print(f"  Training DQN on {config.ENV_NAME}")
    print(f"  Episodes : {config.MAX_EPISODES}")
    print(f"  Solve at : mean ≥ {config.SOLVE_SCORE} over last {config.SOLVE_WINDOW} episodes")
    print(f"{'='*55}\n")

    pbar = tqdm(
        range(start_episode, config.MAX_EPISODES),
        desc="Training",
        unit="ep",
        dynamic_ncols=True,
    )

    for episode in pbar:
        state, _ = env.reset()
        episode_reward = 0.0
        episode_losses: list[float] = []

        for _ in range(config.MAX_STEPS):
            action     = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done       = terminated or truncated

            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.learn()
            if loss is not None:
                episode_losses.append(loss)

            state           = next_state
            episode_reward += reward

            if done:
                break

        agent.end_episode()

        # ── Book-keeping ──────────────────────────────────────────────────
        all_scores.append(episode_reward)
        recent_scores.append(episode_reward)
        mean_loss = float(np.mean(episode_losses)) if episode_losses else 0.0
        all_losses.append(mean_loss)

        mean_score = float(np.mean(recent_scores))

        pbar.set_postfix(
            score=f"{episode_reward:.0f}",
            mean=f"{mean_score:.1f}",
            eps=f"{agent.epsilon:.3f}",
            loss=f"{mean_loss:.4f}",
        )

        # ── Periodic checkpoint ───────────────────────────────────────────
        if (episode + 1) % config.CHECKPOINT_FREQ == 0:
            ckpt_path = os.path.join(config.MODEL_DIR, f"checkpoint_ep{episode+1}.pt")
            agent.save(ckpt_path)

        # ── Solve check ───────────────────────────────────────────────────
        if (
            not solved
            and len(recent_scores) == config.SOLVE_WINDOW
            and mean_score >= config.SOLVE_SCORE
        ):
            print(f"\n🎉  Solved at episode {episode + 1}!  "
                  f"Mean score = {mean_score:.1f} over last {config.SOLVE_WINDOW} episodes.\n")
            agent.save(os.path.join(config.MODEL_DIR, "best_model.pt"))
            solved = True

    # ── Final save ────────────────────────────────────────────────────────
    agent.save(os.path.join(config.MODEL_DIR, "final_model.pt"))
    env.close()

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_path = os.path.join(config.PLOT_DIR, "training_curve.png")
    plot_training_curve(all_scores, all_losses, plot_path, config.SOLVE_WINDOW)
    print(f"\nTraining complete.  Plot saved → {plot_path}")

    if not solved:
        best_mean = max(
            moving_average(all_scores, config.SOLVE_WINDOW)
            if len(all_scores) >= config.SOLVE_WINDOW else [0]
        )
        print(f"Agent did not fully solve the task.  Best mean score = {best_mean:.1f}")


if __name__ == "__main__":
    train()

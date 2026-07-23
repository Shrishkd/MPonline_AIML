"""
Utility helpers: plotting, moving average, etc.
"""

from typing import List

import numpy as np
import matplotlib
matplotlib.use("Agg")            # non-interactive backend — safe on all platforms
import matplotlib.pyplot as plt


def moving_average(values: List[float], window: int) -> np.ndarray:
    """Return the simple moving average of *values* over *window* steps."""
    if len(values) < window:
        return np.array([float(np.mean(values))])
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_training_curve(
    scores:  List[float],
    losses:  List[float],
    save_path: str,
    window: int = 50,
) -> None:
    """
    Save a two-panel figure:
      top  — per-episode score + rolling mean
      bottom — per-episode mean Huber loss
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("DQN Training — CartPole-v1", fontsize=14, fontweight="bold")

    episodes = np.arange(1, len(scores) + 1)

    # ── Score panel ───────────────────────────────────────────────────────
    ax1.plot(episodes, scores, alpha=0.35, color="steelblue", linewidth=0.8, label="Episode score")
    if len(scores) >= window:
        ma = moving_average(scores, window)
        ax1.plot(
            episodes[window - 1:], ma,
            color="steelblue", linewidth=2.0,
            label=f"{window}-ep rolling mean",
        )
    ax1.axhline(475, color="green", linestyle="--", linewidth=1.2, label="Solve threshold (475)")
    ax1.set_ylabel("Score")
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Loss panel ────────────────────────────────────────────────────────
    ax2.plot(episodes, losses, alpha=0.4, color="tomato", linewidth=0.8, label="Episode loss")
    if len(losses) >= window:
        ma_loss = moving_average(losses, window)
        ax2.plot(
            episodes[window - 1:], ma_loss,
            color="tomato", linewidth=2.0,
            label=f"{window}-ep rolling mean",
        )
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Huber Loss")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved → {save_path}")

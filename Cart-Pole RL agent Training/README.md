# Cart-Pole DQN — End-to-End Reinforcement Learning

A clean, fully self-contained implementation of **Double DQN** (Deep Q-Network)
that solves OpenAI Gymnasium's `CartPole-v1` environment.

---

## Project Structure

```
.
├── config.py          # All hyper-parameters in one place
├── model.py           # Neural network (DQN)
├── replay_buffer.py   # Experience replay
├── agent.py           # DQNAgent — action selection, learning, checkpointing
├── train.py           # Training loop
├── evaluate.py        # Greedy evaluation (+ optional rendering)
├── utils.py           # Plotting helpers
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Requires Python ≥ 3.10.  
> A CUDA-capable GPU is optional but automatically used when available.

---

### 2. Train

```bash
python train.py
```

Training runs for up to **600 episodes**.  
The agent is considered **solved** when its mean score over the last 50 episodes
reaches **≥ 475** (out of a maximum of 500).

Progress bar example:
```
Training:  85%|████████████████     | 510/600 [03:12<00:34,  2.6ep/s]
           score=500 mean=489.3 eps=0.033 loss=0.0021
```

Artifacts produced:
| Path | Description |
|---|---|
| `models/best_model.pt` | Saved when the solve criterion is first met |
| `models/final_model.pt` | Saved at the end of training |
| `models/checkpoint_ep*.pt` | Periodic checkpoints (every 100 episodes) |
| `plots/training_curve.png` | Score & loss curves |

---

### 3. Resume training

```bash
python train.py --resume models/checkpoint_ep200.pt
```

---

### 4. Evaluate

```bash
# Silent evaluation (10 episodes)
python evaluate.py

# With live rendering window
python evaluate.py --render --episodes 5

# Use a specific checkpoint
python evaluate.py --model models/checkpoint_ep300.pt --episodes 20
```

---

## Algorithm Details

| Component | Detail |
|---|---|
| Algorithm | Double DQN (DDQN) |
| Network | FC 4 → 128 → 128 → 2 |
| Exploration | ε-greedy, ε: 1.0 → 0.01 (×0.995 / episode) |
| Replay buffer | 10 000 transitions |
| Batch size | 64 |
| Optimizer | Adam (lr = 1e-3) |
| Loss | Huber (SmoothL1) |
| Target update | Hard copy every 10 episodes |
| Discount (γ) | 0.99 |

---

## Customising Hyper-parameters

All tunable values live in **`config.py`** — no need to hunt through the code.

```python
# e.g. speed up target sync
TARGET_UPDATE = 5

# e.g. larger hidden layers
HIDDEN_SIZES = [256, 256]
```

---

## Expected Training Curve

The agent typically solves CartPole-v1 within **~300–450 episodes**.

![training curve](plots/training_curve.png)

---

## License

MIT

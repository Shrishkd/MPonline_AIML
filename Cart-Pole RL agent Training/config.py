# ─────────────────────────────────────────────
#  Hyper-parameters & project-wide config
# ─────────────────────────────────────────────

ENV_NAME = "CartPole-v1"

# ── Replay buffer ──────────────────────────────
BUFFER_CAPACITY = 10_000

# ── Training ──────────────────────────────────
BATCH_SIZE       = 64
GAMMA            = 0.99        # discount factor
LR               = 1e-3        # Adam learning rate
TARGET_UPDATE    = 10          # sync target net every N episodes
MAX_EPISODES     = 600
MAX_STEPS        = 500         # CartPole-v1 max steps per episode

# ── Exploration (ε-greedy) ─────────────────────
EPS_START = 1.0
EPS_END   = 0.01
EPS_DECAY = 0.995              # multiplicative decay per episode

# ── Network ────────────────────────────────────
HIDDEN_SIZES = [128, 128]      # fully-connected hidden layers

# ── Solve criterion ────────────────────────────
SOLVE_SCORE  = 475             # mean score over last SOLVE_WINDOW episodes
SOLVE_WINDOW = 50

# ── Paths ──────────────────────────────────────
MODEL_DIR      = "models"
PLOT_DIR       = "plots"
CHECKPOINT_FREQ = 100          # save checkpoint every N episodes

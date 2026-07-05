# Taxi Route Optimization with Reinforcement Learning

A tabular Q-learning agent that solves OpenAI Gymnasium's Taxi environment: navigate a
5x5 grid, pick up a passenger, and drop them off at the correct destination in as few steps
as possible.

> Uses `Taxi-v4` — `Taxi-v3` is deprecated in `gymnasium>=1.1` (same task, same state/action space).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Files

- `agent.py` — `QLearningAgent`: Q-table, epsilon-greedy action selection, Bellman update.
- `train.py` — training loop, hyperparameters, saves `q_table.npy` and `learning_curve.png`.
- `evaluate.py` — loads the trained Q-table and runs it greedily on unseen episodes (disjoint
  seeds from training) to check the policy generalizes rather than memorizing specific runs.
- `compare.py` — trains Q-learning (off-policy) and SARSA (on-policy) on identical episode
  seeds, plots their learning curves side by side, and evaluates both on unseen episodes.
- `demo.py` — replays one trained episode and saves it as `demo.gif`; pass `--window` to
  instead pop up a live pygame window.

## Usage

```bash
python train.py            # trains for 10,000 episodes, saves q_table.npy + learning_curve.png
python evaluate.py         # runs 100 unseen evaluation episodes, prints success rate / avg reward / avg steps
python compare.py          # Q-learning vs SARSA: trains both, saves sarsa_vs_qlearning.png
python demo.py             # saves demo.gif of one trained episode
python demo.py --window    # same, but shows a live window instead of saving a GIF
```

## Hyperparameters (train.py)

| Param | Value | Role |
|---|---|---|
| `alpha` | 0.1 | learning rate |
| `gamma` | 0.99 | discount factor (long-term vs short-term reward) |
| `epsilon` | 1.0 → 0.01 | exploration rate, decayed by 0.9995/episode |

## Metrics

Training tracks reward-per-episode and steps-per-episode (raw + 100-episode moving average),
plotted side by side in `learning_curve.png`. Evaluation reports success rate, average reward,
and average steps over held-out episodes.

## Q-learning vs. SARSA

Both are tabular TD-learning methods that update after every step, but they differ in what
they bootstrap off of:

- **Q-learning** (off-policy) updates toward the *best possible* next action, regardless of
  what the agent actually does next. It learns the optimal policy directly, even while
  behaving more exploratively during training.
- **SARSA** (on-policy) updates toward the action the agent *actually* takes next (including
  random exploratory moves). It learns a policy that accounts for its own exploration, which
  tends to make it more conservative in risky environments.

Run `compare.py` to train both under identical conditions and see the difference.

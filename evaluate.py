"""
This script checks whether the trained agent actually learned something
useful, or just memorized the specific episodes it trained on.

To test that fairly, it loads the saved Q-table (produced by train.py) and
runs it on a batch of brand-new episodes, using seeds that were never seen
during training. It also switches off exploration entirely (greedy=True) —
during evaluation we only want to see the agent's actual best behavior, not
random exploratory moves.
"""

import os

import gymnasium as gym
import numpy as np

from agent import QLearningAgent

ENV_ID = "Taxi-v4"  # Taxi-v3 is deprecated in gymnasium>=1.1; v4 is the same task
N_EVAL_EPISODES = 100
MAX_STEPS = 200
EVAL_SEED = 12345  # disjoint from training seeds (SEED..SEED+N_EPISODES in train.py)

# Resolve the Q-table path relative to this file's own folder, so it's found
# no matter what directory the script is launched from.
_DIR = os.path.dirname(os.path.abspath(__file__))
Q_TABLE_PATH = os.path.join(_DIR, "q_table.npy")


def evaluate(render=False):
    env = gym.make(ENV_ID, render_mode="human" if render else None)
    agent = QLearningAgent(n_states=env.observation_space.n, n_actions=env.action_space.n)
    agent.load(Q_TABLE_PATH)  # load the already-trained Q-table; no learning happens here

    rewards = np.zeros(N_EVAL_EPISODES)
    steps = np.zeros(N_EVAL_EPISODES)
    successes = 0

    for episode in range(N_EVAL_EPISODES):
        # EVAL_SEED is far from the training seed range, so these layouts
        # are guaranteed to be ones the agent never trained on directly.
        state, _ = env.reset(seed=EVAL_SEED + episode)
        total_reward = 0.0

        for step in range(MAX_STEPS):
            # greedy=True: always take the best-known action, never a random
            # exploratory one — we're measuring real performance here.
            action = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            if terminated or truncated:
                # In Taxi, a successful drop-off gives exactly +20 reward;
                # `truncated` (running out of steps) or any other ending
                # doesn't count as a success.
                if terminated and reward == 20:
                    successes += 1
                break

        rewards[episode] = total_reward
        steps[episode] = step + 1

    env.close()

    print(f"Evaluated on {N_EVAL_EPISODES} unseen episodes (seeds disjoint from training):")
    print(f"  Success rate:      {successes / N_EVAL_EPISODES * 100:.1f}%")
    print(f"  Avg reward:        {rewards.mean():.2f} (std {rewards.std():.2f})")
    print(f"  Avg steps to goal: {steps.mean():.2f} (std {steps.std():.2f})")


if __name__ == "__main__":
    evaluate()

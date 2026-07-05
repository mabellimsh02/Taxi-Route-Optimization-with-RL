"""
This script trains the Q-learning agent from scratch.

Training is just a loop: run an episode (one full pickup-and-dropoff
attempt), let the agent act and learn from every step, then repeat for
thousands of episodes. Over time the Q-table fills in with good estimates
and the agent's behavior improves, which we can see by watching the reward
and step count per episode trend upward/downward respectively.

At the end, the trained Q-table is saved to disk (q_table.npy) so
evaluate.py, demo.py, etc. can reuse it without retraining, and a plot of
the learning curves is saved so we can see the improvement visually.
"""

import os

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from agent import QLearningAgent

ENV_ID = "Taxi-v4"  # Taxi-v3 is deprecated in gymnasium>=1.1; v4 is the same task

# --- Hyperparameters: the knobs that control how training behaves ---
N_EPISODES = 10000     # how many full pickup-and-dropoff attempts to train on
MAX_STEPS = 200        # give up on an episode after this many steps (safety cap)
ALPHA = 0.1            # learning rate: how fast the Q-table updates per step
GAMMA = 0.99           # discount factor: how much future reward matters
EPSILON_START = 1.0    # start fully random (100% exploration)
EPSILON_MIN = 0.01     # always keep at least 1% exploration
EPSILON_DECAY = 0.9995 # multiply epsilon by this after every episode
SEED = 42              # fixes randomness so training is reproducible

# Resolve output paths relative to this file's own folder, so the script
# works no matter what directory it's launched from (e.g. an IDE run button).
_DIR = os.path.dirname(os.path.abspath(__file__))
Q_TABLE_PATH = os.path.join(_DIR, "q_table.npy")
PLOT_PATH = os.path.join(_DIR, "learning_curve.png")


def moving_average(x, window=100):
    """Smooths a noisy per-episode metric so the trend is easier to see on a
    plot, by averaging every 100 consecutive episodes together."""
    if len(x) < window:
        return np.array([])
    return np.convolve(x, np.ones(window) / window, mode="valid")


def train():
    env = gym.make(ENV_ID)
    agent = QLearningAgent(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        seed=SEED,
    )

    # Track how the agent performs on every single episode, so we can plot
    # its progress afterward.
    rewards_per_episode = np.zeros(N_EPISODES)
    steps_per_episode = np.zeros(N_EPISODES)

    for episode in range(N_EPISODES):
        # A different seed per episode means a different random starting
        # taxi/passenger/destination layout each time, so the agent learns
        # a general strategy instead of memorizing one map.
        state, _ = env.reset(seed=SEED + episode)
        total_reward = 0.0

        for step in range(MAX_STEPS):
            # 1. Decide what to do (epsilon-greedy: mostly best-known move,
            #    sometimes a random exploratory move).
            action = agent.select_action(state)

            # 2. Do it, and see what the environment gives back.
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # 3. Learn from that single step immediately (Bellman update).
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        # After each episode, explore a little less than before.
        agent.decay_epsilon()
        rewards_per_episode[episode] = total_reward
        steps_per_episode[episode] = step + 1

        # Print a progress update every 1000 episodes so training isn't a
        # silent black box.
        if (episode + 1) % 1000 == 0:
            recent_reward = rewards_per_episode[max(0, episode - 999):episode + 1].mean()
            recent_steps = steps_per_episode[max(0, episode - 999):episode + 1].mean()
            print(f"Episode {episode + 1:>6}/{N_EPISODES} | "
                  f"avg reward (last 1000): {recent_reward:7.2f} | "
                  f"avg steps (last 1000): {recent_steps:6.2f} | "
                  f"epsilon: {agent.epsilon:.4f}")

    env.close()
    agent.save(Q_TABLE_PATH)
    print(f"\nSaved trained Q-table to {Q_TABLE_PATH}")

    plot_learning_curve(rewards_per_episode, steps_per_episode)
    return agent, rewards_per_episode, steps_per_episode


def plot_learning_curve(rewards, steps):
    """Draws two side-by-side charts: reward per episode (should trend up)
    and steps per episode (should trend down), each showing the raw noisy
    values plus a smoothed moving-average line so the trend is visible."""
    reward_ma = moving_average(rewards)
    steps_ma = moving_average(steps)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(rewards, alpha=0.25, color="tab:blue", label="raw")
    ax1.plot(range(len(rewards) - len(reward_ma), len(rewards)), reward_ma,
              color="tab:blue", label="100-episode moving avg")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total reward")
    ax1.set_title("Reward per episode")
    ax1.legend()

    ax2.plot(steps, alpha=0.25, color="tab:orange", label="raw")
    ax2.plot(range(len(steps) - len(steps_ma), len(steps)), steps_ma,
              color="tab:orange", label="100-episode moving avg")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Steps to completion")
    ax2.set_title("Steps per episode")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"Saved learning curve plot to {PLOT_PATH}")


if __name__ == "__main__":
    train()

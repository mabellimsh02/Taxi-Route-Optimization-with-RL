"""
This script answers the question: "does the learning rule we chose
(Q-learning) actually matter, compared to the classic alternative (SARSA)?"

Both algorithms update a Q-table after every step using the same Bellman-style
formula, but they disagree on one thing: what to assume about the *next*
action when computing the update target.

  - Q-learning (off-policy): assumes the next action will be the best
    possible one, even if the agent doesn't actually take it. It learns the
    ideal policy directly.
  - SARSA (on-policy): uses whatever action the agent actually takes next,
    including random exploratory moves. It learns a policy that accounts for
    its own exploratory mistakes, which tends to make it more cautious.

To make the comparison fair, both agents are trained with identical
hyperparameters and identical episode seeds — the only difference is the
update rule itself (see agent.py). This script trains both, plots their
learning curves on the same axes, and evaluates both on the same unseen
episodes.
"""

import os

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from agent import QLearningAgent, SARSAAgent

ENV_ID = "Taxi-v4"

# Same hyperparameters as train.py, so this is an apples-to-apples comparison.
N_EPISODES = 10000
MAX_STEPS = 200
ALPHA = 0.1
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.9995
SEED = 42

N_EVAL_EPISODES = 100
EVAL_SEED = 12345

_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_PATH = os.path.join(_DIR, "sarsa_vs_qlearning.png")


def moving_average(x, window=100):
    """Smooths a noisy per-episode metric into a visible trend line."""
    if len(x) < window:
        return np.array([])
    return np.convolve(x, np.ones(window) / window, mode="valid")


def make_agent(cls, env):
    """Builds either a QLearningAgent or SARSAAgent with identical settings,
    so any difference in results comes from the update rule, not the config."""
    return cls(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        seed=SEED,
    )


def train_qlearning(env):
    """Same training loop shape as train.py: act, step, learn, repeat."""
    agent = make_agent(QLearningAgent, env)
    rewards = np.zeros(N_EPISODES)
    steps = np.zeros(N_EPISODES)

    for episode in range(N_EPISODES):
        state, _ = env.reset(seed=SEED + episode)
        total_reward = 0.0

        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        rewards[episode] = total_reward
        steps[episode] = step + 1

    return agent, rewards, steps


def train_sarsa(env):
    """SARSA's training loop differs in one structural way from Q-learning:
    it has to pick the *next* action up front (before stepping), because its
    update rule needs to know what the agent will actually do next."""
    agent = make_agent(SARSAAgent, env)
    rewards = np.zeros(N_EPISODES)
    steps = np.zeros(N_EPISODES)

    for episode in range(N_EPISODES):
        state, _ = env.reset(seed=SEED + episode)
        action = agent.select_action(state)  # pick the first action before the loop starts
        total_reward = 0.0

        for step in range(MAX_STEPS):
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            # Decide the *actual* next action now, so the update can use it.
            next_action = agent.select_action(next_state)
            agent.update(state, action, reward, next_state, next_action, done)
            # Carry both state and action forward together into the next loop.
            state, action = next_state, next_action
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        rewards[episode] = total_reward
        steps[episode] = step + 1

    return agent, rewards, steps


def evaluate(agent, env):
    """Same greedy, no-exploration evaluation as evaluate.py, reused for
    whichever agent (Q-learning or SARSA) is passed in."""
    rewards = np.zeros(N_EVAL_EPISODES)
    steps = np.zeros(N_EVAL_EPISODES)
    successes = 0

    for episode in range(N_EVAL_EPISODES):
        state, _ = env.reset(seed=EVAL_SEED + episode)
        total_reward = 0.0

        for step in range(MAX_STEPS):
            action = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                if terminated and reward == 20:
                    successes += 1
                break

        rewards[episode] = total_reward
        steps[episode] = step + 1

    return successes / N_EVAL_EPISODES, rewards.mean(), steps.mean()


def plot_comparison(results):
    """Overlays both agents' learning curves (moving-averaged) on the same
    axes, so it's easy to see which one converges faster or ends up better."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"Q-learning": "tab:blue", "SARSA": "tab:green"}

    for name, (rewards, steps) in results.items():
        reward_ma = moving_average(rewards)
        steps_ma = moving_average(steps)
        x_r = range(len(rewards) - len(reward_ma), len(rewards))
        x_s = range(len(steps) - len(steps_ma), len(steps))
        ax1.plot(x_r, reward_ma, label=name, color=colors[name])
        ax2.plot(x_s, steps_ma, label=name, color=colors[name])

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total reward (100-ep moving avg)")
    ax1.set_title("Reward per episode")
    ax1.legend()

    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Steps to completion (100-ep moving avg)")
    ax2.set_title("Steps per episode")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"Saved comparison plot to {PLOT_PATH}")


def main():
    env = gym.make(ENV_ID)

    print("Training Q-learning...")
    q_agent, q_rewards, q_steps = train_qlearning(env)

    print("Training SARSA...")
    s_agent, s_rewards, s_steps = train_sarsa(env)

    env.close()

    plot_comparison({
        "Q-learning": (q_rewards, q_steps),
        "SARSA": (s_rewards, s_steps),
    })

    # Fresh env instance for evaluation, so training and evaluation don't
    # share any leftover internal state.
    eval_env = gym.make(ENV_ID)
    q_success, q_reward, q_step = evaluate(q_agent, eval_env)
    s_success, s_reward, s_step = evaluate(s_agent, eval_env)
    eval_env.close()

    print(f"\nEvaluation on {N_EVAL_EPISODES} unseen episodes:")
    print(f"  Q-learning: success {q_success*100:5.1f}% | avg reward {q_reward:6.2f} | avg steps {q_step:5.2f}")
    print(f"  SARSA:      success {s_success*100:5.1f}% | avg reward {s_reward:6.2f} | avg steps {s_step:5.2f}")


if __name__ == "__main__":
    main()

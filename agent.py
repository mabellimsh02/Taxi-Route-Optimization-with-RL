"""
This file defines the "brain" of the taxi driver: the Q-learning agent.

The core idea of Q-learning is to keep a big table (the Q-table) that scores
every possible (state, action) pair with a number, called a Q-value. The
Q-value estimates "if I'm in this situation and I take this action, how much
total future reward can I expect?" The agent starts knowing nothing (all
zeros) and slowly fills in this table by trial and error, using the Bellman
equation to update its guesses after every step it takes in the environment.

Once the table is trained, acting well is trivial: in any state, just look up
the action with the highest Q-value.
"""

import numpy as np


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.9995, seed=None):
        # n_states / n_actions define the shape of the Q-table: one row per
        # possible situation the taxi can be in, one column per possible move.
        self.n_states = n_states
        self.n_actions = n_actions

        # alpha (learning rate): how much we trust each new experience vs.
        # what we already believe. Small alpha = slow, stable learning.
        self.alpha = alpha

        # gamma (discount factor): how much we care about future reward vs.
        # immediate reward. Close to 1 = "play the long game".
        self.gamma = gamma

        # epsilon controls exploration: the probability of taking a random
        # action instead of the best-known one, so the agent keeps
        # discovering new strategies instead of getting stuck on its first
        # decent idea. It decays over training (see decay_epsilon) so the
        # agent explores a lot early and exploits what it learned later.
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        # The Q-table itself: every cell starts at 0 because the agent has
        # no experience yet. Training fills these numbers in.
        self.q_table = np.zeros((n_states, n_actions))

    def select_action(self, state, greedy=False):
        """Epsilon-greedy policy: mostly pick the best known action, but
        occasionally pick a random one to keep exploring. `greedy=True`
        (used at evaluation time) always picks the best-known action."""
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, done):
        """The Bellman update: nudge the Q-value for (state, action) toward
        what actually happened, blending the immediate reward with the best
        Q-value available from the next state."""
        # "What's the best I could possibly do from here on?" — 0 if the
        # episode just ended (no future left), otherwise the best Q-value
        # available in the next state. This "best possible" choice, rather
        # than whatever action is taken next, is what makes this Q-learning
        # (off-policy) instead of SARSA (on-policy, see below).
        best_next = 0.0 if done else np.max(self.q_table[next_state])

        # The Bellman equation: immediate reward + discounted future reward.
        td_target = reward + self.gamma * best_next

        # How wrong was our old estimate? Move the Q-value a small step
        # (scaled by alpha) toward the new target.
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        """Gradually shift from exploring (random moves) to exploiting
        (trusting the Q-table), but never fully stop exploring."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        np.save(path, self.q_table)

    def load(self, path):
        self.q_table = np.load(path)


class SARSAAgent(QLearningAgent):
    """On-policy variant: bootstraps off the action actually taken next,
    rather than the greedy max over next-state actions."""

    def update(self, state, action, reward, next_state, next_action, done):
        # The only difference from Q-learning: instead of asking "what's the
        # best possible next move?", SARSA asks "what move will I actually
        # take next?" (including random exploration moves). This makes it
        # "learn from its own behavior" rather than an idealized best case,
        # which tends to make it a bit more cautious in risky environments.
        next_q = 0.0 if done else self.q_table[next_state, next_action]
        td_target = reward + self.gamma * next_q
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error

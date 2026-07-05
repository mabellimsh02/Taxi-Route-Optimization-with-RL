"""
This script is just for watching the trained agent in action, rather than
reading numbers off a chart.

It loads the saved Q-table and plays through one full episode greedily (no
exploration), the same way evaluate.py measures performance. By default it
captures each frame as an image (`render_mode="rgb_array"`) and stitches
them into an animated GIF, since that's easy to save, view, and share.
Pass --window instead to pop up a live pygame window and watch it play in
real time.
"""

import os
import sys

import gymnasium as gym
from PIL import Image

from agent import QLearningAgent

ENV_ID = "Taxi-v4"
MAX_STEPS = 200

# Resolve paths relative to this file's own folder, so it works regardless
# of the working directory the script is launched from.
_DIR = os.path.dirname(os.path.abspath(__file__))
Q_TABLE_PATH = os.path.join(_DIR, "q_table.npy")
GIF_PATH = os.path.join(_DIR, "demo.gif")


def run_demo(seed=7, gif_path=GIF_PATH, show_window=False):
    # rgb_array gives us raw image frames we can save; human opens a live
    # window instead (only useful when someone's actually watching the screen).
    render_mode = "human" if show_window else "rgb_array"
    env = gym.make(ENV_ID, render_mode=render_mode)
    agent = QLearningAgent(n_states=env.observation_space.n, n_actions=env.action_space.n)
    agent.load(Q_TABLE_PATH)  # reuse the already-trained Q-table; no learning here

    state, _ = env.reset(seed=seed)
    # Capture the very first frame too, so the GIF shows the starting layout.
    frames = [env.render()] if not show_window else []
    total_reward = 0.0

    for step in range(MAX_STEPS):
        # greedy=True: always the agent's real best move, exactly what a
        # user would see if this were deployed for real.
        action = agent.select_action(state, greedy=True)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if not show_window:
            frames.append(env.render())
        if terminated or truncated:
            break

    env.close()
    print(f"Episode finished in {step + 1} steps, total reward {total_reward:.0f}")

    if not show_window:
        # Stitch the captured frames into a single looping GIF file.
        images = [Image.fromarray(f) for f in frames]
        images[0].save(
            gif_path, save_all=True, append_images=images[1:],
            duration=400, loop=0,
        )
        print(f"Saved episode animation to {gif_path}")


if __name__ == "__main__":
    run_demo(show_window="--window" in sys.argv)

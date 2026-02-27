import pickle
import numpy as np
import gymnasium as gym

from auxFunctions import getState, maxAction

PKL = "Q-table-Q-Learning.pkl"
EPISODES = 100
MAX_STEPS = 1000

with open(PKL, "rb") as f:
    Q = pickle.load(f)

env = gym.make("MountainCar-v0")
env._max_episode_steps = MAX_STEPS

scores = []
for ep in range(EPISODES):
    obs, info = env.reset()
    state = getState(obs)

    done = False
    total = 0
    steps = 0

    while not done and steps < MAX_STEPS:
        action = maxAction(Q, state)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        state = getState(obs)
        total += reward
        steps += 1

    scores.append(total)

env.close()

print("Evaluated episodes:", EPISODES)
print("Average score:", float(np.mean(scores)))
print("Std dev:", float(np.std(scores)))
print("Best score:", float(np.max(scores)))
print("Worst score:", float(np.min(scores)))

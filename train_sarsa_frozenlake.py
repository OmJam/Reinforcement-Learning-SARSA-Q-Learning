import gymnasium as gym
import random
import numpy as np

from auxFunctions_frozenlake import (
    createQTableFrozenLake,
    maxActionFrozenLake,
    save_qtable,
)

env = gym.make("FrozenLake-v1", is_slippery=True)

Q = createQTableFrozenLake(env)

# Hyperparameters (baseline FrozenLake)
alpha = 0.1
gamma = 0.99
epsilon = 1.0
episodes = 100000

total_score = np.zeros(episodes)

for i in range(episodes):
    observation, info = env.reset()
    state = observation  # integer

    if i % 1000 == 0:
        print(
            f"episode: {i}, score: {total_score[i-1] if i > 0 else 0}, epsilon: {epsilon:0.3f}"
        )

    # choose initial action (epsilon-greedy)
    if random.uniform(0, 1) < epsilon:
        action = env.action_space.sample()
    else:
        action = maxActionFrozenLake(Q, state)

    done = False
    score = 0.0

    while not done:
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # choose next action using SAME epsilon-greedy policy (SARSA)
        if random.uniform(0, 1) < epsilon:
            next_action = env.action_space.sample()
        else:
            next_action = maxActionFrozenLake(Q, next_state)

        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * Q[next_state, next_action] - Q[state, action]
        )

        state, action = next_state, next_action
        score += reward

    total_score[i] = score
    epsilon = epsilon - 3 / episodes if epsilon > 0.01 else 0.01

save_qtable(Q, "Q-table-SARSA-FrozenLake")

print("\n=== FrozenLake SARSA Summary ===")
print("Average last 1000 episodes:", total_score[-1000:].mean())
print("Average last 100 episodes:", total_score[-100:].mean())
print("Success rate last 1000 episodes:", total_score[-1000:].mean())
print("Success rate last 100 episodes:", total_score[-100:].mean())

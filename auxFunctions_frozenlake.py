import numpy as np
import pickle


def createQTableFrozenLake(env):
    """Q-table as a numpy array: shape (num_states, num_actions)."""
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    return np.zeros((n_states, n_actions))


def maxActionFrozenLake(Q, state: int) -> int:
    return int(np.argmax(Q[state]))


def save_qtable(Q, name: str):
    with open(f"{name}.pkl", "wb") as f:
        pickle.dump(Q, f)


def load_qtable(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

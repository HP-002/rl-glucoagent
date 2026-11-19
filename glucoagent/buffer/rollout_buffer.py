import numpy as np


class RolloutBuffer:
    """Stores the last few steps of several environments for on-policy training.

    Each push holds one step of every environment. After the update, the buffer
    is cleared as the old steps came from an older policy.
    """

    def __init__(self):
        self.reset()

    def push(self, states, actions, rewards, next_states, terminated, done):
        """Adds one step of every environment. Every argument has one row per environment.

        Args:
            states: States before the step
            actions: Actions taken
            rewards: Rewards received
            next_states: States after the step
            terminated: 1 if the episode ended in a terminal state, else 0
            done: 1 if the episode ended (terminated or truncated), else 0
        """
        self.states.append(np.asarray(states, dtype=np.float32))
        self.actions.append(np.asarray(actions, dtype=np.int64))
        self.rewards.append(np.asarray(rewards, dtype=np.float32))
        self.next_states.append(np.asarray(next_states, dtype=np.float32))
        self.terminated.append(np.asarray(terminated, dtype=np.float32))
        self.done.append(np.asarray(done, dtype=np.float32))

    def get(self):
        """Returns all the stored steps as arrays of shape (steps, environments, ...)"""
        return (np.stack(self.states),
                np.stack(self.actions),
                np.stack(self.rewards),
                np.stack(self.next_states),
                np.stack(self.terminated),
                np.stack(self.done))

    def __len__(self):
        """Returns the number of steps in the buffer"""
        return len(self.states)

    def reset(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.terminated = []
        self.done = []

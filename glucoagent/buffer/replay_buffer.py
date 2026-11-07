import numpy as np

from collections import deque, namedtuple

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'terminated'))

class ReplayMemory:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.memory = deque([], maxlen=capacity)
        self.seed = seed
        self.rng = np.random.default_rng(seed=seed)

    def push(self, *args):
        """Adds the Transition to the memory. Memory is acts as a FIFO Queue."""
        self.memory.append(Transition(*args))
    
    def sample(self, batch_size):
        """Randomly samples `batch_size` items from memory."""
        idx = self.rng.choice(len(self.memory), batch_size, replace=False)
        return [self.memory[i] for i in idx]
    
    def __len__(self):
        """Returns the number of items in memory."""
        return len(self.memory)

    def reset(self, options):
        """Resets the memory and rng. Options can be `{"capacity", "seed"}`"""
        options = options or {}

        self.capacity = options.get("capacity", self.capacity)
        self.seed = options.get("seed", self.seed)

        self.memory = deque([], maxlen=self.capacity)
        self.rng = np.random.default_rng(seed=self.seed)
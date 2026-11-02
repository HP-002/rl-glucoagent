import random 
import numpy as np
import torch 
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque,namedtuple
from dataclasses import dataclass

class DQN: 
    def __init__(self):
        self.gamma= 0.99
        self.epsilon= 1.0
        self.epsilonmin= 0.05
        self.alpha= 0.0001
        self.buffersize= 100000
        self.batch_size= 64
        self.maxgradient= 10.0
        self.minreplaysize= 1000
        self.targetupdate= 10000
        self.epsilondecaysteps= 100000

class QNetwork(nn.Module):
    def __init__(self, n_inputs, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
        nn.Linear(n_inputs, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_actions),   
        )

    def forward(self, x):
        return self.net(x)
    
Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward', 'terminated'))
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
    def push(self, *args):
        self.memory.append(Transition(*args))
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    def __len__(self):
        return len(self.memory)



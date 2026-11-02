import random 
import numpy as np
import torch 
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque,namedtuple
import math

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

# reference: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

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

class DQN_agent: 
    def __init__(self, n_inputs, n_actions):
        self.initvalues= DQN()
        self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else
                    "cpu")
        self.policy_net= QNetwork(n_inputs,n_actions).to(self.device)
        self.target_net= QNetwork(n_inputs,n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer= optim.Adam(self.policy_net.parameters(), lr=self.initvalues.alpha)
        self.memory= ReplayMemory(self.initvalues.buffersize)
        self.n_actions=n_actions
        self.epsilon= self.initvalues.epsilon
        self.stepsdone=0
        self.updatecount=0
    
    def select_action(self, state): 
        sample = random.random()
        self.epsilon = self.initvalues.epsilonmin + (self.initvalues.epsilon - self.initvalues.epsilonmin) * math.exp(-1.0 * self.stepsdone / self.initvalues.epsilondecaysteps)
        self.stepsdone += 1
        #epsilon greedy
        if sample > self.epsilon:
            state= torch.as_tensor(state, device=self.device, dtype= torch.float32).unsqueeze(0)
            with torch.no_grad():
                return self.policy_net(state).max(1).indices.item()
        else:
            return random.randrange(self.n_actions)
        
    def optimize_model(self): 
        if len(self.memory) < max(self.initvalues.batch_size, self.initvalues.minreplaysize):
            return None
        
        transitions = self.memory.sample(self.initvalues.batch_size)
        batch = Transition(*zip(*transitions))
        states= torch.as_tensor(np.asarray(batch.state),device=self.device,dtype=torch.float32)
        actions= torch.as_tensor(batch.action,device=self.device,dtype=torch.long)
        rewards= torch.as_tensor(batch.reward,device=self.device,dtype=torch.float32)
        next_states= torch.as_tensor(np.asarray(batch.next_state),device=self.device,dtype=torch.float32)
        terminated= torch.as_tensor(batch.terminated,device=self.device,dtype=torch.float32)

        current_qvalues = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nextqval= self.target_net(next_states).max(1).values
            targetqval= rewards + (self.initvalues.gamma * nextqval * (1-terminated))
        
        loss= F.smooth_l1_loss(current_qvalues, targetqval)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), self.initvalues.maxgradient)
        self.optimizer.step()

        self.updatecount+=1
        if self.updatecount % self.initvalues.targetupdate==0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return loss.item()

    def savemodel(self,file_path): 
        torch.save(self.policy_net.state_dict(), file_path)

    def loadmodel(self, file_path): 
        self.policy_net.load_state_dict(torch.load(file_path))
        self.target_net.load_state_dict(self.policy_net.state_dict())







import random
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import math
from glucoagent.networks.q_network import QNetwork
from glucoagent.buffer.replay_buffer import Transition, ReplayMemory

# reference: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

class DQN:
    def __init__(self, 
                 n_inputs, 
                 n_actions):
        # Hyperparameters
        # TODO: Allow taking hyperparameters in the init function
        self.gamma= 0.99
        self.epsilon_initial= 1.0
        self.epsilon_min= 0.05
        self.alpha= 0.0001
        self.buffer_size= 100000
        self.batch_size= 64
        self.max_gradient= 10.0
        self.min_replay_size= 1000
        self.target_update= 10000
        self.epsilon_decay_steps= 100000

        # Device
        self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else
                    "cpu")

        # Networks
        # TODO: Take the layers as tuple in init function, in_features and out_features comes from the environment so take in init
        self.policy_net= QNetwork(n_inputs,n_actions).to(self.device)
        self.target_net= QNetwork(n_inputs,n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # TODO: Add option for "adam" or "sgd". Adam by default.
        self.optimizer= optim.Adam(self.policy_net.parameters(), lr=self.alpha)

        # TODO: Add loss with options "l1", "mse", and "huber"

        self.memory= ReplayMemory(self.buffer_size)

        self.n_actions=n_actions

        self.epsilon= self.epsilon_initial
        self.steps_done=0
        self.update_count=0

        self.seed = 42
        self.rng = np.random.default_rng(seed=self.seed)

    def select_action(self, state):
        self.epsilon = self.epsilon_min + (self.epsilon_initial - self.epsilon_min) * math.exp(-1.0 * self.steps_done / self.epsilon_decay_steps)
        self.steps_done += 1
        # epsilon greedy
        if self.rng.random() > self.epsilon:
            state= torch.as_tensor(state, device=self.device, dtype= torch.float32).unsqueeze(0)
            with torch.no_grad():
                return self.policy_net(state).max(1).indices.item()
        else:
            return random.randrange(self.n_actions) # TODO: Replace with rng

    def optimize_model(self):
        if len(self.memory) < max(self.batch_size, self.min_replay_size):
            return None

        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))
        states= torch.as_tensor(np.asarray(batch.state),device=self.device,dtype=torch.float32)
        actions= torch.as_tensor(batch.action,device=self.device,dtype=torch.long)
        rewards= torch.as_tensor(batch.reward,device=self.device,dtype=torch.float32)
        next_states= torch.as_tensor(np.asarray(batch.next_state),device=self.device,dtype=torch.float32)
        terminated= torch.as_tensor(batch.terminated,device=self.device,dtype=torch.float32)

        current_qvalues = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nextqval= self.target_net(next_states).max(1).values
            targetqval= rewards + (self.gamma * nextqval * (1-terminated))

        loss= F.smooth_l1_loss(current_qvalues, targetqval) # 
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), self.max_gradient)
        self.optimizer.step()

        self.update_count+=1
        if self.update_count % self.target_update==0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return loss.item()

    def savemodel(self,file_path):
        torch.save(self.policy_net.state_dict(), file_path)

    def loadmodel(self, file_path):
        self.policy_net.load_state_dict(torch.load(file_path))
        self.target_net.load_state_dict(self.policy_net.state_dict())

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from glucoagent.networks.q_network import QNetwork
from glucoagent.buffer.replay_buffer import Transition, ReplayMemory

# reference: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

class DQN:
    def __init__(self,
                 n_inputs,
                 n_actions,
                 hidden_layers=(128, 128),
                 gamma=0.99,
                 epsilon_initial=1.0,
                 epsilon_min=0.05,
                 alpha=0.0001,
                 buffer_size=100000,
                 batch_size=64,
                 max_gradient=10.0,
                 min_replay_size=1000,
                 target_update=10000,
                 epsilon_decay_rate=0.99,
                 optimizer="adam",
                 loss="huber",
                 agent_seed=42,
                 buffer_seed=42,
                 is_double=False):
        # Hyperparameters
        self.is_double= is_double
        self.gamma= gamma
        self.epsilon_initial= epsilon_initial
        self.epsilon_min= epsilon_min
        self.alpha= alpha
        self.buffer_size= buffer_size
        self.batch_size= batch_size
        self.max_gradient= max_gradient
        self.min_replay_size= min_replay_size
        self.target_update= target_update
        self.epsilon_decay_rate= epsilon_decay_rate

        # Device
        self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else
                    "cpu")

        # Networks
        self.policy_net= QNetwork(n_inputs,n_actions,hidden_layers).to(self.device)
        self.target_net= QNetwork(n_inputs,n_actions,hidden_layers).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        if optimizer == "sgd":
            self.optimizer= optim.SGD(self.policy_net.parameters(), lr=self.alpha)
        elif optimizer == "adam":
            self.optimizer= optim.Adam(self.policy_net.parameters(), lr=self.alpha)
        else:
            raise ValueError(f"optimizer must be 'adam' or 'sgd': {optimizer}")

        # Loss
        if loss == "l1":
            self.loss_fn= F.l1_loss
        elif loss == "mse":
            self.loss_fn= F.mse_loss
        elif loss == "huber":
            self.loss_fn= F.smooth_l1_loss
        else:
            raise ValueError(f"loss must be 'l1', 'mse', or 'huber': {loss}")

        # Experience Memory
        self.buffer_seed = buffer_seed
        self.memory= ReplayMemory(self.buffer_size, buffer_seed)

        self.n_actions=n_actions

        self.epsilon= self.epsilon_initial
        self.steps_done=0
        self.update_count=0
        self.target_syncs=0 # the number of times target network was synced with policy

        self.agent_seed = agent_seed
        self.rng = np.random.default_rng(seed=self.agent_seed)

    def update_epsilon(self):
        """Update epsilon."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay_rate)

    def select_action(self, state):
        self.steps_done += 1
        # epsilon greedy
        if self.rng.random() > self.epsilon:
            state= torch.as_tensor(state, device=self.device, dtype= torch.float32).unsqueeze(0)
            with torch.no_grad():
                return self.policy_net(state).max(1).indices.item()
        else:
            return int(self.rng.integers(self.n_actions))

    def reset(self):
            """Does nothing. Requirement for Policy class."""
            pass
    
    def act(self, obs, info=None):
        """Returns the Greedy action."""
        state = torch.as_tensor(np.asarray(obs), device=self.device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return self.policy_net(state).max(1).indices.item()

    def _get_batch(self):
        """Samples a batch from memory and returns it as tensors on the device."""
        batch = Transition(*zip(*self.memory.sample(self.batch_size)))
        states = torch.as_tensor(np.asarray(batch.state), device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(np.asarray(batch.action), device=self.device, dtype=torch.long)
        next_states = torch.as_tensor(np.asarray(batch.next_state), device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(np.asarray(batch.reward), device=self.device, dtype=torch.float32)
        terminated = torch.as_tensor(np.asarray(batch.terminated), device=self.device, dtype=torch.float32)
        return states, actions, next_states, rewards, terminated

    def _grad_norm(self):
        """Total L2 norm of the policy net gradients."""
        norms = [p.grad.detach().norm(2) for p in self.policy_net.parameters() if p.grad is not None]
        if not norms:
            return 0.0
        return torch.linalg.vector_norm(torch.stack(norms), 2).item()

    def optimize_model(self):
        """Runs one gradient step on a sampled batch.

        Returns:
            None if there is not enough memory to optimize yet, else a dict with
             - `loss`: loss of the batch
             - `q_mean`: mean Q(s, a) of the actions taken in the batch
             - `td_abs_mean`: mean absolute TD error |target - Q(s, a)|
             - `grad_norm`: total L2 norm of the gradients before clipping
        """
        if len(self.memory) < max(self.batch_size, self.min_replay_size):
            return None

        # Sample a batch of transitions
        states, actions, next_states, rewards, terminated = self._get_batch()

        # Q(s, a) for the actions that were actually taken
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.is_double:
                # Double DQN
                next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q_values = self.target_net(next_states).max(1).values
            target_q_values = rewards + self.gamma * next_q_values * (1 - terminated)

        # Calculate loss
        loss = self.loss_fn(q_values, target_q_values)

        # Optimize model
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = self._grad_norm()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), self.max_gradient)
        self.optimizer.step()

        self.update_count+=1
        if self.update_count % self.target_update==0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_syncs += 1

        return {
            "loss": loss.item(),
            "q_mean": q_values.mean().item(),
            "td_abs_mean": (target_q_values - q_values).abs().mean().item(),
            "grad_norm": grad_norm,
        }

    def savemodel(self, file_path):
        """Save the full agent state with both networks, optimizer, counters and RNG states.
        The replay memory contents are not saved."""
        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps_done": self.steps_done,
            "update_count": self.update_count,
            "target_syncs": self.target_syncs,
            "agent_rng": self.rng.bit_generator.state,
            "buffer_rng": self.memory.rng.bit_generator.state,
        }, file_path)

    def loadmodel(self, file_path):
        """Load a saved model."""
        state = torch.load(file_path, map_location=self.device)

        if "policy_net" not in state:   # Old weights-only format
            self.policy_net.load_state_dict(state)
            self.target_net.load_state_dict(state)
            return

        self.policy_net.load_state_dict(state["policy_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.epsilon = state["epsilon"]
        self.steps_done = state["steps_done"]
        self.update_count = state["update_count"]
        self.target_syncs = state["target_syncs"]
        self.rng.bit_generator.state = state["agent_rng"]
        self.memory.rng.bit_generator.state = state["buffer_rng"]

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

from glucoagent.networks.q_network import QNetwork

class A2C:
    def __init__(self, n_inputs, n_actions, hidden_layers=(128, 128), gamma=0.99, gae_lambda=0.95, normalize_advantage=True, init_action=None, init_bias=4.0, normalize_obs=False, alpha=0.0007, decay_updates=None, value_coef=0.5, entropy_coef=0.01, max_gradient=0.5, optimizer="adam", loss="huber", agent_seed=42):

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.normalize_advantage = normalize_advantage
        self.normalize_obs = normalize_obs
        if decay_updates is not None and decay_updates != "auto" and not isinstance(decay_updates, int):
            raise ValueError(f"decay_updates must be an int, 'auto', or None: {decay_updates}")
        self.decay_updates = decay_updates
        self.update_count = 0
        self.progress = 0.0  # used for "auto" decay_updates 
        self.alpha = alpha
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_gradient = max_gradient

        self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else
                    "cpu")

        # Networks: actor gives the probability of each action, critic gives the value of a state
        self.agent_seed = agent_seed
        torch.manual_seed(self.agent_seed)
        self.actor = QNetwork(n_inputs, n_actions, hidden_layers, "softmax").to(self.device)
        self.critic = QNetwork(n_inputs, 1, hidden_layers).to(self.device)

        # We start with a policy that prefers one action (for example basal only) so that early episodes last the whole day instead of ending after a few random large doses
        if init_action is not None:
            with torch.no_grad():
                self.actor.network[-2].bias[init_action] = init_bias
        parameters = list(self.actor.parameters()) + list(self.critic.parameters())

        # Optimizer
        if optimizer == "sgd":
            self.optimizer = optim.SGD(parameters, lr=self.alpha)
        elif optimizer == "adam":
            self.optimizer = optim.Adam(parameters, lr=self.alpha)
        else:
            raise ValueError(f"optimizer must be 'adam' or 'sgd': {optimizer}")

        # Loss of the critic
        if loss == "l1":
            self.loss_fn = F.l1_loss
        elif loss == "mse":
            self.loss_fn = F.mse_loss
        elif loss == "huber":
            self.loss_fn = F.smooth_l1_loss
        else:
            raise ValueError(f"loss must be 'l1', 'mse', or 'huber': {loss}")

        self.n_actions = n_actions

        # Running mean and variance of the observations (used when normalize_obs is True)
        self.obs_mean = torch.zeros(n_inputs, device=self.device)
        self.obs_var = torch.ones(n_inputs, device=self.device)
        self.obs_count = 1e-4

    def _update_obs_stats(self, batch):
        """Updates the running mean and variance with a batch of observations."""
        batch_count = batch.shape[0]
        delta = batch.mean(0) - self.obs_mean
        total = self.obs_count + batch_count
        self.obs_mean = self.obs_mean + delta * batch_count / total
        self.obs_var = (self.obs_var * self.obs_count + batch.var(0, unbiased=False) * batch_count
                        + delta ** 2 * self.obs_count * batch_count / total) / total
        self.obs_count = total

    def _normalize(self, x):
        """Scales every observation value by its running standard deviation. This makes rare values,
        like announced carbs that are zero most of the time, big enough for the network to notice."""
        if not self.normalize_obs:
            return x
        return torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10, 10)

    def select_action(self, state):
        """Samples an action from the policy"""
        state = torch.as_tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return Categorical(self.actor(self._normalize(state))).sample().item()

    def reset(self):
        pass

    def act(self, obs, info=None):
        """Returns the Greedy action"""
        state = torch.as_tensor(np.asarray(obs), device=self.device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return self.actor(self._normalize(state)).argmax(1).item()

    def _decay(self):
        """Goes linearly from 1 to 0 over `decay_updates` updates. It scales the learning rate (never below 10%)
        and the entropy bonus. It stays 1 if `decay_updates` is not set."""
        if self.decay_updates is None:
            return 1.0
        if self.decay_updates == "auto":
            return max(0.0, 1.0 - self.progress)
        return max(0.0, 1.0 - self.update_count / self.decay_updates)

    def _get_advantages(self, rewards, values, next_values, terminated, done):
        """Generalized advantage estimation. Looks at the real rewards of the next steps and
        at the critic's value of the state after them. `gae_lambda` sets how far it looks ahead:
        1 uses only the rewards until the end of the episode or rollout, 0 uses only the next step."""
        advantages = torch.zeros_like(rewards)
        future = torch.zeros_like(rewards[0])
        for t in reversed(range(len(rewards))):
            # Nothing is carried over from the next step if the episode ended here
            delta = rewards[t] + self.gamma * (1 - terminated[t]) * next_values[t] - values[t]
            future = delta + self.gamma * self.gae_lambda * (1 - done[t]) * future
            advantages[t] = future
        return advantages

    def optimize_model(self, rollout):
        """Runs one gradient step on a rollout. Returns the loss of the critic and the entropy of the policy"""
        tensors = []
        for x in rollout:
            tensors.append(torch.as_tensor(x, device=self.device))
        states, actions, rewards, next_states, terminated, done = tensors
        steps, n_envs = rewards.shape

        states = states.reshape(steps * n_envs, -1)
        next_states = next_states.reshape(steps * n_envs, -1)
        if self.normalize_obs:
            self._update_obs_stats(states)
        states = self._normalize(states)
        next_states = self._normalize(next_states)

        with torch.no_grad():
            values = self.critic(states).reshape(steps, n_envs)
            next_values = self.critic(next_states).reshape(steps, n_envs)
        advantages = self._get_advantages(rewards, values, next_values, terminated, done)
        returns = (advantages + values).reshape(-1)
        advantages = advantages.reshape(-1)
        if self.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dist = Categorical(self.actor(states))
        values = self.critic(states).squeeze(-1)

        policy_loss = -(dist.log_prob(actions.reshape(-1)) * advantages).mean()
        value_loss = self.loss_fn(values, returns)
        entropy = dist.entropy().mean()
        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * self._decay() * entropy

        for group in self.optimizer.param_groups:
            group["lr"] = self.alpha * max(0.1, self._decay())

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_gradient)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_gradient)
        self.optimizer.step()

        self.update_count += 1
        return value_loss.item(), entropy.item()

    def savemodel(self, file_path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "obs_mean": self.obs_mean, "obs_var": self.obs_var, "obs_count": self.obs_count}, file_path)

    def loadmodel(self, file_path):
        weights = torch.load(file_path, map_location=self.device)
        self.actor.load_state_dict(weights["actor"])
        self.critic.load_state_dict(weights["critic"])
        self.obs_mean = weights["obs_mean"].to(self.device)
        self.obs_var = weights["obs_var"].to(self.device)
        self.obs_count = weights["obs_count"]
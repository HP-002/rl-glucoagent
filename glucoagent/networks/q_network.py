import torch.nn as nn

# reference: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

# TODO: Make network creation dynamic by taking layers as input.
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

        # TODO: Allow output layer to have "softmax" or "linear" func

    def forward(self, x):
        return self.net(x)

import torch.nn as nn

# reference: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
# reference: https://discuss.pytorch.org/t/how-to-create-mlp-model-with-arbitrary-number-of-hidden-layers/13124

class QNetwork(nn.Module):
    """Fully connected network mapping observations to one output per action.

    Args:
        in_features: Size of the input vector.
        out_features: Size of the output vector.
        hidden_layers: Hidden layers followed by a ReLU.
        output_activation: Can be "linear" (for Q-values) or "softmax" (for probability distribution of actions).
    """

    def __init__(self, in_features, out_features, hidden_layers=(128, 128), output_activation="linear"):
        super().__init__()

        if output_activation != "linear" and output_activation != "softmax":
            raise ValueError(f"output_activation must be 'linear' or 'softmax': {output_activation}")

        self.in_features = in_features
        self.out_features = out_features
        self.hidden_layers = hidden_layers
        self.output_activation = output_activation

        layers = []

        for size in hidden_layers:
            layers.append(nn.Linear(in_features, size))
            layers.append(nn.ReLU())
            in_features = size

        layers.append(nn.Linear(in_features, out_features))
        if output_activation == "softmax":
            layers.append(nn.Softmax(dim=-1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

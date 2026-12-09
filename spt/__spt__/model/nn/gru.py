import torch
from torch import nn

from .. import neural


class GRU(nn.Module):

    def __init__(self, input_size: int, output_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

    def flatten_parameters(self):
        self.gru.flatten_parameters()


def __build(input_size, output_size, window=1, **params):
    return GRU(input_size, output_size, **params)


REGRESSION_MODELS = {
    'GRU:32:1': neural(__build, hidden_size=32, num_layers=1),
}
CLASSIFICATION_MODELS = REGRESSION_MODELS

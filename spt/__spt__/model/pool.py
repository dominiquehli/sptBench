from .nn.gru import GRU
from .nn.tcn import TCN
from .nn.mlp import MLP

MODELS = {
    'GRU:32:1': lambda input_size, output_size, window=1: GRU(input_size, output_size, 32, 1),
    'TCN:64-64:2:1-2': lambda input_size, output_size, window=1: TCN(input_size, output_size, [64, 64], 2, [1, 2]),
    'MLP:32-16': lambda input_size, output_size, window=1: MLP(input_size, output_size, window, (32, 16)),
    'MLP:64-32': lambda input_size, output_size, window=1: MLP(input_size, output_size, window, (64, 32)),
}

DEFAULT_MODELS = ['GRU:32:1', 'TCN:64-64:2:1-2']

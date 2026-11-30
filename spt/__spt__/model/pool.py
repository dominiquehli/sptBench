from .nn.gru import GRU
from .nn.tcn import TCN

MODELS = {
    'GRU:32:1': lambda input_size, output_size: GRU(input_size, output_size, 32, 1),
    'TCN:64-64:2:1-2': lambda input_size, output_size: TCN(input_size, output_size, [64, 64], 2, [1, 2]),
}

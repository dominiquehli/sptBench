from torch import nn


class MLP(nn.Sequential):

    def __init__(self, input_size, output_size, window, hidden):
        super().__init__(nn.Flatten(), nn.Linear(window * input_size, hidden[0]), nn.ReLU(),
                         nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], output_size))

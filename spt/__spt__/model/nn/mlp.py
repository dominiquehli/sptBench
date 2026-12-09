from torch import nn

from .. import neural


class MLP(nn.Sequential):

    def __init__(self, input_size, output_size, window, hidden):
        super().__init__(nn.Flatten(), nn.Linear(window * input_size, hidden[0]), nn.ReLU(),
                         nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], output_size))


def __build(input_size, output_size, window=1, **params):
    return MLP(input_size, output_size, window, **params)


REGRESSION_MODELS = {
    'MLP:32-16': neural(__build, hidden=(32, 16)),
    'MLP:64-32': neural(__build, hidden=(64, 32)),
}
CLASSIFICATION_MODELS = REGRESSION_MODELS

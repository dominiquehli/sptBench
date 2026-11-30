import torch.nn.functional as func
from torch import nn


class TCNBlock(nn.Module):

    def __init__(self, ch_in, ch_out, kernel, dilation):
        super().__init__()
        padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(ch_in, ch_out, kernel,
                              padding=padding,
                              dilation=dilation)
        self.chomp = nn.Identity()
        self.net = nn.Sequential(self.conv, nn.ReLU(), nn.Conv1d(ch_out, ch_out, 1))
        self.downsample = nn.Conv1d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):
        # x: (B, C, T)
        out = self.net(x)
        res = self.downsample(x)
        out = out[..., :x.size(-1)]
        return func.relu(out + res)


class TCN(nn.Module):

    def __init__(self, input_size: int, output_size: int, num_channels: list[int], kernel_size: int, dilations: list[int]):
        super().__init__()
        layers = []
        chs = [input_size] + num_channels
        for i in range(len(num_channels)):
            layers.append(TCNBlock(chs[i], chs[i + 1], kernel_size, dilations[i]))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        # x: (B, T, F) -> (B, F, T)
        x = x.transpose(1, 2)
        y = self.tcn(x)
        y = y[..., -1]  # (B, C)
        return self.fc(y)

    def flatten_parameters(self):
        pass

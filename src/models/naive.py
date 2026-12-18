"""Zero-parameter Seasonal Naive baseline: repeats the last 24 observed hours."""

import torch
from torch import nn


class RepeatLastDay(nn.Module):
    def __init__(self, horizon: int):
        super().__init__()
        self.register_buffer("indices", torch.arange(horizon) % 24)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs[:, -24:, :].index_select(1, self.indices)

"""Question 1 Baseline: 2-Layer Encoder-Decoder LSTM for multivariate forecasting."""

import math

import torch
from torch import nn

from src.data import VARIABLES


def sinusoidal_encoding(length: int, dim: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


class LSTMForecaster(nn.Module):
    """2-layer Encoder-Decoder LSTM with horizon positional queries (422,023 params)."""

    def __init__(self, horizon: int, *, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2, step_dim: int = 32):
        super().__init__()
        self.horizon = horizon
        self.num_vars = len(VARIABLES)
        self.encoder = nn.LSTM(
            input_size=self.num_vars,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=self.num_vars + step_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, self.num_vars)
        self.register_buffer("step_pe", sinusoidal_encoding(horizon, step_dim).unsqueeze(0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, (hidden, cell) = self.encoder(inputs)
        last_obs = inputs[:, -1:, :].expand(-1, self.horizon, -1)
        step_pe = self.step_pe.expand(inputs.shape[0], -1, -1)
        dec_outputs, _ = self.decoder(torch.cat([last_obs, step_pe], dim=-1), (hidden, cell))
        return self.output(self.dropout(self.norm(dec_outputs)))

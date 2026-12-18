"""Question 2 Baseline: Standard Encoder-Decoder Transformer with generative decoding."""

import torch
from torch import nn

from src.data import HISTORY, VARIABLES
from src.models.lstm import sinusoidal_encoding


class TransformerForecaster(nn.Module):
    """2-layer Encoder + 1-layer Decoder Transformer (467,207 params)."""

    def __init__(
        self,
        horizon: int,
        *,
        hidden_size: int = 128,
        heads: int = 4,
        enc_layers: int = 2,
        dec_layers: int = 1,
        feedforward_multiplier: int = 2,
        dropout: float = 0.2,
        label_len: int = 48,
    ):
        super().__init__()
        self.horizon = horizon
        self.label_len = label_len
        self.num_vars = len(VARIABLES)

        self.enc_embedding = nn.Linear(self.num_vars, hidden_size)
        self.dec_embedding = nn.Linear(self.num_vars, hidden_size)
        self.emb_dropout = nn.Dropout(dropout)
        self.register_buffer("pos_encoding", sinusoidal_encoding(HISTORY + horizon, hidden_size).unsqueeze(0))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=hidden_size * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=enc_layers, norm=nn.LayerNorm(hidden_size), enable_nested_tensor=False
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=hidden_size * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers, norm=nn.LayerNorm(hidden_size))
        self.output = nn.Linear(hidden_size, self.num_vars)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        enc_x = self.emb_dropout(self.enc_embedding(inputs) + self.pos_encoding[:, :HISTORY, :])
        memory = self.encoder(enc_x)

        dec_prefix = inputs[:, -self.label_len :, :]
        dec_placeholder = inputs.mean(dim=1, keepdim=True).expand(-1, self.horizon, -1)
        dec_raw = torch.cat([dec_prefix, dec_placeholder], dim=1)
        dec_pos = self.pos_encoding[:, HISTORY - self.label_len : HISTORY + self.horizon, :]
        dec_x = self.emb_dropout(self.dec_embedding(dec_raw) + dec_pos)

        decoded = self.decoder(dec_x, memory)
        return self.output(decoded[:, -self.horizon :, :])

"""Model registry for Q1 (LSTM), Q2 (Transformer), Seasonal Naive, and Q3 (CircWaveNet)."""

from src.models.circwavenet import CircWaveNet, ValueSlopeLoss
from src.models.lstm import LSTMForecaster
from src.models.naive import RepeatLastDay
from src.models.transformer import TransformerForecaster

__all__ = [
    "LSTMForecaster",
    "TransformerForecaster",
    "RepeatLastDay",
    "CircWaveNet",
    "ValueSlopeLoss",
]

"""Small GRU forecaster used by the hydrological baseline experiment."""
from __future__ import annotations

import torch
from torch import nn


class GRUForecaster(nn.Module):
    def __init__(self, num_series: int, horizon: int, hidden_size: int = 32, layers: int = 1, embedding_size: int = 8, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(num_series, embedding_size)
        self.gru = nn.GRU(2 + embedding_size, hidden_size, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, inputs: torch.Tensor, series_index: torch.Tensor) -> torch.Tensor:
        embedding = self.embedding(series_index).unsqueeze(1).expand(-1, inputs.shape[1], -1)
        output, _ = self.gru(torch.cat([inputs, embedding], dim=-1))
        return self.head(output[:, -1, :])

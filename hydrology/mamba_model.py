"""A small pure-PyTorch selective state-space forecaster.

The recurrence is the Mamba-style selective part: input-dependent delta, B, and
C parameters control a diagonal state-space update at every time step. It does
not depend on the unavailable ``mamba_ssm`` package and is intentionally kept
small for the project's CPU environment.
"""
from __future__ import annotations

import torch
from torch import nn


class SelectiveSSMBlock(nn.Module):
    def __init__(self, input_size: int, inner_size: int = 32, state_size: int = 16):
        super().__init__()
        self.inner_size = inner_size
        self.state_size = state_size
        self.in_proj = nn.Linear(input_size, inner_size * 2)
        self.param_proj = nn.Linear(inner_size, 1 + 2 * state_size)
        self.log_a = nn.Parameter(torch.zeros(inner_size, state_size))
        self.skip = nn.Parameter(torch.ones(inner_size))
        self.out_proj = nn.Linear(inner_size, inner_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        projected, gate = self.in_proj(inputs).chunk(2, dim=-1)
        projected = torch.tanh(projected)
        gate = torch.sigmoid(gate)
        params = self.param_proj(projected)
        delta_raw, b, c = params.split([1, self.state_size, self.state_size], dim=-1)
        delta = torch.nn.functional.softplus(delta_raw) + 1e-4
        a = torch.exp(self.log_a).unsqueeze(0)
        state = torch.zeros(inputs.shape[0], self.inner_size, self.state_size, device=inputs.device, dtype=inputs.dtype)
        outputs = []
        for t in range(inputs.shape[1]):
            decay = torch.exp(-delta[:, t].unsqueeze(-1) * a)
            state = decay * state + delta[:, t].unsqueeze(-1) * b[:, t].unsqueeze(1) * projected[:, t].unsqueeze(-1)
            y = (state * c[:, t].unsqueeze(1)).sum(dim=-1) + self.skip.unsqueeze(0) * projected[:, t]
            outputs.append(y)
        return self.out_proj(torch.stack(outputs, dim=1) * gate)


class MambaForecaster(nn.Module):
    """Separate-task, station/district-aware 30-to-7 forecaster."""

    def __init__(self, num_series: int, horizon: int = 7, inner_size: int = 32, state_size: int = 16, embedding_size: int = 8):
        super().__init__()
        self.embedding = nn.Embedding(num_series, embedding_size)
        self.ssm = SelectiveSSMBlock(2 + embedding_size, inner_size, state_size)
        self.head = nn.Linear(inner_size, horizon)

    def forward(self, inputs: torch.Tensor, series_index: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(series_index).unsqueeze(1).expand(-1, inputs.shape[1], -1)
        encoded = self.ssm(torch.cat([inputs, emb], dim=-1))
        return self.head(encoded[:, -1, :])

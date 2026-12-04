from __future__ import annotations

import torch
import torch.nn as nn


class TokenReadout(nn.Module):
    """Concatenate attention, mean, and max pooling of channel-patch tokens."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.output_dim = 3 * hidden_dim
        self.token_score = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        flat = tokens.flatten(start_dim=1, end_dim=2)
        attention = torch.softmax(self.token_score(flat).squeeze(-1), dim=-1)
        return torch.cat([
            torch.sum(flat * attention.unsqueeze(-1), dim=1),
            flat.mean(dim=1),
            flat.max(dim=1).values,
        ], dim=-1)

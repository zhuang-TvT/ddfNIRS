from __future__ import annotations

import torch
import torch.nn as nn


class LowRankExpertBank(nn.Module):
    """Shared low-rank residual expert bank used for local patch adaptation."""

    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        expert_rank: int,
        dropout: float,
    ) -> None:
        super().__init__()
        input_dim = int(input_dim)
        self.num_experts = int(max(1, num_experts))
        rank = int(expert_rank) if int(expert_rank) > 0 else min(4 * input_dim, 1024)
        self.low_rank_norm = nn.LayerNorm(input_dim)
        self.low_rank_down = nn.Linear(input_dim, rank, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(rank),
                    nn.Linear(rank, rank),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(rank, rank),
                    nn.Dropout(dropout),
                )
                for _ in range(self.num_experts)
            ]
        )
        self.low_rank_up = nn.Linear(rank, input_dim, bias=False)

    def forward(self, z_patch: torch.Tensor, expert_affinity: torch.Tensor) -> torch.Tensor:
        if expert_affinity.size(-1) != self.num_experts:
            raise ValueError(f"Expected {self.num_experts} expert gates, got {expert_affinity.size(-1)}.")
        latent = self.low_rank_down(self.low_rank_norm(z_patch))
        expert_deltas = torch.stack([expert(latent) for expert in self.experts], dim=-2)
        mixed_delta = torch.sum(expert_affinity.unsqueeze(-1) * expert_deltas, dim=-2)
        return z_patch + self.low_rank_up(mixed_delta)

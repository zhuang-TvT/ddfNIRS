from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import _off_diagonal


class PatternConditionedRouter(nn.Module):
    """Top-m prototype retrieval followed by pattern-conditioned experts."""

    def __init__(
        self,
        input_dim: int,
        num_patterns: int,
        num_experts: int,
        router_dim: int = 256,
        temperature: float = 1.0,
        dropout: float = 0.0,
        top_m: int = 3,
    ) -> None:
        super().__init__()
        input_dim = int(input_dim)
        self.num_patterns = int(max(1, num_patterns))
        num_experts = int(max(1, num_experts))
        self.router_dim = int(max(1, router_dim))
        self.temperature = float(max(temperature, 1e-6))
        self.top_m = int(max(1, top_m))

        self.patch_proj = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, self.router_dim))
        pattern_tokens = F.normalize(torch.randn(self.num_patterns, self.router_dim), dim=-1)
        self.pattern_tokens = nn.Parameter(pattern_tokens)
        self.token_proj = nn.Linear(self.router_dim, self.router_dim, bias=False)
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(self.router_dim),
            nn.Linear(self.router_dim, self.router_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.router_dim, num_experts),
        )
        self.dropout = nn.Dropout(dropout)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Older full-model checkpoints include an unused router tensor.
        state_dict.pop(prefix + "static_expert_logits", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _token_losses(self) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = F.normalize(self.pattern_tokens, dim=-1)
        gram = torch.matmul(tokens, tokens.t())
        loss_token_orth = _off_diagonal(gram).pow(2).mean() if self.num_patterns > 1 else gram.new_zeros(())
        loss_token_norm = (self.pattern_tokens.norm(dim=-1) - 1.0).pow(2).mean()
        return loss_token_norm, loss_token_orth

    def forward(
        self, z_patch: torch.Tensor, return_aux: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        patch_q = self.dropout(self.patch_proj(z_patch))
        token_k = self.token_proj(self.pattern_tokens)
        scores = torch.einsum("bpr,kr->bpk", patch_q, token_k) / math.sqrt(float(self.router_dim))
        pattern_logits = scores / self.temperature
        # The dense affinities train dictionary usage. The gate uses the top-m entries.
        full_affinity = torch.softmax(pattern_logits, dim=-1) if return_aux else None
        top_values, top_indices = torch.topk(
            pattern_logits, k=min(self.top_m, self.num_patterns), dim=-1,
        )
        top_weights = torch.softmax(top_values, dim=-1)
        top_tokens = token_k[top_indices]
        context = torch.sum(top_weights.unsqueeze(-1) * top_tokens, dim=-2)
        expert_affinity = torch.softmax(self.gate_mlp(context) / self.temperature, dim=-1)
        if full_affinity is None:
            return expert_affinity, None
        return expert_affinity, (full_affinity, *self._token_losses())

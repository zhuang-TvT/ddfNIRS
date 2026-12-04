from __future__ import annotations

import torch
import torch.nn as nn

from .experts import LowRankExpertBank
from .router import PatternConditionedRouter
from .utils import patch_tokens_to_vectors, patch_vectors_to_tokens


class _PrototypeExpertSpace(nn.Module):
    """Apply dictionary-conditioned experts to each local patch."""

    def __init__(
        self,
        router_input_dim: int,
        num_channels: int,
        hidden_dim: int,
        num_patterns: int,
        expert_rank: int,
        dropout: float,
        num_experts: int,
        router_dim: int,
        router_temperature: float,
        pattern_top_m: int,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.router = PatternConditionedRouter(
            input_dim=router_input_dim,
            num_patterns=num_patterns,
            num_experts=num_experts,
            router_dim=router_dim,
            temperature=router_temperature,
            dropout=dropout,
            top_m=pattern_top_m,
        )
        self.experts = LowRankExpertBank(num_channels * hidden_dim, num_experts, expert_rank, dropout)

    def _apply_space(
        self, expert_input: torch.Tensor, router_input: torch.Tensor, return_aux: bool,
    ):
        expert_affinity, routing = self.router(router_input, return_aux=return_aux)
        out_patch = self.experts(expert_input, expert_affinity)
        tokens = patch_vectors_to_tokens(out_patch, self.num_channels, self.hidden_dim)
        if routing is None:
            return tokens, None
        affinity, norm_loss, orth_loss = routing
        return tokens, (affinity, norm_loss + orth_loss)


class PatternSpace(_PrototypeExpertSpace):
    """Space conditioned on one hemoglobin view."""

    def __init__(self, num_channels: int, hidden_dim: int, **options) -> None:
        super().__init__(num_channels * hidden_dim, num_channels, hidden_dim, **options)

    def forward(self, tokens: torch.Tensor, return_aux: bool = False):
        patches = patch_tokens_to_vectors(tokens)
        return self._apply_space(patches, patches, return_aux)


class PairedCommonPatternSpace(_PrototypeExpertSpace):
    """Use both views to retrieve patterns and build the input to the experts."""

    def __init__(self, num_channels: int, hidden_dim: int, **options) -> None:
        super().__init__(2 * num_channels * hidden_dim, num_channels, hidden_dim, **options)
        self.expert_concat_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        with torch.no_grad():
            eye = 0.5 * torch.eye(hidden_dim)
            self.expert_concat_proj.weight[:, :hidden_dim].copy_(eye)
            self.expert_concat_proj.weight[:, hidden_dim:].copy_(eye)
            self.expert_concat_proj.bias.zero_()

    def forward(self, z_hbo: torch.Tensor, z_hbr: torch.Tensor, return_aux: bool = False):
        hbo_patch = patch_tokens_to_vectors(z_hbo)
        hbr_patch = patch_tokens_to_vectors(z_hbr)
        projected_tokens = self.expert_concat_proj(torch.cat([z_hbo, z_hbr], dim=-1))
        return self._apply_space(
            patch_tokens_to_vectors(projected_tokens),
            torch.cat([hbo_patch, hbr_patch], dim=-1),
            return_aux,
        )


class DomainPatternSpaces(nn.Module):
    """One joint space and two single-view spaces for a single domain."""

    def __init__(self, **options) -> None:
        super().__init__()
        self.common_space = PairedCommonPatternSpace(**options)
        self.hbo_private_space = PatternSpace(**options)
        self.hbr_private_space = PatternSpace(**options)

    def forward(self, z_hbo: torch.Tensor, z_hbr: torch.Tensor, return_aux: bool = False):
        common, common_aux = self.common_space(z_hbo, z_hbr, return_aux=return_aux)
        hbo, hbo_aux = self.hbo_private_space(z_hbo, return_aux=return_aux)
        hbr, hbr_aux = self.hbr_private_space(z_hbr, return_aux=return_aux)
        streams = (common, hbo, hbr)
        if not return_aux:
            return streams, None
        affinities, geometry = zip(common_aux, hbo_aux, hbr_aux)
        return streams, {
            "affinities": affinities,
            "geometry_loss": sum(geometry, z_hbo.new_zeros(())),
        }

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or x.size(0) != x.size(1):
        raise ValueError(f"Expected square 2D tensor, got {tuple(x.shape)}.")
    n = x.size(0)
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _batch_normalize(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (z - z.mean(dim=0, keepdim=True)) / (z.std(dim=0, unbiased=False, keepdim=True) + eps)


def _pool_tokens(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.mean(dim=(1, 2))


def patch_count(seq_len: int, patch_len: int, patch_stride: int, use_padding: bool) -> int:
    count = int((seq_len - patch_len) / patch_stride + 1)
    return count + int(use_padding)


def make_view_adapter(hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, 2 * hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(2 * hidden_dim, hidden_dim),
        nn.Dropout(dropout),
    )


def patch_tokens_to_vectors(tokens: torch.Tensor) -> torch.Tensor:
    batch_size, num_channels, num_patches, hidden_dim = tokens.shape
    return tokens.permute(0, 2, 1, 3).reshape(batch_size, num_patches, num_channels * hidden_dim)


def patch_vectors_to_tokens(vectors: torch.Tensor, num_channels: int, hidden_dim: int) -> torch.Tensor:
    batch_size, num_patches, _ = vectors.shape
    return vectors.reshape(batch_size, num_patches, num_channels, hidden_dim).permute(0, 2, 1, 3)


def corr_penalty(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.size(0) < 2:
        return a.new_zeros(())
    a_norm = _batch_normalize(_pool_tokens(a))
    b_norm = _batch_normalize(_pool_tokens(b))
    cov = torch.matmul(a_norm.t(), b_norm) / a.size(0)
    return cov.pow(2).mean()


def affinity_load_balance(affinity: torch.Tensor) -> torch.Tensor:
    """KL divergence from uniform usage to the mean dense patch affinity."""
    if affinity.size(-1) <= 1:
        return affinity.new_zeros(())
    usage = affinity.mean(dim=(0, 1))
    usage = usage / usage.sum(dim=-1).clamp_min(1e-8)
    usage_safe = usage.clamp_min(1e-8)
    target_prob = 1.0 / float(affinity.size(-1))
    target = torch.full_like(usage_safe, target_prob)
    return torch.sum(target * (math.log(target_prob) - usage_safe.log()), dim=-1)


def domain_load_balance(affinities: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.stack([affinity_load_balance(affinity) for affinity in affinities]).mean()

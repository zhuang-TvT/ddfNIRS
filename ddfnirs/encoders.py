from __future__ import annotations

import torch
import torch.nn as nn

class TimeEncoder(nn.Module):
    """Transformer encoder over patch tokens for each channel independently."""

    def __init__(self, hidden_dim: int, ffn_dim: int, num_heads: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("The temporal encoder requires at least one Transformer layer.")
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, num_patches, hidden_dim = tokens.shape
        flat = tokens.reshape(batch_size * num_channels, num_patches, hidden_dim)
        encoded = self.encoder(flat)
        return encoded.reshape(batch_size, num_channels, num_patches, hidden_dim)

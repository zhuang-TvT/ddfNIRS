from __future__ import annotations

import torch
import torch.nn as nn

from .utils import make_view_adapter, patch_count


class _TwoViewPatchBase(nn.Module):
    """Shared patch extraction and view embeddings."""

    def __init__(
        self,
        num_channels: int,
        seq_len: int,
        patch_len: int,
        patch_stride: int,
        hidden_dim: int,
        use_patch_padding: bool,
    ) -> None:
        super().__init__()
        if not (0 < patch_len <= seq_len and patch_stride > 0):
            raise ValueError("The patch length and stride must be positive, and a patch must fit the input.")
        self.num_channels = num_channels
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.hidden_dim = hidden_dim
        self.padding = nn.ReplicationPad1d((0, patch_stride)) if use_patch_padding else nn.Identity()
        self.num_patches = patch_count(seq_len, patch_len, patch_stride, use_patch_padding)

    def _init_view_tail(self, dropout: float) -> None:
        self.hbo_adapter = make_view_adapter(self.hidden_dim, dropout)
        self.hbr_adapter = make_view_adapter(self.hidden_dim, dropout)
        self.patch_pos = nn.Parameter(torch.randn(1, 1, self.num_patches, self.hidden_dim) * 0.02)
        self.channel_embed = nn.Parameter(torch.randn(1, self.num_channels, 1, self.hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (2, self.num_channels, self.seq_len):
            raise ValueError(f"Expected x [B,2,{self.num_channels},{self.seq_len}], got {tuple(x.shape)}.")
        batch_size = x.shape[0]
        x = x.reshape(batch_size * 2 * self.num_channels, 1, self.seq_len)
        x = self.padding(x).reshape(batch_size, 2, self.num_channels, -1)
        return x.unfold(dimension=-1, size=self.patch_len, step=self.patch_stride)


class DualViewPatchTokenizer(_TwoViewPatchBase):
    """Embed raw temporal patches of HbO and HbR."""

    def __init__(self, *, dropout: float, **patch_options) -> None:
        super().__init__(**patch_options)
        self.patch_proj = nn.Linear(self.patch_len, self.hidden_dim)
        self._init_view_tail(dropout)

    def _embed_view(self, patches: torch.Tensor, adapter: nn.Module) -> torch.Tensor:
        tokens = self.patch_proj(patches)
        tokens = tokens + adapter(tokens)
        tokens = tokens + self.patch_pos[:, :, : tokens.size(2)]
        tokens = tokens + self.channel_embed[:, : tokens.size(1)]
        return self.dropout(self.norm(tokens))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self._patchify(x)
        return self._embed_view(patches[:, 0], self.hbo_adapter), self._embed_view(patches[:, 1], self.hbr_adapter)


class DFTShapeFrequencyEncoder(_TwoViewPatchBase):
    """Embed real and imaginary parts of the first non-DC local DFT bins."""

    def __init__(self, *, num_coeffs: int, dropout: float, **patch_options) -> None:
        super().__init__(**patch_options)
        if not 1 <= num_coeffs <= self.patch_len // 2:
            raise ValueError("The requested number of DFT coefficients exceeds the non-DC bins.")
        self.register_buffer("freq_bin_ids", torch.arange(1, 1 + num_coeffs, dtype=torch.long), persistent=False)
        coeff_dim = 2 * num_coeffs
        self.coeff_proj = nn.Sequential(
            nn.LayerNorm(coeff_dim),
            nn.Linear(coeff_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self._init_view_tail(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.fft.rfft(self._patchify(x), dim=-1, norm="ortho")
        spec = spec.index_select(dim=-1, index=self.freq_bin_ids)
        tokens = self.coeff_proj(torch.cat([spec.real, spec.imag], dim=-1))
        tokens = tokens + self.patch_pos[:, :, : tokens.size(3), :].unsqueeze(1)
        tokens = tokens + self.channel_embed.unsqueeze(1)
        hbo, hbr = tokens[:, 0], tokens[:, 1]
        hbo = hbo + self.hbo_adapter(hbo)
        hbr = hbr + self.hbr_adapter(hbr)
        return self.dropout(self.norm(hbo)), self.dropout(self.norm(hbr))

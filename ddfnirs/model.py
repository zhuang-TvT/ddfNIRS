from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import TimeEncoder
from .readout import TokenReadout
from .spaces import DomainPatternSpaces
from .tokenizers import DFTShapeFrequencyEncoder, DualViewPatchTokenizer
from .utils import corr_penalty, domain_load_balance


class DDFNIRS(nn.Module):
    """Classify paired HbO/HbR signals of shape [batch, 2, channels, samples]."""

    def __init__(
        self,
        num_classes: int,
        num_channels: int,
        seq_len: int,
        patch_len: int,
        patch_stride: int,
        hidden_dim: int,
        ffn_dim: int,
        num_heads: int,
        num_layers: int,
        num_patterns: int,
        expert_hidden_dim: int,
        num_experts: int,
        dropout: float,
        use_patch_padding: bool,
        router_dim: int,
        router_temperature: float,
        pattern_top_m: int,
        dft_num_coeffs: int,
    ) -> None:
        super().__init__()
        patch_options = dict(
            num_channels=num_channels,
            seq_len=seq_len,
            patch_len=patch_len,
            patch_stride=patch_stride,
            hidden_dim=hidden_dim,
            use_patch_padding=use_patch_padding,
        )
        self.tokenizer = DualViewPatchTokenizer(dropout=dropout, **patch_options)
        self.time_encoder = TimeEncoder(hidden_dim, ffn_dim, num_heads, num_layers, dropout)
        self.freq_encoder = DFTShapeFrequencyEncoder(
            num_coeffs=dft_num_coeffs, dropout=dropout, **patch_options,
        )

        space_options = dict(
            num_channels=num_channels,
            hidden_dim=hidden_dim,
            num_patterns=num_patterns,
            expert_rank=expert_hidden_dim,
            dropout=dropout,
            num_experts=num_experts,
            router_dim=router_dim,
            router_temperature=router_temperature,
            pattern_top_m=pattern_top_m,
        )
        self.time_pattern_spaces = DomainPatternSpaces(**space_options)
        self.freq_pattern_spaces = DomainPatternSpaces(**space_options)
        self.readout = TokenReadout(hidden_dim)
        classifier_dim = 3 * self.readout.output_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_dim),
            nn.Linear(classifier_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, num_classes),
        )

    def _regularizers(self, time_spaces, freq_spaces, time_aux, freq_aux) -> dict[str, torch.Tensor]:
        zero = time_aux["geometry_loss"].new_zeros(())
        common_terms, specific_terms = [], []
        for common, hbo, hbr in (time_spaces, freq_spaces):
            common_terms.extend((corr_penalty(common, hbo), corr_penalty(common, hbr)))
            specific_terms.append(corr_penalty(hbo, hbr))
        loss_orth = sum(common_terms, zero)
        loss_private = sum(specific_terms, zero)
        loss_router = sum((time_aux["geometry_loss"], freq_aux["geometry_loss"]), zero)
        load_losses = [domain_load_balance(aux["affinities"]) for aux in (time_aux, freq_aux)]
        return {
            "loss_orth": loss_orth,
            "loss_private": loss_private,
            "loss_router": loss_router,
            "loss_load_balance": torch.stack(load_losses).mean(),
        }

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        """Return logits and, when requested, the four training penalties."""
        hbo_time, hbr_time = self.tokenizer(x)
        time_spaces, time_aux = self.time_pattern_spaces(
            self.time_encoder(hbo_time), self.time_encoder(hbr_time), return_aux=return_aux,
        )
        time_sig = [self.readout(tokens) for tokens in time_spaces]

        hbo_freq, hbr_freq = self.freq_encoder(x)
        freq_spaces, freq_aux = self.freq_pattern_spaces(hbo_freq, hbr_freq, return_aux=return_aux)
        freq_sig = [self.readout(tokens) for tokens in freq_spaces]

        fused = [0.5 * (time + freq) for time, freq in zip(time_sig, freq_sig)]
        logits = self.classifier(torch.cat(fused, dim=-1))
        if not return_aux:
            return logits
        return logits, self._regularizers(time_spaces, freq_spaces, time_aux, freq_aux)

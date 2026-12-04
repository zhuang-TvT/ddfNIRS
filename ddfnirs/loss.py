from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DDFNIRSLoss(nn.Module):
    """Weighted cross-entropy and the four regularizers used in the paper."""

    def __init__(
        self,
        class_weight: torch.Tensor,
        lambda_orth: float,
        lambda_private: float,
        lambda_router: float,
        lambda_load_balance: float,
        label_smoothing: float,
    ) -> None:
        super().__init__()
        self.lambda_orth = lambda_orth
        self.lambda_private = lambda_private
        self.lambda_router = lambda_router
        self.lambda_load_balance = lambda_load_balance
        self.label_smoothing = label_smoothing
        self.register_buffer("class_weight", torch.as_tensor(class_weight, dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        loss_cls = F.cross_entropy(
            logits, labels, weight=self.class_weight, label_smoothing=self.label_smoothing,
        )
        return (
            loss_cls
            + self.lambda_orth * aux["loss_orth"]
            + self.lambda_private * aux["loss_private"]
            + self.lambda_router * aux["loss_router"]
            + self.lambda_load_balance * aux["loss_load_balance"]
        )

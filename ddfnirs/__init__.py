"""The dual-domain ddfNIRS model used in the main experiments."""

from .loss import DDFNIRSLoss
from .model import DDFNIRS

__all__ = ["DDFNIRS", "DDFNIRSLoss"]

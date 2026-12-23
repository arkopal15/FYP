"""Package marker for the Aquarium YOLO26 + CBAM FYP modules."""
from .cbam import CBAM, ResCBAM, ChannelAttention, SpatialAttention

__all__ = ["CBAM", "ResCBAM", "ChannelAttention", "SpatialAttention"]

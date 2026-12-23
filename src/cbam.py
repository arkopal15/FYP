"""
CBAM: Convolutional Block Attention Module (Woo et al., ECCV 2018)

Plain-English intuition:
    A normal CNN treats every feature channel and every pixel equally.
    CBAM teaches the network TWO questions sequentially for any feature map `x`
    with shape (Batch, Channels, Height, Width):

    1. Channel Attention  ("WHAT" matters?)
       - Summarizes each channel into two numbers using Global Average Pooling
         and Global Max Pooling.
       - Passes both through a tiny shared 2-layer MLP (bottleneck ratio `r`).
       - Produces a weight in (0, 1) per channel -> shape (B, C, 1, 1).
       - Multiplies `x` by these channel weights so useful feature detectors
         (e.g., shark fins, jellyfish tentacles) get amplified.

    2. Spatial Attention  ("WHERE" does it appear?)
       - Collapses all channels at every (h, w) pixel into 2 maps: mean and max.
       - Runs a convolution (default 7x7) across those 2 maps.
       - Produces a weight in (0, 1) per pixel -> shape (B, 1, H, W).
       - Multiplies the channel-refined feature map by these spatial weights
         so foreground objects stand out against cluttered aquarium backgrounds.

Paper: https://arxiv.org/abs/1807.06521
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Computes 'WHAT to pay attention to' across feature channels."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # Keep hidden size >= 1 even if a very small channel count is passed
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP implemented with 1x1 convolutions (avoids reshape/flatten overhead)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Both branches have shape: (B, C, 1, 1)
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Computes 'WHERE to pay attention' across height and width."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = kernel_size // 2
        # Takes 2 channels (avg-across-C and max-across-C) -> outputs 1 attention map
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shapes: (B, 1, H, W) each -> concatenated to (B, 2, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(combined))


class CBAM(nn.Module):
    """
    Full Convolutional Block Attention Module (Channel -> Spatial).

    Note for Ultralytics YAML compatibility:
        Ultralytics `parse_model` passes `c1` (input channels) as the first
        argument automatically when a module is listed as `[[-1, 1, CBAM, [16, 7]]]`.
        The module preserves shape: (B, C, H, W) -> (B, C, H, W).
    """

    def __init__(self, c1: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(c1, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Recalibrate channels ("WHAT")
        out = x * self.channel_attention(x)
        # Step 2: Recalibrate spatial positions ("WHERE")
        out = out * self.spatial_attention(out)
        return out


class ResCBAM(nn.Module):
    """
    Identity-Initialized Residual CBAM (hypothesis-driven improvement for transfer learning).

    Why this exists:
        Standard CBAM multiplies features by two Sigmoid gates (Mc * Ms).
        At initialization, random conv weights output ~0 -> sigmoid(0) ~= 0.5,
        so standard CBAM shrinks pretrained feature maps to ~0.25x magnitude!
        That shocks a COCO-pretrained YOLO26 model in the first few epochs.

    How ResCBAM fixes it:
        out = x + alpha * (CBAM(x) - x)
        where `alpha` is a single learnable scalar initialized to 0.0.
        - At Epoch 0: out == x (100% exact identity, zero shock to pretrained weights).
        - During training: gradient descent smoothly learns how much attention
          to mix in at each scale (P3 small, P4 medium, P5 large).
    """

    def __init__(self, c1: int, reduction: int = 16, kernel_size: int = 7, init_alpha: float = 0.0):
        super().__init__()
        self.cbam = CBAM(c1, reduction=reduction, kernel_size=kernel_size)
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.alpha * (self.cbam(x) - x)

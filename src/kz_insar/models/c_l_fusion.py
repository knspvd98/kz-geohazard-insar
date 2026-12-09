"""Module C — Physics-Informed Sentinel-1 C-band (40m) + NISAR L-band (80m) Fusion U-Net.

Trained on overlapping 2026 snow-free periods (Aktogay 57 NISAR GUNW + Kostanay) to:
  1. Super-resolve NISAR L-band cumulative displacement (80m) onto the Sentinel-1 40m grid
     guided by high-resolution DEM + Sentinel-2 structural boundaries + S1 spatial coherence;
  2. Reconstruct C-band winter snow gaps using coherent L-band NISAR observations while
     enforcing physical spatial-mean phase conservation (downsampled 40m prediction == 80m NISAR).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(4, c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(4, c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossBandFusionUNet(nn.Module):
    """Residual U-Net mapping [upsampled NISAR 80m disp, NISAR coh, DEM, S2 edges, S1 prior] -> 40m disp."""

    def __init__(self, in_channels: int = 5, base_ch: int = 32):
        super().__init__()
        self.e1 = _ConvBlock(in_channels, base_ch)
        self.e2 = _ConvBlock(base_ch, base_ch * 2)
        self.b = _ConvBlock(base_ch * 2, base_ch * 4)
        self.d2 = _ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.d1 = _ConvBlock(base_ch * 2 + base_ch, base_ch)
        self.out = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x[:, 0:1] MUST be the bilinearly upsampled NISAR 80m displacement (mm)."""
        nisar_up = x[:, 0:1]
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        bn = self.b(F.avg_pool2d(s2, 2))

        u2 = F.interpolate(bn, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat([u1, s1], dim=1))

        # Predict fine 40m structural refinement on top of coarse 80m NISAR L-band displacement
        return nisar_up + self.out(u1)


def phase_conservation_loss(
    pred_40m: torch.Tensor,
    target_s1_40m: torch.Tensor,
    nisar_80m: torch.Tensor,
    s1_valid_mask: torch.Tensor,
    nisar_coh_80m: torch.Tensor,
    lambda_cons: float = 0.5,
) -> torch.Tensor:
    """Supervised loss against S1 40m where valid + physics-informed 2x2 average consistency with 80m NISAR."""
    m = s1_valid_mask.float()
    l_s1 = (F.huber_loss(pred_40m, target_s1_40m, reduction="none", delta=5.0) * m).sum() / m.sum().clamp_min(1.0)

    # Physical conservation: 2x2 average of 40m prediction must agree with coherent 80m NISAR observation
    pred_80m = F.avg_pool2d(pred_40m, kernel_size=2, stride=2)
    if pred_80m.shape[-2:] != nisar_80m.shape[-2:]:
        pred_80m = F.interpolate(pred_80m, size=nisar_80m.shape[-2:], mode="bilinear", align_corners=False)
    w_n = (nisar_coh_80m > 0.35).float()
    l_cons = (F.huber_loss(pred_80m, nisar_80m, reduction="none", delta=5.0) * w_n).sum() / w_n.sum().clamp_min(1.0)
    return l_s1 + lambda_cons * l_cons

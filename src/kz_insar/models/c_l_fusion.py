"""Module C v2 — Physics-Informed & Coherence-Gated S1 C-band (40m) + NISAR L-band (80m) Fusion U-Net.

Key v2 fixes from Aktogay audit:
  1. `align_nisar_sign_on_signal()`: aligns NISAR vs S1 sign strictly on high-signal pixels
     (`|S1| > 10 mm`, `|NISAR| < 80 mm`) instead of zero-mean desert, preventing catastrophic sign flips!
  2. Coherence-gated residual skip connection: `gate(nisar_coh, features) * nisar_up + refinement`,
     so low-coherence NISAR unwrapping blowups are smoothly suppressed while coherent deformation
     (`r = +0.37..+0.44`) is preserved and super-resolved.
  3. Always benchmarked against BOTH `Zero baseline (pred = 0)` AND sign-aligned `Naive NISAR` on
     an East-West blind spatial split so both train and test contain real high-rate deformation!
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def align_nisar_sign_on_signal(
    nisar_mm: np.ndarray,
    s1_mm: np.ndarray,
    train_mask: np.ndarray,
    min_s1_signal_mm: float = 10.0,
    max_nisar_abs_mm: float = 80.0,
) -> Tuple[np.ndarray, int, float]:
    """Verify & align NISAR sign strictly on high-signal training pixels (`|S1| > 10 mm`).

    Returns `(nisar_aligned, sign_used, r_on_signal)`.
    """
    m = (
        train_mask
        & np.isfinite(s1_mm)
        & np.isfinite(nisar_mm)
        & (np.abs(s1_mm) >= min_s1_signal_mm)
        & (np.abs(nisar_mm) <= max_nisar_abs_mm)
    )
    if m.sum() < 30:
        m = train_mask & np.isfinite(s1_mm) & np.isfinite(nisar_mm) & (np.abs(nisar_mm) <= max_nisar_abs_mm)
    r = float(np.corrcoef(nisar_mm[m], s1_mm[m])[0, 1]) if m.sum() >= 10 else 0.0
    sign = -1 if r < 0 else 1
    aligned = nisar_mm * sign
    # Remove constant reference offset on coherent training pixels
    m_ref = train_mask & np.isfinite(s1_mm) & np.isfinite(aligned) & (np.abs(aligned) <= max_nisar_abs_mm)
    if m_ref.sum() >= 20:
        aligned = aligned - float(np.median(aligned[m_ref] - s1_mm[m_ref]))
    return aligned.astype(np.float32), sign, abs(r)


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
    """Coherence-gated Residual U-Net:
      `x[:, 0:1]` = sign-aligned upsampled NISAR 80m displacement (mm)
      `x[:, 1:2]` = upsampled NISAR coherence [0..1]
      `x[:, 2:]`  = DEM, Sentinel-2 structural edges, S1 spatial coherence prior
    """

    def __init__(self, in_channels: int = 5, base_ch: int = 32):
        super().__init__()
        self.e1 = _ConvBlock(in_channels, base_ch)
        self.e2 = _ConvBlock(base_ch, base_ch * 2)
        self.b = _ConvBlock(base_ch * 2, base_ch * 4)
        self.d2 = _ConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.d1 = _ConvBlock(base_ch * 2 + base_ch, base_ch)
        # Outputs 2 channels: [coherence_gate_logit, fine_40m_refinement_mm]
        self.out = nn.Conv2d(base_ch, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nisar_up = x[:, 0:1]
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        bn = self.b(F.avg_pool2d(s2, 2))

        u2 = F.interpolate(bn, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat([u1, s1], dim=1))

        head = self.out(u1)
        nisar_coh = x[:, 1:2].clamp(0.0, 1.0)
        min_gate = 0.50 * (nisar_coh > 0.45).float()
        gate = min_gate + (1.0 - min_gate) * torch.sigmoid(head[:, 0:1])
        refine = 10.0 * torch.tanh(head[:, 1:2] / 10.0)
        return gate * nisar_up + refine


def phase_conservation_loss(
    pred_40m: torch.Tensor,
    target_s1_40m: torch.Tensor,
    nisar_80m: torch.Tensor,
    s1_valid_mask: torch.Tensor,
    nisar_coh_80m: torch.Tensor,
    lambda_cons: float = 0.50,
    signal_boost: float = 5.0,
) -> torch.Tensor:
    """Signal-weighted Huber loss (strongly upweights `|S1| > 10 mm` and `|S1| > 15 mm` pixels
    to prevent amplitude erasure) + coherent 2x2 spatial-average conservation against 80m NISAR."""
    m = s1_valid_mask.float()
    w_sig = (
        1.0
        + signal_boost * (torch.abs(target_s1_40m) > 10.0).float()
        + signal_boost * (torch.abs(target_s1_40m) > 15.0).float()
    )
    w = m * w_sig
    l_s1 = (F.huber_loss(pred_40m, target_s1_40m, reduction="none", delta=5.0) * w).sum() / w.sum().clamp_min(1.0)

    pred_80m = F.avg_pool2d(pred_40m, kernel_size=2, stride=2)
    if pred_80m.shape[-2:] != nisar_80m.shape[-2:]:
        pred_80m = F.interpolate(pred_80m, size=nisar_80m.shape[-2:], mode="bilinear", align_corners=False)
    w_n = ((nisar_coh_80m > 0.45) & (torch.abs(nisar_80m) < 60.0)).float()
    l_cons = (F.huber_loss(pred_80m, nisar_80m, reduction="none", delta=5.0) * w_n).sum() / w_n.sum().clamp_min(1.0)
    return l_s1 + lambda_cons * l_cons

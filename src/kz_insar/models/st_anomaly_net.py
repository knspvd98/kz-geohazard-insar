"""Module A — Self-Supervised Spatio-Temporal Anomaly & Acceleration Detector (PyTorch CUDA).

Given a multi-temporal InSAR displacement patch cube `(B, T, H, W)` + coherence/DEM context,
this model learns a spatially smooth low-rank atmospheric/seasonal background field `bg(t, y, x)`
and outputs:
  1. Reconstructed background `bg` (smooth common-mode atmosphere & seasonal cycle),
  2. Localized geotechnical deformation residual `res = x - bg`,
  3. Per-pixel anomaly & acceleration score map (detecting nonlinear creep & pre-breach acceleration
     without pre-drawn polygons — evaluated blindly on Sardoba 2018-2020!).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConvBlock(nn.Module):
    """Multi-scale 1D temporal convolution capturing linear, seasonal, and accelerating dynamics."""

    def __init__(self, in_ch: int, hidden: int):
        super().__init__()
        self.c3 = nn.Conv1d(in_ch, hidden // 2, kernel_size=3, padding=1)
        self.c7 = nn.Conv1d(in_ch, hidden // 2, kernel_size=7, padding=3)
        self.norm = nn.GroupNorm(4, hidden)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.c3(x), self.c7(x)], dim=1)
        return self.act(self.norm(h))


class SpatioTemporalAnomalyNet(nn.Module):
    """Self-supervised spatio-temporal bottleneck separating broad background from localized hazards."""

    def __init__(
        self,
        t_steps: int,
        aux_channels: int = 2,  # e.g., temporalCoherence, normalized DEM
        latent_dim: int = 16,
        base_ch: int = 32,
    ):
        super().__init__()
        self.t_steps = t_steps

        # 1. Spatial Encoder (strong spatial downsampling forces bottleneck to model ONLY broad background!)
        self.enc1 = nn.Sequential(
            nn.Conv2d(t_steps + aux_channels, base_ch, 3, stride=2, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.GELU(),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, latent_dim, 3, stride=2, padding=1),
            nn.GroupNorm(4, latent_dim),
            nn.GELU(),
        )

        # 2. Smooth Spatial Decoder -> reconstructs broad atmospheric/seasonal background field
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(latent_dim, base_ch * 2, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base_ch, t_steps, 3, padding=1),
        )

        # 3. Pixel-wise Temporal Acceleration Encoder on the localized residual (x - bg)
        self.temp_enc = nn.Sequential(
            TemporalConvBlock(1, 32),
            TemporalConvBlock(32, 32),
            nn.AdaptiveAvgPool1d(4),
        )
        self.score_head = nn.Sequential(
            nn.Linear(32 * 4, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # [anomaly_energy, acceleration_tendency]
        )

    def forward(self, disp: torch.Tensor, aux: torch.Tensor):
        """
        disp: (B, T, H, W) displacement time series (mm, normalized)
        aux:  (B, C_aux, H, W) static context (tCoh, DEM)
        """
        B, T, H, W = disp.shape
        x_in = torch.cat([disp, aux], dim=1)
        z = self.enc3(self.enc2(self.enc1(x_in)))
        bg = self.dec(z)
        if bg.shape[-2:] != (H, W):
            bg = F.interpolate(bg, size=(H, W), mode="bilinear", align_corners=False)

        residual = disp - bg  # localized deformation after removing broad common-mode background

        # Score per-pixel temporal dynamics on the residual
        res_flat = residual.permute(0, 2, 3, 1).reshape(B * H * W, 1, T)
        t_feat = self.temp_enc(res_flat).reshape(B * H * W, -1)
        scores = self.score_head(t_feat).reshape(B, H, W, 2).permute(0, 3, 1, 2)
        return bg, residual, scores


def physics_informed_anomaly_loss(
    disp: torch.Tensor,
    bg: torch.Tensor,
    residual: torch.Tensor,
    scores: torch.Tensor,
    qc_mask: torch.Tensor,
    t_grid: torch.Tensor,
    lambda_tv: float = 0.25,
    lambda_sparse: float = 0.05,
) -> torch.Tensor:
    """Self-supervised loss combining:
      1. Huber reconstruction loss on QC pixels (robust so real localized subsidence stays in `residual`, not `bg`),
      2. Spatial Total Variation smoothness penalty on `bg` (enforces broad atmosphere/seasonality),
      3. Sparsity penalty on `residual`,
      4. Physics self-supervision: `scores[:, 0]` tracks residual RMS, `scores[:, 1]` tracks 2nd derivative (acceleration).
    """
    m = qc_mask.unsqueeze(1).float()  # (B, 1, H, W)
    denom = m.sum().clamp_min(1.0) * disp.shape[1]

    # 1. Huber loss (delta=5mm) prevents bg from absorbing large localized -20..-115 mm/yr anomalies!
    l_rec = (F.huber_loss(bg, disp, reduction="none", delta=5.0) * m).sum() / denom

    # 2. Spatial smoothness on bg
    tv_h = torch.abs(bg[:, :, 1:, :] - bg[:, :, :-1, :]).mean()
    tv_w = torch.abs(bg[:, :, :, 1:] - bg[:, :, :, :-1]).mean()
    l_tv = tv_h + tv_w

    # 3. L1 sparsity on residual
    l_sparse = (torch.abs(residual) * m).sum() / denom

    # 4. Physics target for temporal score head (energy + acceleration d^2u/dt^2)
    res_rms = torch.sqrt((residual ** 2).mean(dim=1) + 1e-6)  # (B, H, W)
    # Discrete 2nd difference along time for acceleration proxy
    d2 = residual[:, 2:, :, :] - 2.0 * residual[:, 1:-1, :, :] + residual[:, :-2, :, :]
    accel_proxy = d2.mean(dim=1)  # negative = accelerating subsidence
    phys_target = torch.stack([res_rms, accel_proxy], dim=1).detach()
    l_phys = (F.smooth_l1_loss(scores, phys_target, reduction="none") * m).sum() / (
        m.sum().clamp_min(1.0) * 2.0
    )

    return l_rec + lambda_tv * l_tv + lambda_sparse * l_sparse + 0.2 * l_phys

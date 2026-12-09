"""Module B — Multimodal Geohazard Attribution Network (InSAR + Sentinel-2 + DEM).

Classifies every detected deformation cluster/pixel into 4 operationally actionable classes:
  0: Silent Geotechnical Creep / Acceleration (untouched surface + persistent/accelerating radar trend)
  1: Active Earthworks / Tailings Spigotting Consolidation (co-located optical/SWIR/coherence disturbance)
  2: Reversible Hydro-Elastic / Thermal Cycle (seasonal / reservoir-level correlated)
  3: Agricultural / Atmospheric / Unwrapping Artifact (tillage, soil moisture, low loop closure)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultimodalGeohazardAttributor(nn.Module):
    """Late-fusion gated attention network over InSAR time-series branch + Optical/DEM branch."""

    def __init__(
        self,
        insar_ts_len: int,
        insar_scalar_dim: int = 8,    # vel, accel, tCoh, zeroTri_frac, v25, v26, r2_lin, r2_quad
        optical_dem_dim: int = 10,    # dRGB, dNIR, dSWIR, dNDWI, dBSI, mean_NDWI, slope, aspect, elev, coh_drop
        num_classes: int = 4,
        hidden: int = 64,
    ):
        super().__init__()
        self.ts_branch = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(32 * 4, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.scalar_branch = nn.Sequential(
            nn.Linear(insar_scalar_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.opt_branch = nn.Sequential(
            nn.Linear(optical_dem_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )

        # Modality gating for interpretability (shows whether radar vs optical drove the attribution!)
        self.gate = nn.Sequential(
            nn.Linear(hidden * 3, 3),
            nn.Softmax(dim=-1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(
        self,
        ts_seq: torch.Tensor,       # (B, 1, T)
        insar_scalars: torch.Tensor,  # (B, D_s)
        opt_dem: torch.Tensor,      # (B, D_o)
    ):
        f_ts = self.ts_branch(ts_seq)
        f_sc = self.scalar_branch(insar_scalars)
        f_op = self.opt_branch(opt_dem)

        cat = torch.cat([f_ts, f_sc, f_op], dim=-1)
        weights = self.gate(cat)  # (B, 3) modality attribution weights
        gated = torch.cat(
            [
                f_ts * weights[:, 0:1],
                f_sc * weights[:, 1:2],
                f_op * weights[:, 2:3],
            ],
            dim=-1,
        )
        logits = self.classifier(gated)
        return logits, weights

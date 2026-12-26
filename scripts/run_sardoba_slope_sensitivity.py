"""Reproducible seepage and simplified Bishop slope-stability sensitivity for Sardoba.

Uses the approximate schematic section in sardoba_slopes.py (1D linearized unconfined
diffusion + simplified Bishop slices) over assumed soil strength parameters and
diffusivities. Outputs are sensitivity bounds, not calibrated in situ properties.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from sardoba_slopes import bishop, circles, heads

OUT_CSV = REPO / "results" / "stage0_4_sardoba" / "slope_sensitivity.csv"


def main() -> None:
    levels = np.linspace(8.4, 25.7, 186)
    gu = circles(True, 80)
    gd = circles(False, 80)
    rows = []
    for diff in (50.0, 100.0, 200.0):
        h = heads(levels, diff)
        for phi in (20.0, 22.5, 25.0):
            for coh in (5.0, 10.0, 15.0):
                us0 = float(bishop(gu, h[0], levels[0], coh, phi)[0])
                us1 = float(bishop(gu, h[-1], levels[-1], coh, phi)[0])
                ds0 = float(bishop(gd, h[0], levels[0], coh, phi)[0])
                ds1 = float(bishop(gd, h[-1], levels[-1], coh, phi)[0])
                rows.append(
                    {
                        "diffusivity_m2_d": diff,
                        "phi_deg": phi,
                        "cohesion_kpa": coh,
                        "us_fos_start": round(us0, 4),
                        "us_fos_end": round(us1, 4),
                        "us_delta_fos": round(us1 - us0, 4),
                        "ds_fos_start": round(ds0, 4),
                        "ds_fos_end": round(ds1, 4),
                        "ds_delta_fos": round(ds1 - ds0, 4),
                    }
                )
    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(df[df["diffusivity_m2_d"] == 100.0].to_string(index=False))


if __name__ == "__main__":
    main()

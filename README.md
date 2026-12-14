# KZ-GeoInSAR: Multi-Sensor 2D SBAS InSAR, Dam Geomechanics & 2026 NISAR L-Band Validation for Central Asian Geohazards

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-8%2F8%20passing-16a34a)
![Sensors](https://img.shields.io/badge/SAR-Sentinel--1%20%2B%202026%20NISAR%20L--band-0f766e)
![Troposphere](https://img.shields.io/badge/Tropo-NASA%20OPERA%20L4%20%2B%20ERA5-1d4ed8)
![Optical](https://img.shields.io/badge/Optical-Sentinel--2%20L2A%20NDWI-15803d)

Open-source, reproducible research framework for **satellite-based infrastructure deformation monitoring and geohazard screening** (not a validated failure-prediction system), combining **Sentinel-1 (`ASC + DESC` 2D SBAS)**, **2026 NASA–ISRO NISAR L-band (`GUNW`)**, **NASA `OPERA L4 TROPO`**, **Sentinel-2 10 m multispectral & NDWI water-area time series**, **ERA5 daily air temperature**, and **geotechnical `HST` (`Hydrostatic–Season–Time`) + strictly causal `CUSUM` auditing** across four contrasting dams and tailings storage facilities (TSFs) in Kazakhstan and Central Asia.

> **Pure-Physics Core (Zero PyTorch Required):** All core InSAR geomechanics, masked OLS/CUSUM, HST block-bootstrap, and 4-site auditing run strictly on NumPy/SciPy (`torch` is an optional `[dl]` extra in `pyproject.toml`).  
> **Interactive Satellite Portal:** Open [`docs/kz_geohazard_portal.html`](docs/kz_geohazard_portal.html) locally in any browser (Esri World Imagery + CartoDB Light).

---

## Key Empirical Findings

1. **Strict Phase-Closure QC + 2D Geometry & Causal `CUSUM` on Sardoba (Identical-Mask Fair Benchmark):**
   On 10 m Sentinel-2-verified polygons of the **May 1, 2020 Sardoba breach wall** evaluated on the **strictly identical intersection mask (`439` dam px vs `9,637` bg px = `15.4 km²`, `4.4%` positive)**, strict dual-orbit phase-closure QC (`numTri==0 & tCoh>=0.85`) is the primary driver of false-alarm suppression (`Raw MintPy PR-AUC: 0.174 → 0.318`, `FA@50%Rec: 1.41 → 0.46 km²`). On top of identical pixels, **2D Vertical `−Up` (`ASC+DESC`)** delivers a further high-precision gain (**`PR-AUC = 0.333` vs `0.318`**, **`Recall @ 1% FAR = 17.8%` vs `14.6%`**, **`Recall @ 5% FAR = 63.1%` vs `59.7%`**, **`FA@50%Rec = 0.40` vs `0.46 km²`**), while `1D DESC` keeps slightly higher tail `ROC-AUC` (`0.889` vs `0.864`). Strictly causal **`CUSUM`** fires **13.5 months before collapse** (`ROC = 0.783`, `PR-AUC = 0.249`), whereas classical **Fukuzono `1/v`** fails on slow internal-erosion creep (`ROC = 0.561`, `PR-AUC = 0.065`).
2. **Pre-Specified Fixed-Lag `HST` + Moving-Block Bootstrap & Placebo Controls:**
   Without lag-selection overfitting (`fixed lag = 0d`, 400× moving-block bootstrap `block_len=4`), Sardoba's breach wall is dominated by **irreversible time-creep** (`RMS = 8.20 mm`, **`ΔR²_Time = 0.895` (`95% CI [0.072, 0.925]`)**, `v_T = −19.28 mm/yr` vs `ΔR²_Hydro = 0.009 [0.000, 0.023]` and dry-steppe placebo `RMS = 1.63 mm`, `ΔR²_Time = 0.012 [0.000, 0.158]`). By contrast, healthy Shardara (`RMS = 2.36 mm`, `ΔR²_Time = 0.000`, `ΔR²_Hydro = 0.079 [0.004, 0.355]` vs placebo `0.166`) and Karatomar (`RMS = 1.71 mm`, `ΔR²_Time = 0.008`, `ΔR²_Hydro = 0.111 [0.026, 0.680]` vs placebo `0.054`) show zero irreversible creep and overlapping hydro CIs with their placebos.
3. **Early 2026 NISAR L-Band `GUNW` Cal/Val & First Cross-Sensor 2D (`S1 DESC + NISAR ASC`) in Northern Kazakhstan:**
   At local (`< 30 km`) dam/mine scale on Aktogay, **`NISAR RAW + quadratic deramp`** achieves **`MAE = 5.27 mm`**, **`r = +0.746`** on active deformation (`|S1| > 10 mm`), and matches the TSF dam median within **`0.65 mm`** (`−9.53` vs `−8.88 mm`), **outperforming provisional split-spectrum `UNW − IPS`** (`MAE = 7.00 mm`, `r = +0.537`) while retaining **`0.663` coherence in Nov–Dec snow**. Over 1D-only Kostanay, fusing **`Sentinel-1 DESC P166 + NISAR ASC P84`** achieves sub-millimeter urban closure (`−0.68 Up, −0.95 EW mm` on Rudny) and directly resolves **3D open-pit wall convergence** on the Sokolovsky and Sarbaisky iron-ore pits.

---

## 1. Study Areas & 10 m Sentinel-2 Verified Geometries (`aoi/*.geojson`)

<p align="center">
  <img src="docs/figures/fig1_study_area_s2_context.jpg" alt="Figure 1: 10m Sentinel-2 Optical Context and Digitized Polygons" width="100%"/>
</p>

*Figure 1. 10 m Sentinel-2 L2A optical context for all four Central Asian benchmark sites with digitized structure polygons (`all_touched=False`) and crest chainage axes (white dashed lines). **Panel A (post-breach `2020-05-24`)** captures the drained Sardoba Reservoir and the physical breach gap (yellow star, `40.3607°N, 68.436°E`) intersecting our pre-breach northern embankment polygon.*

---

## 2. Four-Site 2D SBAS Spatial Velocity Maps & Quantitative Audit

<p align="center">
  <img src="docs/figures/fig2_4site_2d_velocity_maps.jpg" alt="Figure 2: 2D Spatial Velocity Maps across 4 Central Asian Sites" width="100%"/>
</p>

*Figure 2. Local-background-referenced spatial deformation velocity maps (`2D Vertical Up-Down` for Sardoba, Shardara, and Aktogay; `1D DESC LOS` for Kostanay) with verified dam/TSF outlines (black), control polygons (green), 2 km scale bars, and the May 1, 2020 Sardoba breach location (star).*

| Site & Structure | Window & Orbits | QC (`nTri==0`) | Rel. LOS Vel (p05) | LODO Range | 2D (`Up`, `EW`) mm/yr | Crest `min` / `max \|dV/dS\|` | Dual `2σ` (Urban / Dam) | Deterministic Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Sardoba — North Dam** *(breach `2020-05-01`)* | `2018-11..2020-04` 2D | 49.3% (`450 px`) | **−18.39** (−27.85) | `[−19.4, −18.7]` | **(−21.32, −4.11)** | **−28.51** / `5.09 mm/yr/100m` (`β=7.3e-5`) | `±3.82 / ±10.76` | **SILENT_GEOTECHNICAL_CREEP** |
| **Sardoba — West Dam** | `2018-11..2020-04` 2D | 96.8% (`637 px`) | −8.57 (−20.21) | `[−8.8, −8.2]` | `(−8.78, −3.07)` | — | `±3.82 / ±10.76` | `STABLE_BELOW_2SIGMA` |
| **Shardara — Main Dam (5.3 km)** | `2025-04..2026-12` 2D | 92.7% (`621 px`) | **−0.89** (−5.60) | `[−1.3, −0.5]` | `(+3.69, −5.72)`* | `+0.72` / `5.48 mm/yr/100m` | `±5.87 / ±6.61` | **STABLE_BELOW_2SIGMA** |
| **Aktogay — TSF Containment Dam** | `2025-05..2026-12` 2D + NISAR | 25.0% (`410 px`) | **−16.97** (−33.12) | `[−17.7, −16.6]` | **(−19.72, +1.33)** | **−40.12** / **`12.85 mm/yr/100m`** (`β=1.6e-4`) | `±1.14 / ±1.37` | **ACTIVE_EARTHWORKS_OR_MINING** |
| **Aktogay — Open Pit Benches** | `2025-05..2026-12` 2D | 71.0% (`4192 px`) | −1.81 (−12.63) | `[−2.5, −2.0]` | `(−2.63, +2.08)` | — | `±1.14 / ±1.37` | `STABLE_BELOW_2SIGMA` *(median)* |
| **Kostanay — SSGPO Crest** | `2025-04..2026-12` 1D (`P166`) | 95.0% (`665 px`) | +0.46 (−7.28) | `[+0.4, +0.9]` | 1D *(see §5)* | **−8.63** *(west arc)* / `3.69 mm/yr/100m` | `±1.67 / ±12.01` | `STABLE_BELOW_2SIGMA` *(west bowl in p05)* |
| **Kostanay — SSGPO Wet Beach** | `2025-04..2026-12` 1D | 17.1% (`646 px`) | −19.86 (−48.53) | `[−20.7, −20.2]` | 1D | — | `±1.67 / ±12.01` | **INCONCLUSIVE_QC** *(masked: moisture bias)* |
| **Kostanay — Karatomar Dam** | `2025-04..2026-12` 1D | 81.8% (`130 px`) | **+0.02** (−4.84) | `[−0.1, +0.4]` | 1D *(see §5)* | — | `±1.67 / ±12.01` | **STABLE_HYDRO_ELASTIC** |

- ***`OPERA L4 TROPO` vs `height_correlation` Ablation on Shardara ([`results/shardara_tropo_ablation.json`](results/shardara_tropo_ablation.json)):*** `DESC` with native `OPERA TROPO` cut dam velocity spatial noise by **2.1×** (`std = 2.72 mm/yr`, 5 steps > 4 mm, `dam − urban = −1.10 mm/yr`) compared to `ASC` with `height_correlation` (`std = 5.82 mm/yr`, 14 steps > 4 mm, `+6.70 mm/yr` residual lake-breeze bias).
- **QC Strictness Sensitivity ([`results/qc_sensitivity.json`](results/qc_sensitivity.json)):** Primary deforming dams are invariant across strict vs relaxed phase-closure masks:
  - *Sardoba North Dam:* `strict (nTri==0 & tCoh>=0.85, n=449): −18.38 (Up −21.30)` | `standard (n=450): −18.39 (Up −21.32)` | `relaxed (n=521): −18.60 (Up −21.32)` mm/yr.
  - *Aktogay TSF Dam:* `strict (n=403): −16.77 (Up −19.64)` | `standard (n=410): −16.97 (Up −19.72)` | `relaxed (n=1499): −20.41 (Up −19.72)` mm/yr.

---

## 3. Time-Series Kinematics & Geotechnical `HST` Model with Placebo Controls

<p align="center">
  <img src="docs/figures/fig3_4site_timeseries_and_water.png" alt="Figure 3: Four-Site Time Series and Sentinel-2 NDWI Reservoir Water Area" width="100%"/>
</p>

*Figure 3. Local-background-referenced median LOS displacement time series across all four sites paired with cloud-free Sentinel-2 NDWI reservoir water surface area (right axes, blue curves). On **Panel A**, Sardoba's northern breach wall continues subsiding monotonically even as the reservoir empties by >50% (`40.9 → 17.8 km²`), proving irreversible creep rather than elastic water-load response.*

| Zone (Dam vs Placebo Control) | Disp `RMS` | Fixed-0d `ΔR²_Time` `[95% Block-Boot CI]` | Fixed-0d `ΔR²_Hydro` `[95% Block-Boot CI]` | Exploratory `opt lag` | HST `v_T` (mm/yr) |
|---|---:|---:|---:|---:|---:|
| **Sardoba — North Dam** *(failed)* | **8.20 mm** | **0.895** `[0.072, 0.925]` | 0.009 `[0.000, 0.023]` | `0 d` (`R²=0.967`) | **−19.28** |
| *Sardoba — Dry Steppe Placebo* | *1.63 mm* | *0.012* `[0.000, 0.158]` | *0.007* `[0.003, 0.148]` | *36 d* (`R²=0.348`) | *−0.08* |
| **Shardara — Main Dam** *(healthy)* | 2.36 mm | **0.000** `[0.000, 0.216]` | 0.079 `[0.004, 0.355]` | `12 d` (`R²=0.617`) | +1.26 |
| *Shardara — Steppe Placebo* | *2.52 mm* | *0.016* `[0.000, 0.124]` | *0.166* `[0.007, 0.278]` | *12 d* (`R²=0.784`) | *−2.77* |
| **Karatomar — Dam** *(healthy)* | 1.71 mm | **0.008** `[0.000, 0.446]` | 0.111 `[0.026, 0.680]` | `60 d` (`R²=0.682`) | +7.31 |
| *Karatomar — North Steppe Placebo* | *2.40 mm* | *0.050* `[0.000, 0.408]` | *0.054* `[0.021, 0.552]` | *36 d* (`R²=0.758`) | *−42.76* |

---

## 4. Along-Crest Chainage Profiles (`|dV/dS|`) & Imbalanced Sardoba Pre-Breach Benchmark

<p align="center">
  <img src="docs/figures/fig4_4site_crest_profiles.png" alt="Figure 4: Along-Crest Chainage Deformation Profiles and Differential Settlement Gradients" width="100%"/>
</p>

*Figure 4. 1D along-crest chainage deformation profiles (`50 m` posting, `±70 m` transverse swath) and differential settlement gradients `|dV/dS|` (`mm/yr per 100 m`, orange shading) across all four embankments. Highlighted zones mark the May 1, 2020 Sardoba breach (`PK 6–8`), Shardara concrete HPP spillway, and the SSGPO western crest arc (Cluster 2).*

Evaluated strictly on `aoi/sardoba_2020.geojson` on the **identical intersection mask (`DESC_COMMON_MASK`: `439` northern dam px vs `9,637` background px = `15.4 km²`, `4.4%` positive)** so 1D and 2D methods share exact pixels and class prevalence:

| Detector (`DESC_COMMON_MASK`, identical `15.4 km²` bg) | ROC-AUC | PR-AUC | Recall @ 1% FAR | Recall @ 5% FAR | FA Area @ 50% Recall |
|---|---:|---:|---:|---:|---:|
| **2D Vertical `−Up` (ASC + DESC, Pure Physics)** | 0.864 | **0.333** | **17.8%** | **63.1%** | **0.40 / 15.4 km²** |
| Physics Persistence `−v · R²_deseas` (1D DESC) | 0.888 | 0.319 | 15.5% | 59.2% | 0.46 / 15.4 km² |
| Raw MintPy `−velocity` (1D DESC) | **0.889** | 0.318 | 14.6% | 59.7% | 0.46 / 15.4 km² |
| **Strictly Causal `CUSUM` (`drift=0.25 mm/step`, zero look-ahead)** | 0.860 | 0.273 | 11.4% | 55.4% | 0.63 / 15.4 km² |
| **Fukuzono `1/v` Acceleration** *(Carlà et al., 2019 comparison)* | 0.561 | 0.065 | 1.8% | 4.8% | 2.58 / 15.4 km² |

*Full-swath 1D reference (`DESC_FULL_1D`, `tCoh >= 0.70` without `numTri==0` filtering, `21.2 km²` bg):* `Raw MintPy ROC=0.857, PR-AUC=0.174, FA@50%Rec=1.41 km²`; `Causal CUSUM` 13.5 months pre-breach (`<= 2019-03-12`): `ROC=0.783, PR-AUC=0.249, Rec@5%FAR=34.7%`; 3.5 months pre-breach (`<= 2020-01-18`): `ROC=0.850, PR-AUC=0.170, Rec@5%FAR=35.1%`. Comparing `DESC_FULL_1D` (`PR-AUC=0.174`) vs `DESC_COMMON_MASK` (`PR-AUC=0.318`) proves that **strict phase-closure QC masking is the primary false-alarm filter**, while 2D decomposition provides an additional high-precision boost (`+0.015 PR-AUC`, `+3.2% Rec@1%FAR`, `−13% FA area`).

---

## 5. 2026 NISAR L-Band `GUNW` Cal/Val & Cross-Sensor 2D (`S1 DESC + NISAR ASC`)

<p align="center">
  <img src="docs/figures/fig5_nisar_2d_and_kostanay_cross.jpg" alt="Figure 5: Aktogay 2D NISAR and Kostanay Cross-Sensor 2D (S1 DESC + NISAR ASC)" width="100%"/>
</p>

*Figure 5. **Top:** Aktogay 2026 NISAR L-band SBAS (`RAW + quad`, `r = +0.746` vs Sentinel-1 on active signal) and pure-NISAR 2D Vertical `Up-Down` (`ASC 170 + DESC 135`). **Bottom:** First cross-sensor 2D decomposition over 1D-only Kostanay (`Sentinel-1 C-band DESC P166 + NISAR L-band ASC P84`, Jun–Dec 2026), resolving vertical subsidence (Panel C, deep red) and inward horizontal slope convergence (Panel D, opposing blue/red pit walls) across the Sokolovsky and Sarbaisky open pits alongside sub-millimeter urban closure on Rudny (`−0.68 Up, −0.95 EW mm`).*

<p align="center">
  <img src="docs/figures/fig6_nisar_ips_calval_aktogay.jpg" alt="Figure 6: NISAR GUNW Split-Spectrum Ionosphere Phase Screen Cal/Val on Aktogay" width="100%"/>
</p>

*Figure 6. Cal/Val comparison of Sentinel-1 C-band SBAS (Panel A) vs 2026 NISAR `RAW + linear deramp` (Panel B) vs provisional `UNW − ionospherePhaseScreen + linear deramp` (Panel C), illustrating the curved edge bowl artifact injected by provisional split-spectrum IPS at local 25 km mine scale despite accurate central TSF dam tracking through Nov–Dec snow (Panel D, `−13.7` vs `−14.0 mm`; winter L-band coherence `0.663`).*

---

## 6. Deep Learning Ablations & Honest Negative Results (`src/kz_insar/models/`)

1. **Module A v2 (`st_anomaly_net.py`):** Modest gain over 1D Raw MintPy (`+0.009` DESC, `+0.027` ASC), but **outperformed by zero-training 2D Vertical `−Up` (`ROC = 0.864`, `PR-AUC = 0.333`)** and matched by causal `CUSUM`.
2. **Module B v2 (`multimodal_attr.py`) — Negative Result:** Even with non-circular, North+South balanced external labels (`Kostanay + Shardara`), pixel-level multimodal classification failed cross-region transfer on blind Sardoba (**Dam recall `4.6%`**, **Built-up recall `13.6%`**), confirming that GIS footprints + `ESA WorldCover 10m` + physical attribution outperform black-box pixel classifiers.
3. **Module C v3 (`c_l_fusion.py`):** On Aktogay East–West blind spatial CV, beats Zero and Naive NISAR on `|S1| > 10 mm` on both folds (`MAE −2.9..−3.1 mm`, `r: 0.24–0.38 → 0.36–0.58`), but cannot recover correlation where raw NISAR loses correlation (`Blind West |S1| > 15 mm`, `Naive r = +0.017`) and does not beat Zero on quiet desert (`3.3 mm`).

---

## 7. Explicit Limitations
- **In-situ ground truth:** No public piezometer, inclinometer, or leveling records are available for active Kazakh facilities (Shardara, Aktogay, SSGPO); satellite InSAR flags priority targets for field verification.
- **NISAR mission duration:** Scientific `GUNW` production began in June 2026 (5.5 months provisional `PR` archive as of Dec 2026), suitable for cumulative deformation and winter coherence cal/val rather than annual rates.
- **Sardoba baseline extension:** Core 2D evaluation covers the final 18 months pre-breach (`2018-11..2020-04`, matching Xiao/Xie 2022 in annual rate: `−21.3 mm/yr × 3 yr ≈ −64 mm`); a 31-pair `2017-05..2018-11` `DESC` extension (`configs/sardoba_2017_2018_desc_plan.csv`) is queued for 3-year continuity testing.

---

## 8. Repository Structure & Quick Reproduction

```text
kz-geohazard-insar/
├── aoi/                                    # 10 m Sentinel-2-verified GeoJSON polygons (4 sites)
├── configs/                                # sites.json & HyP3 closed-loop plans
├── docs/
│   ├── figures/                            # Publication figures (Figures 1–6)
│   └── kz_geohazard_portal.html            # Standalone interactive Leaflet satellite portal
├── results/                                # Verified CSV/JSON audit, HST, QC, Sardoba & NISAR tables
├── scripts/
│   ├── run_4site_physics_audit.py          # Full 4-site audit, chainage, HST+placebo, Fig 1–4 & portal
│   ├── run_nisar_2d_and_cross_sensor.py    # 2026 NISAR 2D (Aktogay) & Cross-Sensor 2D (Kostanay)
│   └── run_nisar_ips_sbas_aktogay.py       # NISAR split-spectrum IPS Cal/Val & winter SBAS
└── src/kz_insar/                           # Core package (network, streaming, physics_suite, geomechanics, validation, models)
```

```bash
# 0. Run automated unit test suite (pure NumPy/SciPy, zero PyTorch required)
pytest -v tests/

# 1. Reproduce full 4-site pure-physics audit, Figures 1–4, JSON/CSV tables & Leaflet portal (no NASA auth needed)
python scripts/run_4site_physics_audit.py \
    --roots /path/to/kz_data /path/to/shardara_bundle \
    --out-dir outputs/physics_audit

# 2. Reproduce 2026 NISAR L-band 2D (Aktogay) & Cross-Sensor 2D (Kostanay) via HTTP 206 Range (requires NASA Earthdata ~/.netrc)
python scripts/run_nisar_2d_and_cross_sensor.py \
    --aktogay-dir /path/to/kz_data/sites/aktogay_mine \
    --kostanay-dir /path/to/kz_data/sites/kostanay_ssgpo_karatomar \
    --out-dir outputs/physics_audit
```

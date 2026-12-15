# KZ-GeoInSAR: Multi-Sensor 2D SBAS InSAR, Dam Geomechanics & 2026 NISAR L-Band Validation for Central Asian Geohazards

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-9%2F9%20passing-16a34a)
![Sensors](https://img.shields.io/badge/SAR-Sentinel--1%20%2B%202026%20NISAR%20L--band-0f766e)
![Troposphere](https://img.shields.io/badge/Tropo-NASA%20OPERA%20L4%20%2B%20ERA5-1d4ed8)
![Optical](https://img.shields.io/badge/Optical-Sentinel--2%20L2A%20NDWI-15803d)

Open-source, reproducible research framework for **satellite-based infrastructure deformation monitoring and geohazard screening** (not a validated failure-prediction system), combining **Sentinel-1 (`ASC + DESC` 2D SBAS)**, **2026 NASA–ISRO NISAR L-band (`GUNW`)**, **NASA `OPERA L4 TROPO`**, **Sentinel-2 10 m multispectral & NDWI water-area time series**, **ERA5 daily air temperature**, and **geotechnical `HST` (`Hydrostatic–Season–Time`) + strictly causal `CUSUM` auditing** across four contrasting dams and tailings storage facilities (TSFs) in Kazakhstan and Central Asia.

> **Project Page:** [knspvd98.github.io/kz-geohazard-insar/](https://knspvd98.github.io/kz-geohazard-insar/) (full visual summary + optional interactive InSAR overlay viewer).  
> **Dependencies:** Core InSAR geomechanics, masked OLS/CUSUM, HST block-bootstrap, and 4-site auditing use NumPy/SciPy only (`torch` is an optional `[dl]` extra in `pyproject.toml`).

---

## Key Empirical Findings

1. **Strict Phase-Closure QC + 2D Geometry & Causal `CUSUM` on Sardoba (Identical-Mask Fair Benchmark):**
   On sub-meter Esri-verified dry-embankment polygons of the **Sardoba northern embankment (`C–D`, pre-breach `2018-11..2020-04`)** evaluated on the **strictly identical intersection mask (`94` dry crest px vs `9,637` bg px = `15.4 km²`, `1.0%` positive)**, strict dual-orbit phase-closure QC (`numTri==0 & tCoh>=0.85`) is the primary false-alarm filter (`Raw MintPy PR-AUC: 0.061 → 0.153`, `FA@50%Rec: 1.17 → 0.32 km²`). On identical pixels, **2D Vertical `−Up` (`ASC+DESC`)** achieves **`ROC-AUC = 0.972`**, **`PR-AUC = 0.165`**, **`Recall @ 5% FAR = 94.7%`** (vs `86.2%` 1D), and **`FA@50%Rec = 0.29 km²`** (vs `0.32 km²` 1D). Strictly causal **`CUSUM`** matches at **`ROC = 0.970`** with the highest **`Recall @ 1% FAR = 14.9%`** and flags the subsiding embankment **13.5 months before collapse** (`<= 2019-03-12`: `ROC = 0.953`, `PR-AUC = 0.229`, `Rec@5%FAR = 73.9%`), whereas classical **Fukuzono `1/v`** fails on slow secondary-consolidation creep (`ROC = 0.435`, `PR-AUC = 0.012`).
2. **Pre-Specified Fixed-Lag `HST` + Moving-Block Bootstrap & Placebo Controls:**
   Without lag-selection overfitting (`fixed lag = 0d`, 400× moving-block bootstrap `block_len=4`), Sardoba's northern embankment (`C–D`) is dominated by **irreversible time-creep** (`RMS = 8.72 mm`, **`ΔR²_Time = 0.896` (`95% CI [0.078, 0.923]`)**, `v_T = −20.49 mm/yr` vs `ΔR²_Hydro = 0.005 [0.000, 0.017]` and dry-steppe placebo `RMS = 1.63 mm`, `ΔR²_Time = 0.012 [0.000, 0.158]`; western embankment `B–C` breach section: `ΔR²_Time = 0.740`). By contrast, healthy Shardara (`RMS = 2.53 mm`, `ΔR²_Time = 0.000`, `ΔR²_Hydro = 0.084 [0.003, 0.309]` vs placebo `0.166`) and Karatomar (`RMS = 1.71 mm`, `ΔR²_Time = 0.008`, `ΔR²_Hydro = 0.111 [0.026, 0.680]` vs placebo `0.054`) show zero irreversible creep and overlapping hydro CIs with their placebos.
3. **Early 2026 NISAR L-Band `GUNW` Cal/Val & First Cross-Sensor 2D (`S1 DESC + NISAR ASC`) in Northern Kazakhstan:**
   At local (`< 30 km`) dam/mine scale on Aktogay, **`NISAR RAW + quadratic deramp`** achieves **`MAE = 5.27 mm`** (full scene), **`r = +0.746`** on active deformation (`|S1| > 10 mm`, `MAE 12.34` vs Zero `13.13 mm`), and **`r = +0.688` (`RAW+lin`, `−2.50 mm` over 4 months ≈ `−7.5 mm/yr`)** on the dry TSF rockfill dam — consistent with our 1.5-year Sentinel-1 rate (`−6.01 LOS / −8.47 Up mm/yr`) and **outperforming provisional split-spectrum `UNW − IPS`** (`MAE 7.00 mm` full scene, `r = +0.537` active, `r = −0.004` `IPS+lin` on TSF dam) while retaining **`0.663` coherence in Nov–Dec snow**. Over 1D-only Kostanay, fusing **`Sentinel-1 DESC P166 + NISAR ASC P84`** achieves sub-millimeter urban closure (`−0.68 Up, −0.95 EW mm` on Rudny) and directly resolves **3D open-pit wall convergence** on the Sokolovsky and Sarbaisky iron-ore pits.

---

## 1. Study Areas & 10 m Sentinel-2 Verified Geometries (`aoi/*.geojson`)

<p align="center">
  <img src="docs/figures/fig1_study_area_s2_context.jpg" alt="Figure 1: 10m Sentinel-2 Optical Context and Digitized Polygons" width="100%"/>
</p>

*Figure 1. 10 m Sentinel-2 L2A optical context for all four Central Asian benchmark sites with digitized structure polygons (`all_touched=False`) and crest chainage axes (white dashed lines). **Panel A (post-breach `2020-05-24`)** shows the drained Sardoba Reservoir; the physical May 1, 2020 breach occurred on the western embankment (`B–C`, `40.3365°N, 68.4210°E`, Xie et al., 2022).*

---

## 2. Four-Site 2D SBAS Spatial Velocity Maps & Quantitative Audit

<p align="center">
  <img src="docs/figures/fig2_4site_2d_velocity_maps.jpg" alt="Figure 2: 2D Spatial Velocity Maps across 4 Central Asian Sites" width="100%"/>
</p>

*Figure 2. Local-background-referenced spatial deformation velocity maps (`2D Vertical Up-Down` for Sardoba, Shardara, and Aktogay; `1D DESC LOS` for Kostanay) with verified dam/TSF outlines (black), control polygons (green), 2 km scale bars, and the May 1, 2020 Sardoba breach location (star).*

| Site & Structure | Window & Orbits | QC (`nTri==0`) | Rel. LOS Vel (p05) | LODO Range | 2D (`Up`, `EW`) mm/yr | Crest `min` / `max \|dV/dS\|` | Dual `2σ` (Urban / Dam) | Deterministic Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Sardoba — North Dam (`C–D`)** | `2018-11..2020-04` 2D | **86.1%** (`99 px`) | **−20.09** (−26.70) | `[−20.6, −20.0]` | **(−22.98, −5.31)** | **−28.51** / `5.09 mm/yr/100m` (`β=7.3e-5`) | `±3.82 / ±10.76` | **SILENT_GEOTECHNICAL_CREEP** |
| **Sardoba — West Dam (`B–C` breach & `A–B`)** | `2018-11..2020-04` 2D | **100.0%** (`201 px`) | −10.10 (−19.86) | `[−10.9, −10.1]` | `(−9.52, −3.90)` | — | `±3.82 / ±10.76` | `STABLE_BELOW_2SIGMA` *(p05 −19.9 on B–C)* |
| **Shardara — Main Dam (5.3 km)** | `2025-04..2026-12` 2D | **97.3%** (`213 px`) | **−0.09** (−2.37) | `[−0.4, +0.5]` | `(+4.41, −4.66)`* | `−2.76` / `2.08 mm/yr/100m` (`OPERA DESC`) | `±5.87 / ±6.61` | **STABLE_BELOW_2SIGMA** |
| **Aktogay — TSF Rockfill Dam** | `2025-05..2026-12` 2D + NISAR | **62.1%** (`287 px`) | **−6.01** (−16.03) | `[−7.5, −6.0]` | **(−8.47, +3.76)** | **−29.81** / `6.66 mm/yr/100m` (`β=8.4e-5`) | `±1.14 / ±1.37` | **ACTIVE_EARTHWORKS_OR_MINING** |
| **Aktogay — Open Pit Benches** | `2025-05..2026-12` 2D | 71.0% (`4192 px`) | −1.81 (−12.63) | `[−2.5, −2.0]` | `(−2.63, +2.08)` | — | `±1.14 / ±1.37` | `STABLE_BELOW_2SIGMA` *(median)* |
| **Kostanay — SSGPO Crest** | `2025-04..2026-12` 1D (`P166`) | **92.7%** (`230 px`) | −1.52 (−10.22) | `[−1.4, −0.9]` | 1D *(see §5)* | **−8.63** *(west arc)* / `3.69 mm/yr/100m` | `±1.67 / ±12.01` | `STABLE_BELOW_2SIGMA` *(west bowl in p05)* |
| **Kostanay — SSGPO Wet Beach** | `2025-04..2026-12` 1D | 20.7% (`890 px`) | −17.72 (−46.47) | `[−18.4, −17.9]` | 1D | — | `±1.67 / ±12.01` | `ACTIVE_EARTHWORKS_OR_MINING` *(low QC: 20.7%)* |
| **Kostanay — Karatomar Dam** | `2025-04..2026-12` 1D | 81.8% (`130 px`) | **+0.02** (−4.84) | `[−0.1, +0.4]` | 1D *(see §5)* | — | `±1.67 / ±12.01` | **STABLE_HYDRO_ELASTIC** |

- ***`OPERA L4 TROPO` vs `height_correlation` Ablation on Shardara ([`results/shardara_tropo_ablation.json`](results/shardara_tropo_ablation.json)):*** `DESC` with native `OPERA TROPO` cut dry-dam velocity spatial noise by **3.7×** (`std = 1.42 mm/yr`, 5 steps > 4 mm, `dam − urban = −0.32 mm/yr`) compared to `ASC` with `height_correlation` (`std = 5.24 mm/yr`, 16 steps > 4 mm, `+6.27 mm/yr` residual lake-breeze bias).
- **QC Strictness Sensitivity ([`results/qc_sensitivity.json`](results/qc_sensitivity.json)):** Primary deforming dams are invariant across strict vs relaxed phase-closure masks:
  - *Sardoba North Dam:* `strict (nTri==0 & tCoh>=0.85, n=99): −20.09 (Up −22.98)` | `standard (n=99): −20.09 (Up −22.98)` | `relaxed (n=115): −19.77 (Up −22.98)` mm/yr.
  - *Aktogay TSF Rockfill Dam:* `strict (n=287): −6.01 (Up −8.47)` | `standard (n=287): −6.01 (Up −8.47)` | `relaxed (n=462): −7.81 (Up −8.47)` mm/yr.

---

## 3. Time-Series Kinematics & Geotechnical `HST` Model with Placebo Controls

<p align="center">
  <img src="docs/figures/fig3_4site_timeseries_and_water.png" alt="Figure 3: Four-Site Time Series and Sentinel-2 NDWI Reservoir Water Area" width="100%"/>
</p>

*Figure 3. Local-background-referenced median LOS displacement time series across all four sites paired with cloud-free Sentinel-2 NDWI reservoir water surface area (right axes, blue curves). On **Panel A**, Sardoba's northern breach wall continues subsiding monotonically even as the reservoir empties by >50% (`40.9 → 17.8 km²`), proving irreversible creep rather than elastic water-load response.*

| Zone (Dam vs Placebo Control) | Disp `RMS` | Fixed-0d `ΔR²_Time` `[95% Block-Boot CI]` | Fixed-0d `ΔR²_Hydro` `[95% Block-Boot CI]` | Exploratory `opt lag` | HST `v_T` (mm/yr) |
|---|---:|---:|---:|---:|---:|
| **Sardoba — North Dam** *(failed)* | **8.72 mm** | **0.896** `[0.069, 0.923]` | 0.005 `[0.000, 0.017]` | `0 d` (`R²=0.966`) | **−20.49** |
| *Sardoba — Dry Steppe Placebo* | *1.63 mm* | *0.012* `[0.000, 0.158]` | *0.007* `[0.003, 0.148]` | *36 d* (`R²=0.348`) | *−0.08* |
| **Shardara — Main Dam** *(healthy)* | 2.53 mm | **0.000** `[0.000, 0.204]` | 0.084 `[0.003, 0.309]` | `12 d` (`R²=0.663`) | +2.65 |
| *Shardara — Steppe Placebo* | *2.52 mm* | *0.016* `[0.000, 0.124]` | *0.166* `[0.007, 0.278]` | *12 d* (`R²=0.784`) | *−2.77* |
| **Karatomar — Dam** *(healthy)* | 1.71 mm | **0.008** `[0.000, 0.446]` | 0.111 `[0.026, 0.680]` | `60 d` (`R²=0.682`) | +7.31 |
| *Karatomar — North Steppe Placebo* | *2.40 mm* | *0.050* `[0.000, 0.408]` | *0.054* `[0.021, 0.552]` | *36 d* (`R²=0.758`) | *−42.76* |

---

## 4. Along-Crest Chainage Profiles (`|dV/dS|`) & Imbalanced Sardoba Pre-Breach Benchmark

<p align="center">
  <img src="docs/figures/fig4_4site_crest_profiles.png" alt="Figure 4: Along-Crest Chainage Deformation Profiles and Differential Settlement Gradients" width="100%"/>
</p>

*Figure 4. 1D along-crest chainage deformation profiles (`50 m` posting, `±70 m` transverse swath) and differential settlement gradients `|dV/dS|` (`mm/yr per 100 m`, orange shading) across all four embankments. Highlighted zones mark the May 1, 2020 Sardoba breach (`PK 6–8`), Shardara concrete HPP spillway, and the SSGPO western crest arc (Cluster 2).*

Evaluated strictly on `aoi/sardoba_2020.geojson` on the **identical intersection mask (`DESC_COMMON_MASK`: `94` dry northern dam px vs `9,637` background px = `15.4 km²`, `1.0%` positive)** so 1D and 2D methods share exact pixels and class prevalence:

| Detector (`DESC_COMMON_MASK`, identical `15.4 km²` bg) | ROC-AUC | PR-AUC | Recall @ 1% FAR | Recall @ 5% FAR | FA Area @ 50% Recall |
|---|---:|---:|---:|---:|---:|
| **2D Vertical `−Up` (ASC + DESC)** | **0.972** | **0.165** | 8.5% | **94.7%** | **0.29 / 15.4 km²** |
| Physics Persistence `−v · R²_deseas` (1D DESC) | 0.970 | 0.153 | 13.8% | 85.1% | 0.31 / 15.4 km² |
| Raw MintPy `−velocity` (1D DESC) | 0.971 | 0.153 | 10.6% | 86.2% | 0.32 / 15.4 km² |
| **Strictly Causal `CUSUM` (`drift=0.25 mm/step`, zero look-ahead)** | 0.970 | 0.144 | **14.9%** | 85.1% | 0.38 / 15.4 km² |
| **Fukuzono `1/v` Acceleration** *(Carlà et al., 2019 comparison)* | 0.435 | 0.012 | 3.2% | 3.2% | 12.75 / 15.4 km² |

*Full-swath 1D reference (`DESC_FULL_1D`, `tCoh >= 0.70` without `numTri==0` filtering, `21.2 km²` bg):* `Raw MintPy ROC=0.932, PR-AUC=0.061, FA@50%Rec=1.17 km²`; `Causal CUSUM` 13.5 months pre-breach (`<= 2019-03-12`): `ROC=0.953, PR-AUC=0.229, Rec@5%FAR=73.9%`; 3.5 months pre-breach (`<= 2020-01-18`): `ROC=0.929, PR-AUC=0.057, Rec@5%FAR=40.9%`. Comparing `DESC_FULL_1D` (`PR-AUC=0.061`) vs `DESC_COMMON_MASK` (`PR-AUC=0.153`) proves that **strict phase-closure QC masking is the primary false-alarm filter**, while 2D decomposition provides an additional high-precision boost (`+0.012 PR-AUC`, `+8.5% Rec@5%FAR`, `−9% FA area`).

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

## 6. Deep Learning Ablations (`src/kz_insar/models/`)

1. **Spatio-Temporal Anomaly Network (`st_anomaly_net.py`):** Modest gain over 1D Raw MintPy (`+0.009` DESC, `+0.027` ASC), but **outperformed by 2D Vertical `−Up` (`ROC = 0.972`, `Rec@5%FAR = 94.7%`)** and matched by causal `CUSUM` (`ROC = 0.970`).
2. **Multimodal Pixel Attribution (`multimodal_attr.py`) — Negative Result:** Even with non-circular, North+South balanced external labels (`Kostanay + Shardara`), pixel-level multimodal classification failed cross-region transfer on blind Sardoba (**Dam recall `4.6%`**, **Built-up recall `13.6%`**), confirming that GIS footprints + `ESA WorldCover 10m` + physical attribution outperform black-box pixel classifiers.
3. **C/L-Band Fusion U-Net (`c_l_fusion.py`):** On Aktogay East–West blind spatial CV, beats Zero and Naive NISAR on `|S1| > 10 mm` on both folds (`MAE −2.9..−3.1 mm`, `r: 0.24–0.38 → 0.36–0.58`), but cannot recover correlation where raw NISAR loses correlation (`Blind West |S1| > 15 mm`, `Naive r = +0.017`) and does not beat Zero on quiet desert (`3.3 mm`).

---

## 7. Explicit Limitations
- **In-situ ground truth:** No public piezometer, inclinometer, or leveling records are available for active Kazakh facilities (Shardara, Aktogay, SSGPO); satellite InSAR flags priority targets for field verification.
- **NISAR mission duration:** Scientific `GUNW` production began in June 2026 (5.5 months provisional `PR` archive as of Dec 2026), suitable for cumulative deformation and winter coherence cal/val rather than annual rates.
- **Spatial resolution (40 m SBAS vs 10 m PS-InSAR):** 40 m multi-looked HyP3 SBAS resolves dam-scale subsidence on Sardoba's northern (`C–D`) and western (`B–C`) walls, but cannot resolve the localized ~200 m differential-settlement pocket (`G2`) at the May 1, 2020 western breach (`40.3365°N, 68.4210°E`) mapped with 5-year 10 m PS-InSAR by Xie et al. (2022). 40 m SBAS is suited to regional Tier-1 screening, not local crack localization.
- **Sardoba baseline duration:** Core 2D evaluation covers the final 18 months pre-breach (`2018-11..2020-04`). Our vertical-dominated rate (`−22.98 mm/yr` median, `−28.51 mm/yr` min), small East–West component (`−5.31 mm/yr`), and `±3.82 mm/yr` urban stability floor closely match Xie et al. (2022, *JAG* 111:102849), who reported 5-year (`2015–2020`) secondary-consolidation subsidence averaging `32 mm/yr` (decaying over time), `< 5 mm/yr` East–West motion, `~4.7 cm` local differential settlement near the western breach, and `±5 mm/yr` surrounding stability.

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

# 1. Reproduce full 4-site audit, Figures 1–4, and JSON/CSV tables (no NASA auth needed)
python scripts/run_4site_physics_audit.py \
    --roots /path/to/kz_data /path/to/shardara_bundle \
    --out-dir outputs/physics_audit

# 2. Reproduce 2026 NISAR L-band 2D (Aktogay) & Cross-Sensor 2D (Kostanay) via HTTP 206 Range (requires NASA Earthdata ~/.netrc)
python scripts/run_nisar_2d_and_cross_sensor.py \
    --aktogay-dir /path/to/kz_data/sites/aktogay_mine \
    --kostanay-dir /path/to/kz_data/sites/kostanay_ssgpo_karatomar \
    --out-dir outputs/physics_audit
```

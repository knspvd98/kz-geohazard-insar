# KZ-GeoInSAR: Multi-Sensor 2D SBAS InSAR, Dam Geomechanics & 2026 NISAR L-Band Validation for Central Asian Geohazards

Open-source, reproducible Q1-grade research & engineering framework combining **Sentinel-1 (`ASC + DESC` 2D SBAS)**, **2026 NASA–ISRO NISAR L-band (`GUNW` + native split-spectrum `ionospherePhaseScreen` SBAS)**, **NASA `OPERA L4 TROPO`**, **Sentinel-2 10 m multispectral & NDWI water-area series**, **Open-Meteo ERA5 daily temperature**, and **classic geotechnical HST (`Hydrostatic–Season–Time`) + causal `CUSUM` auditing** across four contrasting dams and tailings storage facilities (TSFs) in Kazakhstan and Central Asia.

> **Core Empirical Findings:**
> 1. **Physics + 2D Geometry outperforms Deep Learning across unseen regions:** On 10 m Sentinel-2-verified polygons of the May 1, 2020 Sardoba breach wall (`3.8%` positive pixels), pure-physics **2D Vertical `−Up` (`ASC+DESC`)** achieves **`ROC-AUC = 0.864`, `PR-AUC = 0.333` (2× 1D Raw MintPy), `Recall @ 1% FAR = 17.8%` (5× 1D)** and **3.5× less false-alarm area** (`0.40` vs `1.41 km²`), while **strictly causal `CUSUM`** triggers **13.5 months before breach** (`ROC = 0.783`, `PR-AUC = 0.249`) where classical **Fukuzono `1/v`** fails (`ROC = 0.553`).
> 2. **Geotechnical HST model (`Hydrostatic–Season–Time`) with Placebo Controls cleanly separates failing vs. healthy dams:** Sardoba's breach wall is **`89.5%` irreversible time-creep** (`RMS = 8.20 mm`, `ΔR²_Time = 0.895`, `v_T = −19.28 mm/yr` vs dry-steppe placebo `RMS = 1.63 mm`, `ΔR²_Time = 0.000`). Crucially, placebo testing exposed that Shardara's apparent hydrostatic `ΔR²_Hydro = 0.362` (`RMS = 2.36 mm`) is matched by its natural steppe placebo (`ΔR²_Hydro = 0.378`, `RMS = 2.52 mm`), preventing overclaiming on sub-3 mm seasonal noise, while Karatomar dam (`ΔR²_Hydro = 0.381` vs placebo `0.132`) shows localized hydrostatic sensitivity.
> 3. **Early 2026 NISAR L-band `GUNW` Cal/Val & Cross-Sensor 2D (`S1 DESC + NISAR ASC`):** At local (< 30 km) dam/mine scale on Aktogay, **`NISAR RAW + quadratic deramp`** achieves **`MAE = 5.27 mm`**, **`r = +0.746`** on active signal (`|S1| > 10 mm`), and matches the TSF dam median within **`0.65 mm`** (`−9.53` vs `−8.88 mm`), **outperforming provisional split-spectrum `UNW − IPS`** (`MAE = 7.00 mm`, `r = +0.537`) while retaining `0.663` coherence in Nov–Dec snow. Over 1D-only Kostanay, fusing **`Sentinel-1 DESC P166 + NISAR ASC P84`** achieves sub-millimeter urban control closure (`−0.68 Up, −0.95 EW mm` on Rudny, `winter_coh = 0.722`).

---

## 1. Multi-Site 2D SBAS, Chainage & Physical Attribution (`scripts/run_4site_physics_audit.py`)

All polygons (`aoi/*.geojson`) and crest centerlines (`src/kz_insar/geomechanics.py`) were digitized on cloud-free 10 m Sentinel-2 L2A imagery (`all_touched=False`).

| Site & Structure | Window & Orbits | QC (`nTri==0`) | Rel. LOS Vel (p05) | LODO Range | 2D (`Up`, `EW`) mm/yr | Crest `min` / `max \|dV/dS\|` | Dual `2σ` (Urban / Dam) | Deterministic Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Sardoba — North Dam** *(breach `2020-05-01`)* | `2018-11..2020-04` 2D | 49.3% (`450 px`) | **−18.39** (−27.85) | `[−19.4, −18.7]` | **(−21.32, −4.11)** | **−28.51** / `5.09 mm/yr/100m` (`β=7.3e-5`) | `±3.82 / ±10.76` | **SILENT_GEOTECHNICAL_CREEP** |
| **Sardoba — West Dam** | `2018-11..2020-04` 2D | 96.8% (`637 px`) | −8.57 (−20.21) | `[−8.8, −8.2]` | `(−8.78, −3.07)` | — | `±3.82 / ±10.76` | `STABLE_BELOW_2SIGMA` *(vs natural floor)* |
| **Shardara — Main Dam (5.3 km)** | `2025-04..2026-12` 2D | 92.7% (`621 px`) | **−0.89** (−5.60) | `[−1.3, −0.5]` | `(+3.69, −5.72)`* | `+0.72` / `5.48 mm/yr/100m` | `±5.87 / ±6.61` | **STABLE_BELOW_2SIGMA** |
| **Aktogay — TSF Containment Dam** | `2025-05..2026-12` 2D + NISAR | 25.0% (`410 px`) | **−16.97** (−33.12) | `[−17.7, −16.6]` | **(−19.72, +1.33)** | **−40.12** / **`12.85 mm/yr/100m`** (`β=1.6e-4`) | `±1.14 / ±1.37` | **ACTIVE_EARTHWORKS_OR_MINING** |
| **Aktogay — Open Pit Benches** | `2025-05..2026-12` 2D | 71.0% (`4192 px`) | −1.81 (−12.63) | `[−2.5, −2.0]` | `(−2.63, +2.08)` | — | `±1.14 / ±1.37` | `STABLE_BELOW_2SIGMA` *(zone median)* |
| **Kostanay — SSGPO Crest** | `2025-04..2026-12` 1D (`P166`) | 95.0% (`665 px`) | +0.46 (−7.28) | `[+0.4, +0.9]` | 1D only | **−8.63** *(west arc)* / `3.69 mm/yr/100m` | `±1.67 / ±12.01` | `STABLE_BELOW_2SIGMA` *(west-arc bowl in p05)* |
| **Kostanay — SSGPO Wet Beach** | `2025-04..2026-12` 1D | 17.1% (`646 px`) | −19.86 (−48.53) | `[−20.7, −20.2]` | 1D only | — | `±1.67 / ±12.01` | **INCONCLUSIVE_QC** *(masked: moisture bias)* |
| **Kostanay — Karatomar Dam** | `2025-04..2026-12` 1D | 81.8% (`130 px`) | **+0.02** (−4.84) | `[−0.1, +0.4]` | 1D only | — | `±1.67 / ±12.01` | **STABLE_HYDRO_ELASTIC** |

*\*Quantitative `OPERA L4 TROPO` vs `height_correlation` ablation on Shardara:* `DESC` with native `OPERA TROPO` cut dam velocity spatial noise by **2.1×** (`std = 2.72 mm/yr`, 5 steps > 4 mm, `dam − urban = −1.10 mm/yr`) compared to `ASC` with `height_correlation` (`std = 5.82 mm/yr`, 14 steps > 4 mm, `+6.70 mm/yr` residual lake-breeze bias).

**QC Strictness Sensitivity (`qc_sensitivity.json`):** Velocities on both primary deforming dams are invariant to phase-closure filtering:
- **Sardoba North Dam:** `strict (nTri==0 & tCoh>=0.85, n=449): −18.38 mm/yr (Up −21.30)` | `standard (n=450): −18.39 (Up −21.32)` | `relaxed (n=521): −18.60 (Up −21.32)`.
- **Aktogay TSF Dam:** `strict (n=403): −16.77 mm/yr (Up −19.64)` | `standard (n=410): −16.97 (Up −19.72)` | `relaxed (n=1499): −20.41 (Up −19.72)`.

---

## 2. Geotechnical HST Variance Decomposition (`Hydrostatic–Season–Time` + Placebo Controls)

Linear-creep HST model fit with cloud-free Sentinel-2 water-area series and Open-Meteo ERA5 daily temperature, explicitly audited against non-dam **Placebo Controls**:

| Zone (Dam vs Placebo Control) | Disp `RMS` | S2 Scenes | Opt. Lag `τ` | Total `R²` | `ΔR²_Time` | `ΔR²_Hydro` | `ΔR²_Therm` | HST `v_T` (mm/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sardoba — North Dam** *(failed)* | **8.20 mm** | 39 | `0 d` | **0.967** | **0.895** | 0.009 | 0.018 | **−19.28** |
| *Sardoba — Dry Steppe Placebo* | *1.63 mm* | 39 | `36 d` | *0.348* | *0.000* | *0.058* | *0.213* | *−0.08* |
| **Shardara — Main Dam** *(healthy)* | 2.36 mm | 40 | `12 d` | 0.617 | 0.002 | 0.362 | 0.012 | +1.26 |
| *Shardara — Steppe Placebo* | *2.52 mm* | 40 | `12 d` | *0.784* | *0.008* | *0.378* | *0.029* | *−2.77* |
| **Karatomar — Dam** *(healthy)* | 1.71 mm | 21 | `60 d` | 0.682 | 0.007 | **0.381** | 0.111 | +7.31 |
| *Karatomar — North Steppe Placebo* | *2.40 mm* | 21 | `36 d` | *0.758* | *0.198* | *0.132* | *0.393* | *−42.76* |

---

## 3. Imbalanced Pre-Breach Early-Warning Benchmark on Sardoba (`3.8%` Positive Pixels)

Evaluated strictly on `aoi/sardoba_2020.geojson` (`521` northern dam px vs `13,249` background px covering `21.2 km²` of irrigated fields, dry steppe, and town; `tCoh >= 0.70`):

| Detector (DESC unless noted) | ROC-AUC | PR-AUC | Recall @ 1% FAR | Recall @ 5% FAR | FA Area @ 50% Recall |
|---|---:|---:|---:|---:|---:|
| **2D Vertical `−Up` (ASC + DESC, Pure Physics)** | **0.864** | **0.333** | **17.8%** | **63.1%** | **0.40 / 15.4 km²** |
| Raw MintPy `−velocity` (DESC) | 0.857 | 0.174 | 3.6% | 40.1% | 1.41 / 21.2 km² |
| Physics Persistence `−v · R²_deseas` (DESC) | 0.855 | 0.174 | 3.5% | 41.5% | 1.42 / 21.2 km² |
| **Strictly Causal `CUSUM` (`drift=0.25 mm/step`, zero look-ahead)** | **0.825** | 0.160 | **6.1%** | 30.1% | 1.75 / 21.2 km² |
| Causal `CUSUM` **13.5 months pre-breach** (`<= 2019-03-12`) | **0.783** | **0.249** | — | **34.7%** | — |
| Causal `CUSUM` **3.5 months pre-breach** (`<= 2020-01-18`) | **0.850** | 0.170 | — | **35.1%** | — |
| **Fukuzono `1/v` Acceleration** *(Carlà et al., 2019 comparison)* | 0.553 | 0.054 | 2.9% | 5.6% | 4.17 / 21.2 km² |

---

## 4. 2026 NISAR L-Band `GUNW` Cal/Val (`RAW+quad` vs Provisional IPS) & Cross-Sensor 2D (`scripts/run_nisar_2d_and_cross_sensor.py`)

Streamed Track `135 DESC` (13 pairs) & `170 ASC` (12 pairs) on Aktogay plus Track `84 ASC` (13 pairs) on Kostanay via HTTP 206 Range (`0` HyP3 credits), referenced to broad natural steppe:

- **Per-IFG IPS sign check (quiet steppe, `n=13`):** `RAW = 2.50 mm` → `UNW − IPS = 2.26 mm` (−10%) vs `UNW + IPS = 2.98 mm` (+19%).
- **Winter snow coherence retention:** Aktogay TSF Dam summer `0.762` → **Nov–Dec snow `0.663`**; Kostanay SSGPO crest/slope **Nov–Dec `0.513–0.569`** (Rudny urban `0.722`).
- **Cumulative SBAS Cal/Val on Aktogay (`2026-06-23 → 2026-12-08` vs overlapping S1 `DESC`, steppe-referenced):**
  - **`NISAR RAW + quadratic deramp` (best local performer):** Full scene `MAE = 5.27 mm` (`RMSE = 7.20`), **Active `|S1| > 10 mm` `MAE = 12.32 mm` (beats Zero `13.13 mm`), `r = +0.746`**, and **TSF Dam median `−9.53 mm` vs `S1 −8.88 mm` (`0.65 mm` agreement!)**.
  - **Provisional split-spectrum `UNW − IPS`:** At local 25 km scale, `IPS + lin` (`MAE 12.94`) and `IPS + quad` (`MAE 7.00`, `r = +0.537`) underperform `RAW + quad` because provisional split-spectrum estimation noise exceeds smooth local ionospheric curvature.
- **Kostanay Cross-Sensor 2D (`Sentinel-1 DESC P166 + NISAR ASC P84`, Jun–Dec 2026 cumulative mm):**
  - `ctrl_rudny_urban (n=207)`: **`(−0.68 Up, −0.95 EW mm)`** — sub-millimeter cross-sensor closure!
  - `karatomarskoe_dam (n=25)`: `(−2.93 Up, −0.09 EW mm)` — stable.
  - `ssgpo_west_arc_cluster2 (n=23)` / `ssgpo_slope (n=166)`: `(−0.37 Up, +7.73 EW mm)` / `(−0.65 Up, +6.60 EW mm)` — confirms no rapid vertical collapse on SSGPO during H2 2026 within the `±5–6 mm` cross-sensor floor.

---

## 5. Deep Learning Ablations & Honest Negative Results (`src/kz_insar/models/`)

1. **Module A v2 (`st_anomaly_net.py`):** Modest gain over 1D Raw MintPy (`+0.009` DESC, `+0.027` ASC), but **outperformed by zero-training 2D Vertical `−Up` (`ROC = 0.864, PR-AUC = 0.333`)** and matched by causal `CUSUM`.
2. **Module B v2 (`multimodal_attr.py`) — Negative Result:** Even with non-circular, North+South balanced external labels (`Kostanay + Shardara`), pixel-level multimodal land-cover classification failed cross-region transfer on blind Sardoba (**Dam recall `4.6%`**, **Built-up recall `13.6%`**), confirming that GIS footprints + `ESA WorldCover 10m` + physical attribution outperform black-box pixel classifiers.
3. **Module C v3 (`c_l_fusion.py`):** On Aktogay East–West blind CV, beats Zero and Naive NISAR on `|S1| > 10 mm` on both folds (`MAE −2.9..−3.1 mm`, `r: 0.24–0.38 → 0.36–0.58`), but cannot recover correlation where raw NISAR itself loses correlation (`Blind West |S1| > 15 mm`, `Naive r = +0.017`) and does not beat Zero on quiet desert (`3.3 mm`).

---

## 6. Quick Reproduction

```bash
# 1. Full 4-site pure-physics audit, along-crest chainage, HST + ERA5, PR-AUC/1/v & Leaflet portal (no NASA auth needed)
python scripts/run_4site_physics_audit.py \
    --roots /path/to/kz_data /path/to/shardara_bundle \
    --out-dir outputs/physics_audit

# 2. 2026 NISAR L-band GUNW native ionospherePhaseScreen & SBAS benchmark on Aktogay (requires NASA Earthdata ~/.netrc or env vars)
python scripts/run_nisar_ips_sbas_aktogay.py \
    --aktogay-dir /path/to/kz_data/sites/aktogay_mine \
    --out-dir outputs/physics_audit
```

# KZ-GeoInSAR: Multi-Sensor 2D SBAS InSAR, Dam Geomechanics & 2026 NISAR L-Band Validation for Central Asian Geohazards

Open-source, reproducible Q1-grade research & engineering framework combining **Sentinel-1 (`ASC + DESC` 2D SBAS)**, **2026 NASA–ISRO NISAR L-band (`GUNW` + native split-spectrum `ionospherePhaseScreen` SBAS)**, **NASA `OPERA L4 TROPO`**, **Sentinel-2 10 m multispectral & NDWI water-area series**, **Open-Meteo ERA5 daily temperature**, and **classic geotechnical HST (`Hydrostatic–Season–Time`) + causal `CUSUM` auditing** across four contrasting dams and tailings storage facilities (TSFs) in Kazakhstan and Central Asia.

> **Core Empirical Findings:**
> 1. **Physics + 2D Geometry outperforms Deep Learning across unseen regions:** On 10 m Sentinel-2-verified polygons of the May 1, 2020 Sardoba breach wall (`3.8%` positive pixels), pure-physics **2D Vertical `−Up` (`ASC+DESC`)** achieves **`ROC-AUC = 0.864`, `PR-AUC = 0.333` (2× 1D Raw MintPy), `Recall @ 1% FAR = 17.8%` (5× 1D)** and **3.5× less false-alarm area** (`0.40` vs `1.41 km²`), while **strictly causal `CUSUM`** triggers **13.5 months before breach** (`ROC = 0.783`, `PR-AUC = 0.249`) where classical **Fukuzono `1/v`** fails (`ROC = 0.553`).
> 2. **Geotechnical HST model (`Hydrostatic–Season–Time`) cleanly separates failing vs. healthy dams:** Sardoba's breach wall is **`89.5%` irreversible time-creep** (`ΔR²_Time = 0.895` vs `ΔR²_Hydro = 0.009`), whereas healthy operational **Shardara** (`ΔR²_Time = 0.002` vs `ΔR²_Hydro = 0.362`, 12-day lag) and **Karatomar** (`ΔR²_Time = 0.007` vs `ΔR²_Hydro = 0.381`) are governed by reversible hydrostatic/thermal response.
> 3. **Early 2026 NISAR L-band `GUNW` SBAS validation on Aktogay TSF:** Retains high L-band coherence through Nov–Dec snow (`0.663` vs `0.762` summer); after MintPy-equivalent linear deramp, NISAR SBAS matches Sentinel-1 C-band on Aktogay's TSF dam (`−11.57` vs `−10.51 mm` with native `UNW − IPS`; `r = +0.510..+0.602` on active signal) while revealing a key provisional-product caveat on local split-spectrum IPS referencing over metallic industrial structures.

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

*\*Methodological note on Shardara 2D:* `DESC` ran with native `OPERA TROPO` (`dam_rel = −1.10 mm/yr`), while `ASC` fell back to `height_correlation` (`dam_rel = +6.70 mm/yr`), which projects into `(+3.69 Up, −5.72 EW)` — still within the `±6.61 mm/yr` `2σ` noise floor.

---

## 2. Geotechnical HST Variance Decomposition (`Hydrostatic–Season–Time` + ERA5 Temp + S2 NDWI)

Linear-creep HST model (`y(t) = c₀ + v_T·t + b₁·H(t−τ) + b₂·H(t−τ)² + b_T·T_air(t) + A_s sin + A_c cos`) fit with cloud-free Sentinel-2 water-area series and Open-Meteo ERA5 daily temperature:

| Dam | S2 Water Scenes (Area Range) | ERA5 Temp Range | Optimal Lag `τ` | Total `R²` | `ΔR²_Time` (Irreversible Creep) | `ΔR²_Hydro` (Water Load) | `ΔR²_Therm/Seas` | HST `v_T` (mm/yr) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Sardoba — North Dam** *(failed)* | 39 (`17.8–40.9 km²`) | `−2.9..+35.4 °C` | `0 d` | **0.967** | **0.895 (89.5%)** | 0.009 (0.9%) | 0.018 (1.8%) | **−19.28** |
| **Shardara — Main Dam** *(healthy)* | 40 (`105.0–121.7 km²`) | `−3.7..+37.6 °C` | `12 d` | 0.617 | **0.002 (0.2%)** | **0.362 (36.2%)** | 0.012 (1.2%) | +1.26 |
| **Karatomar — Dam** *(healthy)* | 21 (`16.3–22.9 km²`) | `−30.2..+29.4 °C` | `60 d` | 0.682 | **0.007 (0.7%)** | **0.381 (38.1%)** | 0.111 (11.1%) | +7.31* |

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

## 4. 2026 NISAR L-Band `GUNW` Native `ionospherePhaseScreen` & SBAS Validation (Aktogay)

Streamed 13 consecutive Track 135 `DESC` `NISAR L2 GUNW` pairs (`2026-06-23 → 2026-12-08`, 14 dates, full rank `13/13`, 100% valid `ionospherePhaseScreen`) via HTTP 206 Range (`scripts/run_nisar_ips_sbas_aktogay.py`) and benchmarked against overlapping Sentinel-1 C-band SBAS (`2026-07-02 → 2026-11-23`):

- **Per-interferogram IPS physical sign validation (quiet steppe, `n=13` pairs):** `RAW = 2.50 mm` → **`UNW − IPS = 2.26 mm` (−10% noise)** vs `UNW + IPS = 2.98 mm` (+19% worse).
- **Winter snow coherence retention on Aktogay TSF Dam:** Summer median `0.762`, **Nov–Dec 2026 snow median `0.663`**.
- **Inverted L-band SBAS vs Sentinel-1 C-band (`80 m` common grid, LOS `sign = −1`):**
  - `NISAR RAW` (no deramp): Full-scene `MAE = 16.97 mm` (dominated by orbital/ionospheric planar ramp).
  - **`NISAR RAW + MintPy-equiv linear deramp`**: Full-scene `MAE = 5.99 mm`, Quiet steppe `4.46 mm`; **beats Zero baseline** on both `|S1| > 10 mm` (`MAE 12.13` vs `12.74 mm`, `r = +0.554`) and **TSF Dam** (`MAE 10.44` vs `10.60 mm`, `r = +0.522`).
  - **`NISAR (UNW − IPS) + linear deramp`**: Boosts spatial correlation across the entire scene (**Full scene `r: +0.095 → +0.464`**, **Quiet steppe `r: +0.231 → +0.702`**, **Active `|S1| > 10 mm` `r: +0.554 → +0.602`**) and matches the **Aktogay TSF Dam median within `1.06 mm`** (`−11.57 mm` vs `S1 −10.51 mm`, `r = +0.510`). *Cal/Val caveat:* referencing provisional IPS-corrected stacks to a small metallic industrial plant (`aktogay_plant_ctrl`) introduced a ~13 mm constant datum offset across the scene, showing that IPS-corrected NISAR SBAS should be referenced to broad natural terrain.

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

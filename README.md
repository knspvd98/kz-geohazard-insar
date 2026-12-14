# KZ-GeoInSAR: Multi-Sensor 2D SBAS InSAR & Pure-Physics Geohazard Monitoring for Central Asian Dams and Tailings

Open-source, reproducible research & engineering framework combining **Sentinel-1 (`ASC + DESC` 2D SBAS)**, **NISAR L-band (`GUNW`)**, **NASA `OPERA L4 TROPO`**, **Sentinel-2 10 m multispectral & NDWI water-area time series**, and **reviewer-proof statistical auditing (`LODO`, 1000× Bootstrap, dual `2σ` limits, strictly causal CUSUM)** across four contrasting dams and tailings storage facilities in Kazakhstan and Central Asia.

> **Core Empirical Finding:** Across 4 Central Asian sites evaluated on 10 m Sentinel-2-verified GeoJSON polygons, **transparent physics-based methods** (local background referencing, 2D `Up-Down / East-West` decomposition, strictly causal `CUSUM`, Sentinel-2 NDWI hydro-elastic coupling, and within-scene `ΔRGB/ΔBSI` attribution) **match or outperform Deep Learning baselines** with zero cross-region domain shift and full physical interpretability.

---

## 1. Benchmark Sites & Verified Quantitative Audit (`scripts/run_4site_physics_audit.py`)

All polygons (`aoi/*.geojson`) were digitized and verified against cloud-free 10 m Sentinel-2 L2A imagery (`all_touched=False`). Velocities are referenced to each site's local stable control (`urban_control` / `natural_control`).

| Site & Structure | Period & Geometry | QC (`nTri==0`) | Rel. LOS Vel (p05) | LODO Range | 2D (`Up`, `EW`) mm/yr | Dual `2σ` (Urban / Dam) | Detrended Hydro `r` | Deterministic Physical Attribution |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Sardoba — North Dam** (breach `2020-05-01`) | `2018-11..2020-04` 2D (`P71+P151`) | 49.3% (`450 px`) | **−18.39** (−27.85) | `[−19.4, −18.7]` | **(−21.32, −4.11)** | `±3.82` | `−0.017` | **SILENT_GEOTECHNICAL_CREEP** *(irreversible vertical settlement independent of 40.9→17.8→40.9 km² reservoir cycle)* |
| **Sardoba — West Dam** | `2018-11..2020-04` 2D | 96.8% (`637 px`) | **−8.57** (−20.21) | `[−8.8, −8.2]` | `(−8.78, −3.07)` | `±3.82` | `−0.115` | **SILENT_GEOTECHNICAL_CREEP** |
| **Sardoba — Irrigated Fields** | `2018-11..2020-04` 2D | 76.5% (`7891 px`) | −4.76 (−18.65) | `[−4.8, −4.4]` | `(−6.22, +0.02)` | `±3.82` | `+0.329` | **AGRICULTURAL_SUBSIDENCE** *(separated from dams)* |
| **Shardara — Main Dam (5.3 km)** | `2025-04..2026-12` 2D (`P71+P151`) | 92.7% (`621 px`) | **−0.89** (−5.60) | `[−1.3, −0.5]` | `(+3.69, −5.72)` | `±5.87 / ±6.61` | `+0.102` | **STABLE_BELOW_2SIGMA** *(S2 water 105.0–121.7 km²)* |
| **Aktogay — TSF Containment Dam** | `2025-05..2026-12` 2D (`P85+P34`) + NISAR | 25.0% (`410 px`) | **−16.97** (−33.12) | `[−17.7, −16.6]` | **(−19.72, +1.33)** | `±1.14 / ±1.37` | `n/a` | **ACTIVE_EARTHWORKS_OR_MINING** *(vertical settlement + strong S2 surface change)* |
| **Aktogay — Open Pit Benches** | `2025-05..2026-12` 2D | 71.0% (`4192 px`) | −1.81 (−12.63) | `[−2.5, −2.0]` | `(−2.63, +2.08)` | `±1.14 / ±1.37` | `n/a` | **STABLE_BELOW_2SIGMA** *(zone median; local benches in p05 tail)* |
| **Kostanay — SSGPO Crest** | `2025-04..2026-12` 1D (`DESC P166`) | 95.0% (`665 px`) | +0.46 (−7.28) | `[+0.4, +0.9]` | 1D only | `±1.67 / ±12.01` | `−0.246` | **STABLE_BELOW_2SIGMA** *(median stable; 23 localized west-crest hotspots in p05 tail)* |
| **Kostanay — SSGPO Wet Beach** | `2025-04..2026-12` 1D | 17.1% (`646 px`) | −19.86 (−48.53) | `[−20.7, −20.2]` | 1D only | `±1.67 / ±12.01` | `−0.283` | **INCONCLUSIVE_QC** *(masked: moisture phase bias / unwrapping failure)* |
| **Kostanay — Karatomar Dam** | `2025-04..2026-12` 1D | 81.8% (`130 px`) | **+0.02** (−4.84) | `[−0.1, +0.4]` | 1D only | `±1.67 / ±12.01` | `−0.773*` | **STABLE_HYDRO_ELASTIC** *(\*n=9 ice-free summer scenes; indicative)* |

*(Note: `voroshilovskoe_breach_2024` was excluded from 40 m 10×2 HyP3 SBAS after Go/No-Go v2 showed severe snowmelt decorrelation and insufficient pixel count across the narrow embankment.)*

---

## 2. Exact-Polygon Pre-Breach Benchmark on Sardoba (May 1, 2020 Breach)

Evaluated strictly on `aoi/sardoba_2020.geojson` (`sardoba_north_dam` vs combined urban + agricultural background, `tCoh >= 0.70`), with **zero training data**:

| Method (DESC: 521 dam px vs 11,438 bg px) | ROC-AUC | Dam Median | Background Median | Dam/BG Contrast |
|---|---:|---:|---:|---:|
| **2D Vertical `−Up` (ASC + DESC, Pure Physics)** | **0.849** | **+21.32 mm/yr** | +5.14 mm/yr | 4.1× |
| Raw MintPy `−velocity` (DESC) | 0.844 | +18.70 mm/yr | +4.47 mm/yr | 4.2× |
| Physics Persistence `−v · R²_deseas` (DESC) | 0.842 | +17.41 mm/yr | +2.74 mm/yr | **6.4×** |
| **Strictly Causal CUSUM (`drift=0.25 mm/step`, zero look-ahead)** | **0.818** | **+15.66 mm** | +3.73 mm | 4.2× |
| Raw MintPy `−velocity` (ASC: 912 vs 12,109 px) | 0.757 | +17.11 mm/yr | +8.40 mm/yr | 2.0× |

**Causal Early-Warning Timeline (Pure-Physics CUSUM, zero future look-ahead):**
- `<= 2019-03-12` (**13.5 months before breach**): `ROC-AUC = 0.772` | Dam `p90 = 5.9 mm` vs BG `p90 = 2.1 mm`
- `<= 2020-01-18` (**3.5 months before breach**): `ROC-AUC = 0.837` | Dam `p90 = 22.9 mm` vs BG `p90 = 13.0 mm`
- `<= 2020-04-23` (**8 days before breach**): `ROC-AUC = 0.818` | Dam `p90 = 26.3 mm` vs BG `p90 = 15.0 mm`

---

## 3. Deep Learning Ablations & Honest Negative Results (`src/kz_insar/models/`)

We also benchmarked three PyTorch CUDA architectures against transparent baselines and report **both gains and failures** honestly:

1. **Module A v2 (`st_anomaly_net.py`) — Long-Wavelength Background + Persistence Net:**
   Modest improvement over raw 1D MintPy `-velocity` on blind Sardoba (`+0.009` DESC, `+0.027` ASC on the same pixel mask) and higher Dam/BG contrast, but **surpassed by pure-physics 2D Vertical `−Up` (`AUC = 0.849`)** and matched by zero-training `Causal CUSUM` (`AUC = 0.837` 3.5 months pre-breach).
2. **Module B v2 (`multimodal_attr.py`) — Negative Result (Cross-Region Shortcut & Feature Overlap):**
   When trained with non-circular external labels (`kostanay_stage2.geojson` + `shardara_dam` ESA WorldCover 10 m, balanced North + South dams) and tested blindly on Sardoba, pixel-level multimodal classification failed cross-region transfer (**Sardoba dam recall = `4.6%`**, **Built-up recall = `13.6%`**, collapsing `92.3%` of dry earth embankment pixels into `Cropland`). Pixel-level optical change + DEM cannot replace GIS structure footprints + `ESA WorldCover 10m`; therefore, production attribution uses the transparent physical classifier in `physics_suite.py`.
3. **Module C v3 (`c_l_fusion.py`) — Coherence-Floored S1 C-band (40 m) + NISAR L-band (80 m) Fusion U-Net (Aktogay 2-Fold East–West Blind Split):**
   - **Works on real deformation (`|S1| > 10 mm`):** beats both `Zero` and `Sign-Aligned Naive NISAR` on **both** folds (`Blind East`: `MAE 11.73` vs `13.39 / 14.65 mm`, `r: +0.340 → +0.521`; `Blind West`: `MAE 17.52` vs `21.96 / 20.55 mm`, `r: +0.237 → +0.356`; `Blind East |S1| > 15 mm`: `MAE 15.28` vs `19.18 / 18.37 mm`, `r: +0.380 → +0.576`).
   - **Documented failure boundaries:** (a) on `Blind West |S1| > 15 mm`, raw NISAR itself loses correlation with S1 (`Naive r = +0.017`), so Module C v3 improves RMSE (`33.91` vs `35.61 mm`) but trails Naive MAE (`27.88` vs `26.58 mm`); (b) on quiet background desert (`~95%` of pixels), `Zero baseline` (`MAE 3.28–3.35 mm`) remains stronger than NISAR sums (`6.85–7.06 mm`) and Module C v3 (`3.92–6.08 mm`).

---

## 4. Repository Structure & Reproduction

- `configs/sites.json` — 4 active sites + archived Voroshilovskoe boundary case
- `aoi/*.geojson` — 10 m Sentinel-2-verified polygons for Sardoba, Shardara, Aktogay, and Kostanay
- `src/kz_insar/network.py` — 100%-closed-triangle SBAS builder, MintPy 1.6.4 + native `OPERA L4 TROPO` wrapper (`MPLBACKEND=Agg`), MintPy-convention 2D decomposition (`-sin(inc)*sin(az)` with conditioning check)
- `src/kz_insar/physics_suite.py` — local background subtraction, vectorized de-seasonalized OLS + F-test acceleration, causal CUSUM, Sentinel-2 NDWI hydro-elastic coupling, deterministic physical attribution
- `src/kz_insar/validation.py` — LODO, 1000× Bootstrap 95% CI, dual urban/natural `2σ` detection limits
- `scripts/run_4site_physics_audit.py` — one-command 4-site audit, 300-DPI summary figure, and interactive Leaflet portal (**Esri World Imagery / CartoDB Light**)

```bash
python scripts/run_4site_physics_audit.py \
    --roots /path/to/kz_data /path/to/shardara_bundle \
    --out-dir outputs/physics_audit
```

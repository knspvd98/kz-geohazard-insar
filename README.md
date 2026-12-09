# KZ-GeoInSAR: Multi-Sensor InSAR & Physics-Informed Deep Learning for Central Asian Geohazards

Open-source, end-to-end research & engineering framework combining **Sentinel-1C (`ASC + DESC` 2D SBAS)**, **NISAR L-band (`GUNW`)**, **NASA `OPERA L4 TROPO` (ECMWF HRES 9 km)**, **Sentinel-2 multispectral change**, and **PyTorch CUDA Deep Learning** for monitoring critical dams, tailings storage facilities (TSFs), and open-pit mine slopes across Kazakhstan and Central Asia.

Designed to run cleanly on **Google Colab Pro (L4 / A100 GPU + Google Drive)** with zero-disk-bloat HTTP Range streaming (`~300–500 MB` per site instead of `50+ GB` raw ZIPs).

---

## Benchmark Sites (`configs/sites.json`)

| Site ID | Structure & Hazard Regime | Role | Verified ASF Archive |
|---|---|---|---|
| `sardoba_breach_2020` | Sardoba Dam (breach `2020-05-01`, flooded Turkestan, KZ) | **Blind Positive Ground Truth** (held out from training!) | S1 `ASC P71` (71 dates) + `DESC P151` (67 dates) |
| `voroshilovskoe_breach_2024` | Voroshilovskoe Dam (breach `2024-03-30`, Almaty) | **Hard-Case Boundary Truth** (snowmelt/winter limits) | S1 `ASC P56` (67) + `DESC P107` (60) |
| `kostanay_ssgpo_karatomar` | SSGPO Tailings + Karatomar Dam + Sokolovsky/Sarbaisky Pits | Harsh-winter 1D benchmark (`-20` to `-115 mm/yr`) | S1 `DESC P166` (48) + NISAR `A/D` |
| `shardara_dam` | Shardara Mega-Dam (5.2 km³, Syr Darya) | Year-round **2D (`Up-Down` + `East-West`)** + hydro-loading | S1 `ASC P71` (88) + `DESC P151` (97) + NISAR |
| `aktogay_mine` | Aktogay Copper Pit + Tailings (KAZ Minerals) | Semi-arid **2D S1C + native MintPy NISAR L-band** fusion | S1 `ASC P85` (77) + `DESC P34` (31) + **57 NISAR GUNW** |

---

## Deep Learning Modules (`src/kz_insar/models/`)

1. **Module A (`st_anomaly_net.py`) — Self-Supervised Spatio-Temporal Anomaly & Acceleration Detector:**
   Separates broad common-mode atmospheric/seasonal background from localized nonlinear/accelerating deformation (`dv/dt`, inverse-velocity precursor) across entire frames without pre-drawn polygons. Validated strictly via **Leave-One-Site-Out CV** and a **blind pre-breach test on Sardoba (2018–2020)**.
2. **Module B (`multimodal_attr.py`) — Multimodal Attribution (`InSAR + Sentinel-2 RGB/NIR/SWIR/NDWI + DEM`):**
   Gated attention fusion separating *Silent Geotechnical Creep*, *Active Earthworks / Tailings Spigotting*, *Reversible Hydro-Elastic Cycles*, and *Agricultural / Atmospheric Artifacts*.
3. **Module C (`c_l_fusion.py`) — Physics-Informed C-band (40 m) + NISAR L-band (80 m) Fusion U-Net:**
   Super-resolves L-band NISAR onto the 40 m grid with phase-conservation consistency to bridge C-band winter snow gaps.

---

## Google Colab Pro Quickstart

1. Push this repository to your GitHub account.
2. In **Google Colab**, open the **Secrets** panel (🔑 icon on the left) and add:
   - `EARTHDATA_USER` — your NASA Earthdata username
   - `EARTHDATA_PASS` — your NASA Earthdata password
3. Run notebooks in order on Colab Pro (**Runtime → Change runtime type → L4 or A100 GPU, High-RAM**):
   - `notebooks/00_colab_setup_and_recon.ipynb` — mounts Drive, installs `micromamba` + `GDAL` + `MintPy` (~45s), checks HyP3 credits & plans closed-loop SBAS networks.
   - `notebooks/01_build_2d_sbas_dataset.ipynb` — submits/streams HyP3 pairs via HTTP Range, downloads `OPERA L4 TROPO`, runs MintPy SBAS + 2D `ASC/DESC` decomposition + native `prep_nisar.py`, exports compact cubes to Drive.
   - `notebooks/02_train_geohazard_dl.ipynb` — trains & evaluates Modules A, B, C on CUDA GPU with strict **Leave-One-Site-Out** and blind Sardoba pre-breach validation.
   - `notebooks/03_portal_and_audit.ipynb` — runs LODO/bootstrap statistical audit, generates multi-site interactive Leaflet dashboard & 300-DPI figures.

---

## Methodological Standards
- **Zero un-looped bridges:** every cross-winter bridge is placed inside a 2×2 closed phase-triangle quad (`build_closed_loop_sbas_network`).
- **Real tropospheric correction:** NASA `OPERA L4 TROPO-ZENITH` (ECMWF HRES ~9 km) via native MintPy `tropo_opera`.
- **Honest uncertainty:** dual reporting of *urban best-case floor* AND *natural/embankment 2σ limit*, plus LODO and 1000× bootstrap 95% CI.
- **No secrets in Git:** `.gitignore` strictly blocks `.netrc`, `.env`, and heavy raster/HDF5 data.

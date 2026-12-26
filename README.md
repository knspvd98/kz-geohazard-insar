# CrestGuard

**Operational Limits of Sentinel-1 InSAR for Embankment Dam Failure Screening: Matched Validation and False-Alarm Analysis**

Dias Konyspayev — Kostanay Regional University, Kostanay, Kazakhstan (`knspvd@gmail.com`)

An operational audit of free Sentinel-1 InSAR for embankment dam failure screening: matched US external validation, missing-epoch SBAS variance correction, temporally restricted (pre-event-only) multiphysics ablation, independent holdout and tailings-dam transfer audits, and pixel-verified forensic audits of major global water-retaining dam failures.

## Summary of Findings

- **Central Asian transfer (Sardoba, Voroshilov, and 5 external sites):** At Sardoba, spatial contrast at the May 2020 breach zone (G2) attenuated over five full seasons (`18.08` to `5.06 mm/yr`). A logarithmic-time model reduced 62--90 d forecast RMSE by `23%` at Sardoba (`2.87` vs. `3.72 mm` persistence) but did not beat persistence at any of the five external facilities. Under the `150 m` baseline geometry, top-5% spatial contrast anomalies repeated between consecutive seasons in `12/169` cases at Sardoba and `1/24` cases externally.
- **[Kazakhstan inspection replay](results/kz/README.md)** across four reservoirs and two tailings facilities. At the 30-day cutoff, absolute LOS speed placed the Voroshilovskoye breach within the first 25 m inspected on both tracks using the primary axis. Normalized contrast change missed on both. The outcome depends on geometry and represents one retrospective event.
- **US pilot (`n = 33`) and matched confirmatory validation (`n = 148/149` usable, `0` future-date leaks):** For each evaluation date `t_e`, two independent 180-day SBAS networks are inverted: a target window ending at the pre-event cutoff `t_c = t_e - 30 d` and a baseline window ending at `t_e - 365 d` (subscripts `30` and `365` denote lead times, not window lengths). An initial apparent `C30 - V30` gap (`Δ = +0.120 [-0.032, +0.310]`) vanished after 1:3 matching on crest length (`238.6` vs. `234.2 m`, KS `p = 0.693`), orbit, and calendar season (`Δ = +0.005 [-0.050, +0.064]` on `n = 132`; fixed `M = 6`: `C30 = 0.612`, `V30 = 0.608`, `Δ = +0.004 [-0.074, +0.081]`). Same-patch intensification `D_local^spatial` achieved `AUC = 0.610 [0.502, 0.713]` on geotechnical incidents and `0.438` on overtopping negative controls (`n = 16`). At the frozen pilot threshold (`20.6 mm/yr`), `C30` flagged `8/34 (23.5%)` cases and `23/98 (23.5%)` controls, producing `87.2 [76.5, 97.7]` false-alarm episodes per 100 dam-years across `209.9` observed dam-years (`82.1--90.5` for fixed-`M` contrast).
- **Missing-epoch SBAS variance bias and pre-event normalization:** Dropping `15 -> 12 -> 10` epochs (`n = 44` controls) inflated raw `M0` by `+46.6%` and `+83.3%`, with `90.9%` (`20/22`) of alarms at 20 ep/100 dy occurring at `<= 12` epochs. At `FAR ≈ 20 ep/100 dy` (`19.74` unconfirmed over `111.46` control dam-years), hit rates were `0/34` (`0/7` failures) for `M0` and `2/34` (`1/7` failures) for `M2`/`M4`. Combined pre-event design-matrix normalization (`M2`) limited synthetic inflation to `+2.9%` (`15 -> 12`) and `+6.9%` (`15 -> 10`), whereas `M4` adds the Gaussian extreme-value spatial-multiplicity correction `M2 / sqrt(2 ln(max(N, 2)))` and `M5` abstains below `13` epochs. At in-sample thresholds on the strongest confirmed failure (`Lake Kimble Dam`, `1/7`), unconfirmed false-alarm rate (`111.46` dam-years) fell from `35.89` (`40` ep, `M0`) to `10.77` (`12` ep, `M2`) and `3.59` (`4` ep, `M4`), and 2-window confirmed control rates (`101.19` dam-years) fell from `21.74` (`22` ep) to `2.96` (`3` ep, `M2`) and `0.99` (`1` ep, `M4`). Because thresholds were selected in-sample and 2-window persistence was evaluated only on continuous control stacks, prospective sensitivity under 2-window confirmation remains untested; broad defect detection (`n = 21`: `AUC 0.455--0.513`) remains near chance.
- **Temporally restricted multiphysics 49-dam ablation and transfer audits:**
  - Optical and SAR wetness proxies (Sentinel-2 seepage index, Sentinel-1 RTC backscatter) showed limited discrimination across the 44 US dams at one day (AUC 0.439 and 0.581, respectively). On the geotechnical subset, fusion and InSAR alone both scored 0.796.
  - On hydrological overtopping (`n = 4` vs. `12`), single-feature 7-day ERA5-Land rainfall `z`-score achieved `AUC = 0.729` with a wide CI (`0.417--0.958`) crossing chance, while the combined hydrological model scored `0.333` (`0.083--0.604`), reflecting small-sample fragility.
  - On the **frozen 82-dam internal holdout split** of the same 148-dam US cohort, the primary multiphysics fusion collapsed from pilot `AUC = 0.758` to holdout `0.553` (below standalone InSAR `0.654`).
  - On **33 tailings storage facilities** (`131` windows, `12` geotechnical failures, `2` overtopping, `19` controls), 2D InSAR deformation AUCs stayed near chance (`0.518` at 30 d, `0.544` at 7 d), while raw 365-day coherence reached `0.741`.
- **Forensic audits of four large water-retaining dam failures (`z = 17--19` verified polygons):**
  - `Toddbrook (2019)`: near-breach auxiliary spillway collapse (arrested by emergency drawdown); apparent `+9.14 mm/yr` 2D SBAS contrast (`-1.55` vs. `-10.69 mm/yr` intact) is a working hypothesis of vegetated-slope coherence/moisture bias; `31` coherent concrete PS scatterers right on the collapsed chute show near-zero velocity (median `-0.44 mm/yr`; CCD `z_drop,14d = +1.89`).
  - `Edenville (2020)`: localized SBAS LOS trough (`-6.33` vs. `-0.69 mm/yr`) is contradicted by opposite-sign PS-InSAR (`+4.68 mm/yr`, `n = 14`) and flat 12-day CCD (`+1.10`) → ambiguous/unconfirmed.
  - `Swar Chaung (2018)`: `0` usable C-band PS scatterers (PS-InSAR uninformative); 2D SBAS (`+6.42` vs. `-0.28 mm/yr`) and CCD (`-0.01`) show no subsidence.
  - `Spencer (2019)`: ASC LOS SBAS only (no descending 2D decomposition, PS-InSAR, or CCD); no subsidence across either earthen breach (`+7.95` vs. `+1.21 mm/yr`).

**Operational takeaway:** Separating screening into (1) variance-normalized multi-year InSAR (`M2`/`M4`) for chronic geotechnical creep and (2) independent short-lead (`lead = 1 d`) hydrometeorological storm gates (`ERA5-Land`/`GloFAS`) should be treated strictly as a proposed hypothesis for prospective testing rather than a validated operational alarm system.

![Missing-epoch SBAS variance bias and pre-event normalization](paper/figures/fig8_stage11_variance_far.png)

![Temporally restricted multiphysics 49-dam ablation](paper/figures/fig9_stage12_multiphysics_ablation.png)

## Repository Layout

- `scripts/` -- Processing and evaluation scripts (including `run_stage11_step1_variance.py`, `run_stage11_step1_epoch_drop.py`, `run_stage11_forensic_figure.py`, `compute_primary_mech_sensitivity.py`, `build_pilot_cohort.py`, `fetch_hydro.py`, `fetch_eo_channels.py`, `evaluate_pilot.py`, `analyze_ps_ccd.py`, and `launch_ps_ccd_kaggle.py`), asset generation (`build_paper_assets.py`), synthesis figures (`make_synthesis_figures.py`), verified polygon/forensic scripts (`build_verified_polygons.py`, `recompute_and_plot_journal.py`), and integrity checks (`verify_manuscript_numbers.py`).
- `results/` -- Lightweight summary CSV/JSON archives (`stage0_4_sardoba/`, `stage5_transfer/`, `stage6_us_pilot/`, `stage7_us_external/`, `followup/stage9/`, `followup/stage10/`, `stage11_sbas_variance/`, `stage12_multiphysics_pilot/`, `stage13_ps_ccd_water_dams/`, `large_dams_verified/`).
- `paper/` -- LaTeX source (`main.tex`, `supplementary.tex`, `refs.bib`), generated macros/tables (`generated/`), and publication figures (`figures/`).
- `tests/` -- Unit and integrity tests covering cohort guards, pre-event-only SBAS scoring, evaluation logic, and manuscript hygiene.

## Verification

```bash
git clone https://github.com/knspvd98/crestguard.git
cd crestguard
python3 -m pip install -r requirements-replay.txt
export CRESTGUARD_WORK_ROOT="$PWD/outputs"
python3 scripts/replay_pilot.py
python3 scripts/compute_primary_mech_sensitivity.py
python3 scripts/verify_manuscript_numbers.py
CRESTGUARD_WORK_ROOT="$PWD/matched-audit" python3 scripts/replay_pilot.py --matched-dates
```

The replay was tested on Python 3.12.5. For the broader processing test suite install `python3 -m pip install -e '.[dev,sbas]'` in a separate environment and run `PYTHONPATH=scripts:src python3 -m pytest -q tests/`.

Use a fresh work root. It contains the stage directories directly, without a second `outputs/` level. The offline replay rebuilds the 49-site cohort, computes the 147 site-by-lead rows from archived scene summaries, joins the archived hydrology and InSAR inputs, and checks four CSV tables. The sensitivity script regenerates Table S8 in `results/stage11_sbas_variance/`. Full SBAS and PS/CCD processing still requires imagery and intermediate stacks.

The pilot uses a fixed 45 m corridor on each side of the crest. Historical JRC occurrence included observations after some cutoffs. The per-site footprint changes and AUC comparisons are in `results/stage12_multiphysics_pilot/mask_audit.csv` and `mask_sensitivity.csv`. The matched-date replay excludes the one extra Sentinel-2 date and checks 54 model AUCs. The historical AUC column comes from commit `0ea8b9e`, file `results/stage12_multiphysics_pilot/pilot_ablation_metrics.csv`. Earlier water-filtered caches are incompatible. This retrospective replay checks observation dates, not real-time product availability.

## License

MIT. See `CITATION.cff` for citation metadata.

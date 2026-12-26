# Stage 7 Confirmatory External Validation & Operational FAR Audit

- **Plan SHA-256:** `101b34c5690bcc408b72fe3594c5badcf5b4ab5175ffe132f5a301d56fbe9e1b`
- **Pass A `site_scores.csv` SHA-256:** `967e21d42253e3fd0322f90946def6feb25925b56fa4a3e26242495968880d89`
- **Cohort completeness:** 148/149 dams complete (`445/447` windows `ok`, `2` `catalog_gap` on `S7_0328`, `0` SBAS failures, `0` future-date leaks, `0` signature failures).
- **FAR completeness:** 109/110 eligible controls (`2,556` `ok`, `60` `catalog_gap`, `0` SBAS failures, `0` future-date leaks, `0` `.part`).

## Key Findings

1. **Covariate balance (`primary_geotech`, n = 132: 34 cases, 98 controls):**
   - Crest length: `238.55 m` vs `234.25 m` (KS `p = 0.6927`, MWU `p = 0.7787`).
   - Open crest fraction: `1.00` vs `1.00` (KS `p = 0.8141`).
   - 30-day epochs: `14.00` vs `14.00` (KS `p = 0.9746`).
2. **Primary discrimination (`primary_geotech`, n = 132):**
   - `d_local_spatial`: ROC-AUC **`0.6098 [0.5021, 0.7125]`**, AP `0.3394` (baseline `0.2576`).
   - `d_local`: `0.5723 [0.4610, 0.6837]` vs `d_peak`: `0.4919 [0.3772, 0.6056]` (`delta = +0.0804 [-0.0204, +0.1837]`, `P>0 = 94.1%`; all combined `P>0 = 95.8%`).
   - `c30_full`: `0.5699 [0.4571, 0.6777]` vs `v30_full`: `0.5651 [0.4508, 0.6753]` (`delta = +0.0048 [-0.0495, +0.0639]`). Stage 6's `+0.120` gap disappeared after length matching.
   - `fixed_M` (`M = 6` non-overlapping centers, `n = 85`): `c30_fixed_M = 0.6115`, `v30_fixed_M = 0.6077` (`delta = +0.0038 [-0.0738, +0.0808]`); abstention rate `36.1%`.
3. **Negative control (`secondary_hydro_overtop`, n = 16: 4 failures, 12 controls):**
   - `d_local_spatial = 0.4375 [0.1667, 0.7083]`, `c30_full = 0.4583`, `v30_full = 0.3958` (null, matching physics).
4. **Operational False-Alarm Audit (90-day episode clustering):**
   - `combined` (`109` controls, `209.94` dam-years): `T_high_spec (20.6 mm/yr)` = **`87.2 [76.5, 97.7]`** episodes/100 dy (`183` episodes); `T_balanced (19.4)` = **`89.1 [78.4, 99.8]`**; `T_legacy_20 (20.0)` = **`88.1 [77.6, 98.8]`**.
   - `c_fixed_M` (`74` controls, `142.59` dam-years): `T_high_spec` = **`82.1 [68.6, 95.5]`**; `T_balanced` = **`90.5 [77.0, 104.2]`**; `T_legacy_20` = **`88.4 [74.8, 101.9]`**.
   - Seasonality: abstention peaks in July (`7.7%`, summer vegetation decorrelation) and drops to `0.0%` in Oct–Nov; alert rates peak in October (`18.9%`) vs April (`7.5%`).

## Conclusion

Raw single-shot C-band SBAS thresholds are unsuitable for automated emergency alerting (~0.8–0.9 false-alarm episodes per dam per year). Causal same-patch contrast intensification (`d_local_spatial`) retains modest, mechanism-specific value for relative inspection ranking (5/34 vs 3.35 random at 10% budget).

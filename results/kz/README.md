# Kazakhstan embankment inspection replay

The unit of comparison is a 25 m inspection segment along a candidate axis. This retrospective experiment asks whether a change in local LOS deformation contrast places that segment closer to a documented breach than absolute LOS speed. A second analysis describes screening workload across assets with unknown outcomes. Repeated months, tracks and neighbouring centres are dependent observations.

## Scope

Four reservoir embankments (Voroshilovskoye, Shardara, Karatomar and Upper Tobol) and two tailings facilities (Aktogay and SSGPO) use the same scoring code. Only Voroshilovskoye has a target in this analysis. The index date is 30 March 2024, at day precision. The target is a figure-based estimate from [Fig. 7a](https://doi.org/10.3389/feart.2025.1638088), projected separately onto each axis after profiling. The ±12.5 m band is a sensitivity assumption, with no surveyed confidence interval. The other dates are observation anchors only. The March and November anchors represent different seasons.

## Measurement

* For each track, restrict the network to the inclusive 180 days ending 365, 180 and 30 days before the anchor. Compare 30 against 365 as primary and 180 against 365 separately. Use at least four dates spanning 30 days, six spanning 60 days at baseline, latest scene within 36 days, connected pairs, reference coherence ≥0.45, ≥15 reference pixels per pair and ≥150 connected background pixels. Retain each LOS separately.
* The window run uses separate atmospheric fits and pair networks after slicing the stack. The seasonal diagnostic reuses archived pairs with potential later information in the upstream corrections. Never combine their denominators. Native grid steps are recorded in networks.csv. Sampling interval does not establish location accuracy.
* Primary geometry follows the existing Voroshilovskoye axis, a 25 m inland offset from the other reservoir shorelines, and the existing tailings lines. Alternative uses the older Voroshilovskoye shoreline, 35 m inland on other reservoirs and 25 m inland on tailings. Visual sensitivity uses independently traced features from [Esri World Imagery Wayback](https://livingatlas.arcgis.com/wayback/) releases 15045 and 64776. Release dates are not capture dates. Traces may cover different lengths and have no survey validation. The retained bank corridor limits recovery of displaced axes. The visual layer is retrospective and does not replace the primary result.
* Use the same pixels in both windows, within 10 m of the line, finite rates, coherence ≥0.4, at least two dry Sentinel-2 observations in 2020 and no positive NDWI in valid samples within 6 m. The Aktogay exclusion west of easting 417400 m is fixed. The mask can miss later shoreline changes. No JRC input. Regional geometry and imagery differ from US NAIP and 3DEP screening.
* At 5 m spacing require two usable pixels in each of three contiguous 25 m cells and three or more common centres. Speed is the absolute central median rate. Spatial contrast averages half the absolute outer difference and the absolute deviation of the centre from the outer mean. M0 differences the two contrasts. M2 divides each by its own gamma_comb before differencing. M4 divides the maximum M2 by sqrt(2 log n) for n common centres. In the location tables method M2 denotes the ranking and its site score is M4. Fixed-M and other network adjustments appear in scores.csv. The US check replays the archived numerical scores without changing the published endpoint.
* A hit means the projected target lies in the highest ranked 25 m interval. Break ties by increasing chainage. The curve accumulates union length in rank order. Chance is the fraction of eligible centres whose intervals contain the target. Coverage measures the union of inspectable intervals relative to axis length. Report non-evaluable cases explicitly. The 95th percentiles from 98 US geotechnical controls are illustrative workload thresholds. Flag frequency cannot estimate false alarms without verified outcomes.

## Seasonal diagnostic

The 43 archived blocks yield 105 usable track-months of 162 across the five unlabelled sites, representing 80 unique site-months. The 180-day comparison gives 64 usable track-months. M4, M0 and speed respectively exceed their own reference thresholds 6, 39 and 52 times in 105. Three M4 flags occur at Aktogay and three at Upper Tobol. On shared centres M2, M0 and speed peaks recur within 25 m in 29, 30 and 26 of 81 adjacent months, with considerable overlap in the inputs. Across 55 annual pairs the counts are 0, 1 and 0. At Shardara the median displacement of the M2 peak between primary and visually traced lines is 720 m across 60 comparisons. Such shifts include changes in support. They do not measure physical movement.

At Voroshilovskoye both winter tracks have 22 pixels near the primary axis and 14 usable pixels, yet zero valid centres. The visual trace gives one centre. The warm-season archive has only one baseline acquisition and last observations 94 and 102 days old at the target cutoff. These are abstentions. The previously reported 5 m match used another design.

## Separate window fits at Voroshilovskoye

Grid spacing of 8 × 12 m recovers 24 common centres per track along the primary axis (140 of 194.6 m inspectable). The last scenes are 24 and 23 February, 35 and 36 days before the event. The target projects to 86.94 m along this axis. A uniformly chosen eligible centre would cover the projected point in 5/24 cases per track. The two tracks observe the same event.

| 29 February 2024 cutoff | Peak distance ASC / DESC | Length needed ASC / DESC |
|---|---:|---:|
| Absolute LOS speed | 10.56 / 4.44 m | 25 / 25 m |
| M0 | 39.44 / 50.56 m | 120 / 65 m |
| M2 | 39.44 / 50.56 m | 120 / 65 m |

The primary speed peak is unique on ASC and tied at three centres on DESC, all three covering the target. The ASC hit has only 1.94 m of margin to the segment boundary. Opposite signed central rates (−24.4 and +20.1 mm/year) do not establish vertical settlement. The visually traced axis yields one M2 hit on DESC. On visual ASC only one of four equal speed maxima covers the target. The older shoreline fails coverage. At 180 days none of the three rules covers the target on either evaluable axis. These results favour speed for this retrospective inspection task. They cannot establish prospective event detection.

## All six sites

All 24 window networks pass the primary checks. The table gives 30-day results on the primary geometry. Speed and M0 are in mm/year. M4 uses the normalization in the US replay. Coverage is the percentage of the entire candidate line reachable by eligible intervals.

| Site | Track | Coverage | Speed | M0 | M4 |
|---|---|---:|---:|---:|---:|
| Voroshilovskoye | ASC | 72.0% | 24.43 | 8.56 | 1.244 |
| Voroshilovskoye | DESC | 72.0% | 20.08 | 8.68 | 1.376 |
| Shardara | ASC | 95.9% | 32.14 | 7.81 | 0.790 |
| Shardara | DESC | 95.9% | 43.70 | 10.73 | 0.917 |
| Karatomar | DESC | 92.3% | 32.77 | 8.33 | 1.124 |
| Upper Tobol | DESC | 71.3% | 37.64 | 11.89 | 1.512 |
| Aktogay | ASC | 27.8% | 81.74 | 15.84 | 1.753 |
| SSGPO | DESC | 98.0% | 54.92 | 15.95 | 1.796 |

At the illustrative US thresholds (54.10 for speed, 13.72 for M0 and 1.847 for M4), speed and M0 flag only the two tailings sites. M4 flags none. No rule selects the known breach site. Localization conditional on already inspecting a dam is therefore a separate finding from portfolio screening.

Seven networks have logged unresolved atmospheric trends. The filtered sensitivity drops all pairs touching warned dates and refits locally. This changes the graph but retains the original within-window atmospheric processing. At 30 days Aktogay loses baseline recency and SSGPO moves above the M4 threshold (1.895). At 180 days Karatomar and Upper Tobol have too few epochs and SSGPO lacks recent support. Neither Voroshilovskoye orbit has reported warnings.

For Shardara the latest archived and newly processed comparisons use identical acquisition dates despite a one-day offset in anchor dates. M2 peaks move by 80 m ASC and 600 m DESC. Several processing steps changed together, including grid spacing. Treat exact peak locations as sensitive to the workflow. The complete comparisons are in processing.csv.

## Reproduction

Use Python 3.12 with the project dependencies. Set OUT to the workspace outputs directory. Keep the original dam_stage7_results/cohort_checkpoints below OUT, the optical caches under sibling work/dams and work/shardara, and dam_transfer_merged/dam_transfer.zip and vorosh_crest (3).zip under ~/Downloads. Unpack trend.csv and the raw directory of stage_kz.zip into OUT/kz. Input fingerprints are in inputs.csv. From the repository root run

    PYTHONPATH=scripts:src python scripts/kz_reproduce.py "$OUT"

The command checks the US reference, regenerates coverage, profiles, comparisons, maps and stage_kz.zip. Compare numerical CSV values rather than compressed file bytes. To reacquire missing windows only, use scripts/kz_worker.py with a temporary directory and the required part numbers, then scripts/kz_collect.py with OUT. This requires the owner's private Kaggle environment. The worker uses the pinned upstream processor and a live satellite catalogue. The saved pair arrays define the replay inputs. Local results exclude raw worker logs and credentials.

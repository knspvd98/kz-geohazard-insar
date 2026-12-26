# Follow-up results

This snapshot records analyses performed after the Stage 7 manuscript. The manuscript and its original results are archived separately. The tables below include negative results and exploratory checks. Together they document where the screening method gained measurement stability and where predictive performance remained limited.

| Analysis | Finding | Evidence |
|---|---|---|
| Stage 8, rolling false alarms and feature screening | At approximately 20 false episodes per 100 dam-years, the original local spatial contrast detected 0 of 34 incidents at the 30-day cutoff. The control series was also used to calibrate the threshold. | [False-alarm table](stage8/far_dls_summary.csv), [feature comparisons](stage8_features/) |
| Stage 9, held-out fusion test | The primary fusion score fell from AUC 0.758 in the pilot to 0.553 on 82 evaluable held-out dams. Standalone local spatial contrast reached 0.654 on the same holdout. | [Metrics](stage9/holdout_metrics.csv), [paired comparisons](stage9/holdout_paired_diffs.csv), [frozen protocol](stage9/frozen_holdout_protocol.json) |
| Stage 10, area-based tailings analysis | With 12 geotechnical cases and 19 controls, the 30-day area-based contrast had AUC 0.518 and the 7-day score 0.544. Coherence and search-area size differed between groups. | [Metrics](stage10/metrics_2d.csv), [confounder audit](stage10/confounder_audit_2d.csv) |
| Stage 11, acquisition sampling | In a 44-control stress test, reducing 15 acquisitions to 10 increased the raw score by a median 83.27%. The increase after combined normalization was 6.88%. Cohort discrimination stayed near AUC 0.60. | [Stress test](stage11/epoch_drop_stress_test_summary.csv), [AUC](stage11/method_comparison_auc.csv), [false alarms at matched detection counts](stage11/far_at_k_of_7_failures.csv) |
| Complementary sampling diagnostic | An exploratory 45-control sensitivity check retained common physical centers. A separate graph-based normalization changed AUC from 0.610 to 0.630 on the development cohort. The paired interval for the difference included zero. | [Thinning](sampling_diagnostic/thinning.csv), [comparison](sampling_diagnostic/comparison.csv), [leave-one-date-out](sampling_diagnostic/leave_one_date_out.csv) |
| Four water-retaining dams | Edenville and Spencer have ascending LOS results. Swar Chaung and Toddbrook also have two-orbit vertical and east-west estimates. Toddbrook's M4 stayed below its baseline on both orbits at every tested lead from 180 to 7 days, despite a 7.89 mm/year vertical velocity contrast near the damaged spillway. | [Metrics](water_dams/phase2_metrics.csv), [per-orbit results](water_dams/phase2_summary.json), [figures](water_dams/figures/) |

## Interpretation

The four-dam analysis is retrospective. Damage locations were known for the spatial comparisons. Only Edenville had a positive M4 at the 7-day cutoff under the summary's orbit selection rule. These four cases do not establish sensitivity or false-alarm rates. LOS and vertical velocities describe different quantities. A signed M4 above zero indicates growth relative to the baseline, with no independently validated alert threshold in this case series.

The matched-detection false-alarm table in Stage 11 uses thresholds chosen to attain detection counts on the studied cases. Continuous controls and isolated pre-event cutoffs have different evaluation schedules. Treat this table as exploratory.

## Snapshot provenance

The source analyses used repository revision `b122d63` and cached satellite products. Selected analysis tables and finished figures are included here. The four-dam JSON uses repository-relative paths for the two historical benchmarks and preserves the computed values. Large radar archives, scene downloads, notebook logs, and local credentials are excluded. The snapshot does not reproduce raw processing from scratch.

[SHA-256 checksums](SHA256SUMS)

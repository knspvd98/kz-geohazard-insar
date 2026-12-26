"""Rebuild pilot features and scores offline from archived scene summaries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from fetch_eo_channels import build_grid_and_masks, compute_eo_features

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "results/stage12_multiphysics_pilot"
WORK = Path(os.environ.get("CRESTGUARD_WORK_ROOT", "outputs"))
OUT = WORK / "stage12_multiphysics_pilot"


def run_script(name):
    subprocess.run([sys.executable, str(REPO / "scripts" / name)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-dates", action="store_true",
                        help="Restrict to original scene dates for the water-mask sensitivity analysis")
    args = parser.parse_args()
    if args.matched_dates and OUT.exists():
        raise FileExistsError("Use a separate, empty work root for the matched-date audit")
    run_script("build_pilot_cohort.py")
    sites = json.loads((OUT / "pilot_cohort.json").read_text())["sites"]
    by_site = {s["site"]: s for s in sites}
    records = json.loads((ARCHIVE / "corridor_observations.json").read_text())
    if len(records) != 49 or {r["site"] for r in records} != set(by_site):
        raise ValueError("Unexpected pilot coverage")
    audit = pd.read_csv(ARCHIVE / "mask_audit.csv").set_index("site")
    rows = []
    for record in records:
        site = record["site"]
        meta = by_site[site]
        n = int(build_grid_and_masks(meta)["corridor_mask"].sum())
        if (record["mask_policy"] != "geometry_only_v1" or record["jrc_ok"]
                or n != record["n_corridor_px"] or n != audit.loc[site, "corridor_px"]
                or record["incident_date"] != meta["incident_date"]):
            raise ValueError(f"Incompatible footprint or event date for {site}")
        for key in ("s1_obs", "s2_obs", "ls_obs"):
            if args.matched_dates:
                if pd.notna(audit.loc[site, key + "_removed"]):
                    raise ValueError(f"Cannot recreate original dates for {site}")
                extra = str(audit.loc[site, key + "_added"]).split("|")
                record[key] = [obs for obs in record[key] if obs["date"] not in extra]
            if any(obs["date"] >= meta["incident_date"] for obs in record[key]):
                raise ValueError(f"Post-cutoff observation for {site}")
        for row in compute_eo_features(record):
            truncated = dict(record)
            for key in ("s1_obs", "s2_obs", "ls_obs"):
                truncated[key] = [o for o in record[key] if o["date"] <= row["cutoff_date"]]
            check = next(x for x in compute_eo_features(truncated) if x["lead_days"] == row["lead_days"])
            pd.testing.assert_series_equal(pd.Series(row), pd.Series(check))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "features_eo.csv", index=False)
    (OUT / "features_hydro.csv").write_bytes((ARCHIVE / "features_hydro.csv").read_bytes())
    run_script("evaluate_pilot.py")
    if args.matched_dates:
        keys = ["kind", "lead_days", "subcohort", "model_or_feature"]
        scores = pd.read_csv(OUT / "pilot_ablation_metrics.csv").set_index(keys)
        audit_scores = pd.read_csv(ARCHIVE / "mask_sensitivity.csv").set_index(keys)
        pd.testing.assert_series_equal(scores.loc[audit_scores.index, "auc"],
                                       audit_scores["corridor_matched_dates_auc"], check_names=False)
        print("Matched-date replay verified all archived model AUCs.")
        return
    for name in ("features_eo", "pilot_ablation_metrics", "pilot_mechanism_breakdown",
                 "pilot_global_5_scores"):
        filename = name + ".csv"
        pd.testing.assert_frame_equal(pd.read_csv(OUT / filename),
                                      pd.read_csv(ARCHIVE / filename),
                                      rtol=1e-6, atol=1e-6)
    print("Offline pilot replay matched all four archived tables.")


if __name__ == "__main__":
    main()

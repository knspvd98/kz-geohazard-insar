"""Automated verification of manuscript macros, citations, references, and editorial hygiene."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

BANNED_CLICHES = (
    "delve",
    "unprecedented",
    "paradigm shift",
    "game-changer",
    "game changer",
    "robust framework",
    "holistic",
    "groundbreaking",
    "revolutioniz",
    "seamless",
    "testament to",
    "tapestry",
)


def parse_macros(macros_path: Path) -> dict[str, str]:
    text = macros_path.read_text()
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", text))


def parse_bib_keys(bib_path: Path) -> set[str]:
    text = bib_path.read_text()
    return set(re.findall(r"@\w+\{([^,\s]+),", text))


def check_text_hygiene(text: str, name: str) -> list[str]:
    errors = []
    low = text.lower()
    for phrase in BANNED_CLICHES:
        if phrase in low:
            errors.append(f"{name}: contains banned phrase '{phrase}'")
    for token in ("TODO", "TBD", "FIXME", "??"):
        if token in text:
            errors.append(f"{name}: contains placeholder token '{token}'")
    return errors


def check_citations_and_refs(tex_text: str, bib_keys: set[str], name: str) -> list[str]:
    errors = []
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_text))
    for grp in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_text):
        for key in (k.strip() for k in grp.split(",")):
            if key and key not in bib_keys:
                errors.append(f"{name}: undefined citation '{key}'")
    for ref in re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", tex_text):
        if ref not in labels:
            errors.append(f"{name}: undefined label reference '{ref}'")
    return errors


def check_macro_sources(macros: dict[str, str], manifest_path: Path) -> list[str]:
    if not manifest_path.exists():
        return []
    errors = []
    expected = json.loads(manifest_path.read_text())
    for k, v in expected.items():
        if k not in macros:
            errors.append(f"macros.tex: missing macro '\\{k}'")
        elif str(macros[k]) != str(v):
            errors.append(f"macros.tex: '\\{k}'={macros[k]!r} != expected {v!r}")
    return errors


def check_v2_archived_numbers(repo_dir: Path) -> list[str]:
    """Verify key Stage 11, Stage 12, and verified v3 large-dam numbers appear verbatim."""
    errors: list[str] = []
    paper_dir = repo_dir / "paper"
    res_dir = repo_dir / "results"
    main_tex = (paper_dir / "main.tex").read_text() if (paper_dir / "main.tex").exists() else ""
    supp_tex = (paper_dir / "supplementary.tex").read_text() if (paper_dir / "supplementary.tex").exists() else ""
    both = main_tex + "\n" + supp_tex

    # Only run v2 archive checks when the archived files are present in repo_dir
    s11_drop = res_dir / "stage11_sbas_variance" / "epoch_drop_stress_test_summary.csv"
    s11_far = res_dir / "stage11_sbas_variance" / "far_at_k_of_7_failures.csv"
    s11_audit = res_dir / "stage11_sbas_variance" / "far_episode_audit.csv"
    if s11_drop.exists() and s11_far.exists() and s11_audit.exists():
        import csv

        with s11_drop.open() as f:
            drop_rows = {(r["drop_to_k"], r["metric"]): r for r in csv.DictReader(f)}
        m0_10 = f"{float(drop_rows[('10', 'M0_raw')]['med_pct_change']):.1f}"
        m0_12 = f"{float(drop_rows[('12', 'M0_raw')]['med_pct_change']):.1f}"
        m2_10 = f"{float(drop_rows[('10', 'M2_norm_diff_comb')]['med_pct_change']):.1f}"
        m2_12 = f"{float(drop_rows[('12', 'M2_norm_diff_comb')]['med_pct_change']):.1f}"
        for label, tok in [
            ("Stage11 M0_raw 15->10%", m0_10),
            ("Stage11 M0_raw 15->12%", m0_12),
            ("Stage11 M2 15->10%", m2_10),
            ("Stage11 M2 15->12%", m2_12),
        ]:
            if tok not in main_tex:
                errors.append(f"main.tex: missing {label} value '{tok}'")

        with s11_far.open() as f:
            far_rows = {(r["method"], r["k_of_7"]): r for r in csv.DictReader(f)}
        for method in (
            "M0_raw",
            "M1_norm_diff_epoch",
            "M2_norm_diff_comb",
            "M3_student_quad",
            "M4_norm_diff_comb_ev",
        ):
            for k in ("1/7", "2/7", "3/7", "4/7"):
                u = f"{float(far_rows[(method, k)]['far_unconf']):.2f}"
                w2 = f"{float(far_rows[(method, k)]['far_2win']):.2f}"
                if u not in both or w2 not in both:
                    errors.append(f"manuscript: missing Stage11 Table S2 {k} FAR ({u} / {w2}) for {method}")

        with s11_audit.open() as f:
            aud = {r["rule"]: r for r in csv.DictReader(f)}
        frac20 = f"{float(aud['target_FAR_20']['frac_cur_le12']) * 100:.1f}"
        if frac20 not in main_tex:
            errors.append(f"main.tex: missing Stage11 FAR=20 <=12 epoch fraction '{frac20}'")

    s11_auc = res_dir / "stage11_sbas_variance" / "method_comparison_auc.csv"
    s11_auc_far = res_dir / "stage11_sbas_variance" / "method_comparison_auc_far.csv"
    if s11_auc.exists() and s11_auc_far.exists():
        import csv

        with s11_auc.open() as f:
            auc_rows = {(r["subset"], r["method"]): r for r in csv.DictReader(f)}
        m5_m2 = f"{float(auc_rows[('confirmed_failures_7_matched', 'M5_abstain_ge13_M2')]['roc_auc']):.3f}"
        m5_m0 = f"{float(auc_rows[('confirmed_failures_7_matched', 'M5_abstain_ge13_M0')]['roc_auc']):.3f}"
        d21_m5 = f"{float(auc_rows[('defects_21_matched', 'M5_abstain_ge13_M2')]['roc_auc']):.3f}"
        d21_m3 = f"{float(auc_rows[('defects_21_matched', 'M3_student_quad')]['roc_auc']):.3f}"
        for label, tok in [
            ("Stage11 M5_abstain_ge13_M2 AUC", m5_m2),
            ("Stage11 M5_abstain_ge13_M0 AUC", m5_m0),
            ("Stage11 defects_21 M5_M2 AUC", d21_m5),
            ("Stage11 defects_21 M3 AUC", d21_m3),
        ]:
            if tok not in main_tex:
                errors.append(f"main.tex: missing {label} value '{tok}'")
        with s11_auc_far.open() as f:
            af_rows = {(r["method"], r["target_far"]): r for r in csv.DictReader(f)}
        m5_abs = f"{float(af_rows[('M5_abstain_ge13_M2', '1')]['abstain_far_pct']):.1f}"
        if m5_abs not in main_tex:
            errors.append(f"main.tex: missing M5_abstain_ge13 abstention pct '{m5_abs}'")
        for label, tok in [
            ("FAR=20 M0 geo_hits", af_rows[("M0_raw", "20")]["geo_hits_unconf"]),
            ("FAR=20 M0 fail_hits", af_rows[("M0_raw", "20")]["fail_hits_unconf"]),
            ("FAR=20 M2 geo_hits", af_rows[("M2_norm_diff_comb", "20")]["geo_hits_unconf"]),
            ("FAR=20 M2 fail_hits", af_rows[("M2_norm_diff_comb", "20")]["fail_hits_unconf"]),
            ("FAR=20 M4 geo_hits", af_rows[("M4_norm_diff_comb_ev", "20")]["geo_hits_unconf"]),
            ("FAR=20 M4 fail_hits", af_rows[("M4_norm_diff_comb_ev", "20")]["fail_hits_unconf"]),
            ("Stage7 C30 fixed_M AUC", "0.612"),
            ("Stage11 lag-11 unconf dam-years", "111.46"),
            ("Stage11 lag-11 2win dam-years", "101.19"),
            ("Stage7 C30>=20.6 case hits", "8/34"),
            ("Stage7 C30>=20.6 ctrl hits", "23/98"),
            ("Edenville ref thomas2024edenville", "thomas2024edenville"),
        ]:
            if tok not in main_tex:
                errors.append(f"main.tex: missing {label} token '{tok}'")

    s11_pms = res_dir / "stage11_sbas_variance" / "primary_mech_sensitivity.csv"
    if s11_pms.exists():
        import csv

        with s11_pms.open() as f:
            for r in csv.DictReader(f):
                if r["subset"] == "strict_primary_geotech" and r["n_cases"] != "23":
                    errors.append(f"primary_mech_sensitivity.csv: strict_primary_geotech n_cases={r['n_cases']} != 23")
                for m in ("M0", "M2", "M4"):
                    for col in (f"{m}_auc", f"{m}_ci_lo", f"{m}_ci_hi"):
                        tok = f"{float(r[col]):.3f}"
                        if tok not in supp_tex:
                            errors.append(f"supplementary.tex: missing Table S8 {r['subset']} {col} value '{tok}'")
        for label, tok in [
            ("Table S8 strict_primary_geotech 23/98", "23 / 98"),
            ("Table S8 GEOTECH_MECHS criterion", "GEOTECH\\_MECHS"),
            ("Table S8 script reference", "compute\\_"),
        ]:
            if tok not in supp_tex:
                errors.append(f"supplementary.tex: missing {label} token '{tok}'")

    s11_loo = res_dir / "stage11_sbas_variance" / "confirmed_failures_7_loo.csv"
    if s11_loo.exists():
        import csv

        with s11_loo.open() as f:
            for r in csv.DictReader(f):
                for col in ("M0_full", "M0_loo_min", "M0_loo_max", "M2_full"):
                    tok = f"{float(r[col]):.3f}"
                    if tok not in supp_tex:
                        errors.append(f"supplementary.tex: missing Table S3 {r['site']} {col} value '{tok}'")
                for col in ("M2_within_30m", "M2_above_FAR20", "M2_above_FAR10"):
                    if r[col] not in supp_tex:
                        errors.append(f"supplementary.tex: missing Table S3 {r['site']} {col} value '{r[col]}'")

    s12_ab = res_dir / "stage12_multiphysics_pilot" / "pilot_ablation_metrics.csv"
    if s12_ab.exists():
        import csv

        with s12_ab.open() as f:
            rows = {
                (r["kind"], r["lead_days"], r["subcohort"], r["model_or_feature"]): r
                for r in csv.DictReader(f)
            }
        checks = [
            ("Stage12 geotech InSAR_only lead=1", rows[("logo_cv_model", "1", "geotech_7_vs_21", "InSAR_only")]["auc"]),
            ("Stage12 hydro rain_7d_z lead=1", rows[("single_feature", "1", "hydro_4_vs_12", "rain_7d_z")]["auc"]),
            ("Stage12 hydro rain_7d_z CI lo", rows[("single_feature", "1", "hydro_4_vs_12", "rain_7d_z")]["auc_ci_lo"]),
            ("Stage12 hydro rain_7d_z CI hi", rows[("single_feature", "1", "hydro_4_vs_12", "rain_7d_z")]["auc_ci_hi"]),
            ("Stage12 hydro Hydrology_only lead=1", rows[("logo_cv_model", "1", "hydro_4_vs_12", "Hydrology_only")]["auc"]),
            ("Stage12 hydro Hydrology_only CI lo", rows[("logo_cv_model", "1", "hydro_4_vs_12", "Hydrology_only")]["auc_ci_lo"]),
            ("Stage12 hydro Hydrology_only CI hi", rows[("logo_cv_model", "1", "hydro_4_vs_12", "Hydrology_only")]["auc_ci_hi"]),
            ("Stage12 hydro InSAR_only lead=1", rows[("logo_cv_model", "1", "hydro_4_vs_12", "InSAR_only")]["auc"]),
            ("Stage12 all11 rain_7d_z lead=1", rows[("single_feature", "1", "all_11_vs_33", "rain_7d_z")]["auc"]),
        ]
        for model, group, leads in (
            ("S1_RTC_only", "all_11_vs_33", ("1", "30")),
            ("S2_Seepage_only", "all_11_vs_33", ("1", "7")),
            ("Multiphysics_LOGOCV_LogReg", "geotech_7_vs_21", ("1", "7")),
        ):
            for lead in leads:
                checks.append((f"Stage12 {model} lead={lead}", rows[("logo_cv_model", lead, group, model)]["auc"]))
        for label, val in checks:
            tok = f"{float(val):.3f}"
            if tok not in main_tex:
                errors.append(f"main.tex: missing {label} value '{tok}'")

    # Stage 11 M4 exact extreme-value formula check (only when Stage 11 archive exists)
    if s11_drop.exists():
        if r"\sqrt{2\ln" not in main_tex or r"\gamma_{\mathrm{comb}}" not in main_tex or r"\gamma_{\mathrm{epoch}}" not in main_tex:
            errors.append("main.tex: missing exact M1/M2/M4 mathematical formulas (gamma_epoch, gamma_comb, sqrt(2 ln))")

    # Stage 9 frozen 82-dam holdout checks
    s9_csv = res_dir / "followup" / "stage9" / "holdout_metrics.csv"
    if s9_csv.exists():
        import csv

        with s9_csv.open() as f:
            s9 = {r["feature"]: r for r in csv.DictReader(f)}
        for feat, label in [
            ("P7f_aqd_ndmi_hydro", "Stage9 P7f holdout AUC"),
            ("d_local_spatial", "Stage9 d_local_spatial holdout AUC"),
        ]:
            if feat in s9:
                col_auc = "auc" if "auc" in s9[feat] else "holdout_auc"
                tok = f"{float(s9[feat][col_auc]):.3f}"
                if tok not in main_tex or tok not in supp_tex:
                    errors.append(f"manuscript: missing {label} '{tok}'")

    # Stage 10 33-site TSF checks
    s10_csv = res_dir / "followup" / "stage10" / "metrics_2d.csv"
    if s10_csv.exists():
        import csv
        from decimal import Decimal, ROUND_HALF_UP

        def _r3(val: str) -> str:
            return str(Decimal(val).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

        with s10_csv.open() as f:
            s10 = {(r["subgroup"], r["metric"]): r for r in csv.DictReader(f)}
        for metric, label in [
            ("d_local_spatial_2d_30d", "Stage10 TSF 30d AUC"),
            ("d_local_spatial_2d_7d", "Stage10 TSF 7d AUC"),
            ("neg_coh_365_med_roi", "Stage10 TSF raw coherence AUC"),
        ]:
            tok = _r3(s10[("geotech_all", metric)]["auc"])
            if tok not in main_tex or tok not in supp_tex:
                errors.append(f"manuscript: missing {label} '{tok}'")

    s12_g5 = res_dir / "stage12_multiphysics_pilot" / "pilot_global_5_scores.csv"
    if s12_g5.exists():
        import csv

        with s12_g5.open() as f:
            for r in csv.DictReader(f):
                if r["lead_days"] != "1":
                    continue
                for col, fmt in [
                    ("rain_7d_pct", ".1f"),
                    ("rain_30d_pct", ".1f"),
                    ("soil_deep_pct", ".1f"),
                    ("glofas_q7d_pct", ".1f"),
                    ("hydro_z_max", ".2f"),
                ]:
                    tok = f"{abs(float(r[col])):{fmt}}"
                    if tok not in supp_tex:
                        errors.append(f"supplementary.tex: missing Table S6 {r['site']} {col} value '{tok}'")
                if r["lst_cold_z"]:
                    tok = f"{abs(float(r['lst_cold_z'])):.2f}"
                    if tok not in supp_tex:
                        errors.append(f"supplementary.tex: missing Table S6 {r['site']} lst_cold_z value '{tok}'")

    ld_csv = res_dir / "large_dams_verified" / "verified_metrics.csv"
    if ld_csv.exists():
        import csv

        with ld_csv.open() as f:
            ld = {r["site"]: r for r in csv.DictReader(f)}
        for site, cols in [
            ("edenville_2020", ["n_body_px", "n_fail_px", "sbas_fail_med_mmyr", "sbas_intact_med_mmyr", "sbas_delta_mmyr", "ps_fail_n", "ps_fail_med", "ps_intact_med", "ccd_z_drop_14d", "rain_30d_pct"]),
            ("toddbrook_2019", ["n_body_px", "n_fail_px", "sbas_fail_med_mmyr", "sbas_intact_med_mmyr", "ps_fail_n", "ps_fail_med", "ps_intact_med", "ccd_z_drop_14d", "rain_30d_pct"]),
            ("swar_chaung_2018", ["n_body_px", "n_fail_px", "sbas_fail_med_mmyr", "sbas_intact_med_mmyr", "ps_fail_n", "ccd_z_drop_14d", "rain_30d_pct"]),
            ("spencer_2019", ["n_body_px", "n_fail_px", "sbas_fail_med_mmyr", "sbas_intact_med_mmyr", "sbas_delta_mmyr", "rain_30d_pct"]),
        ]:
            for col in cols:
                raw = ld[site][col]
                if not raw:
                    continue
                val = float(raw)
                if col in ("n_body_px", "n_fail_px", "ps_fail_n"):
                    tok = str(int(val))
                elif col == "rain_30d_pct":
                    tok = f"{val:.1f}"
                else:
                    tok = f"{abs(val):.2f}"
                if tok not in main_tex:
                    errors.append(f"main.tex: missing verified {site} {col} value '{tok}'")

    return errors


def verify_all(repo_dir: Path) -> list[str]:
    errors: list[str] = []
    paper_dir = repo_dir / "paper"
    macros_path = paper_dir / "generated" / "macros.tex"
    manifest_path = paper_dir / "generated" / "macros_manifest.json"
    bib_path = paper_dir / "refs.bib"

    bib_keys = parse_bib_keys(bib_path) if bib_path.exists() else set()
    if macros_path.exists():
        macros = parse_macros(macros_path)
        errors.extend(check_macro_sources(macros, manifest_path))
    else:
        macros = {}

    all_tex_labels = ""
    for tex_name in ("main.tex", "supplementary.tex"):
        tp = paper_dir / tex_name
        if not tp.exists():
            continue
        text = tp.read_text()
        all_tex_labels += "\n" + text
        errors.extend(check_text_hygiene(text, tex_name))
        # Check undefined macro usages among capitalized custom macros
        for used in set(re.findall(r"\\(S(?:six|seven|ardoba)[A-Za-z]+)", text)):
            if used not in macros:
                errors.append(f"{tex_name}: undefined macro '\\{used}'")

    for tex_name in ("main.tex", "supplementary.tex"):
        tp = paper_dir / tex_name
        if tp.exists():
            errors.extend(check_citations_and_refs(tp.read_text(), bib_keys, tex_name))

    errors.extend(check_v2_archived_numbers(repo_dir))

    readme = repo_dir / "README.md"
    if readme.exists():
        errors.extend(check_text_hygiene(readme.read_text(), "README.md"))
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()
    errs = verify_all(args.repo_dir)
    if errs:
        for e in errs:
            print("ERROR:", e)
        sys.exit(1)
    print("verify_manuscript_numbers: OK (0 errors)")


if __name__ == "__main__":
    main()

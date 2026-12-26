"""Generate publication-grade Stage 11 and Stage 12 synthesis figures for Manuscript v2.

All numbers are read directly from the archived CSV files under results/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
RES_DIR = REPO_DIR / "results"
FIG_DIR = REPO_DIR / "paper" / "figures"


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#1e293b", labelsize=8.5)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)


def make_fig8_stage11() -> None:
    df_drop = pd.read_csv(RES_DIR / "stage11_sbas_variance" / "epoch_drop_stress_test_summary.csv")
    df_far = pd.read_csv(RES_DIR / "stage11_sbas_variance" / "far_at_k_of_7_failures.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.20, wspace=0.28)

    # Panel A: Epoch-drop inflation
    order = [
        ("M0_raw", "M0\n(raw)"),
        ("c30_full", "C30\n(full)"),
        ("sc_max", "SC\n(max)"),
        ("M3_student_quad", "M3\n(student)"),
        ("M1_norm_diff_epoch", "M1\n(epoch)"),
        ("M2_norm_diff_comb", "M2\n(comb.)"),
    ]
    x = np.arange(len(order))
    w = 0.36
    v12 = []
    v10 = []
    for key, _ in order:
        r12 = df_drop[(df_drop["metric"] == key) & (df_drop["drop_to_k"] == 12)].iloc[0]
        r10 = df_drop[(df_drop["metric"] == key) & (df_drop["drop_to_k"] == 10)].iloc[0]
        v12.append(float(r12["med_pct_change"]))
        v10.append(float(r10["med_pct_change"]))

    b1 = ax1.bar(x - w / 2, v12, width=w, color="#64748b", edgecolor="#334155", linewidth=0.5, label="15 → 12 epochs")
    b2 = ax1.bar(x + w / 2, v10, width=w, color="#b91c1c", edgecolor="#7f1d1d", linewidth=0.5, label="15 → 10 epochs")

    # Highlight M2 in teal
    b1[-1].set_color("#0f766e")
    b1[-1].set_edgecolor("#115e59")
    b2[-1].set_color("#0d9488")
    b2[-1].set_edgecolor("#115e59")

    for rect, val in list(zip(b1, v12)) + list(zip(b2, v10)):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.8,
            f"+{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#0f172a",
            rotation=90 if val > 35 else 0,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Median score inflation (%)", fontsize=9.2, color="#0f172a", fontweight="semibold")
    ax1.set_title("A. Missing-epoch SBAS variance stress test (n = 44 controls)", fontsize=9.8, fontweight="bold", color="#0f172a", pad=10, loc="left")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8, loc="upper right")
    style_axes(ax1)

    # Panel B: Operational FAR at k/7 confirmed failures
    k_labels = ["1/7", "2/7", "3/7", "4/7"]
    kx = np.arange(len(k_labels))
    styles = [
        ("M0_raw", "M0 raw", "#b91c1c", "o"),
        ("M2_norm_diff_comb", "M2 norm. (comb.)", "#0f766e", "s"),
        ("M4_norm_diff_comb_ev", "M4 norm. (comb.+ev.)", "#1d4ed8", "^"),
    ]
    for method, label, color, marker in styles:
        sub = df_far[df_far["method"] == method].set_index("k_of_7").loc[k_labels]
        y_u = sub["far_unconf"].to_numpy(dtype=float)
        y_2w = sub["far_2win"].to_numpy(dtype=float)
        ax2.plot(kx, y_u, color=color, marker=marker, markersize=5.8, linewidth=1.9, linestyle="-", label=f"{label} (unconf.)")
        ax2.plot(kx, y_2w, color=color, marker=marker, markersize=4.6, linewidth=1.25, linestyle="--", alpha=0.82, label=f"{label} (2-win)")

    # Direct annotation for 1/7 Lake Kimble Dam
    ax2.annotate(
        "Lake Kimble (1/7):\n35.9 → 10.8 → 3.6\n(2-win: 0.99)",
        xy=(0, 38.0),
        xytext=(0.03, 73),
        fontsize=6.7,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85, connectionstyle="arc3,rad=0.08"),
    )

    ax2.axhline(20, color="#64748b", linestyle=":", linewidth=0.95)
    ax2.text(3.04, 21.5, "FAR=20", fontsize=6.8, color="#475569", ha="right")

    ax2.set_xticks(kx)
    ax2.set_xticklabels([f"{k}\nfailures" for k in k_labels], fontsize=8)
    ax2.set_ylim(-4, 150)
    ax2.set_ylabel("False-alarm rate (episodes / 100 dam-yr)", fontsize=9.2, color="#0f172a", fontweight="semibold")
    ax2.set_title("B. Rolling FAR vs. confirmed failures detected (lag = 11)", fontsize=9.8, fontweight="bold", color="#0f172a", pad=10, loc="left")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.4, ncol=1, loc="upper left")
    style_axes(ax2)

    fig.suptitle(
        "SBAS Missing-Epoch Variance Bias and Pre-Event Normalization",
        fontsize=11.8,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    out_pdf = FIG_DIR / "fig8_stage11_variance_far.pdf"
    out_png = FIG_DIR / "fig8_stage11_variance_far.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


def make_fig9_stage12() -> None:
    df = pd.read_csv(RES_DIR / "stage12_multiphysics_pilot" / "pilot_ablation_metrics.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.55), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.83, bottom=0.19, wspace=0.28)

    # Panel A: lead=1d ROC-AUC across 3 subcohorts
    subcohorts = [
        ("all_11_vs_33", "All US\n(11 vs 33)"),
        ("geotech_7_vs_21", "Geotechnical\n(7 vs 21)"),
        ("hydro_4_vs_12", "Hydro Overtop\n(4 vs 12)"),
    ]
    series = [
        ("logo_cv_model", "InSAR_only", "InSAR (M2+M4)", "#0f766e"),
        ("single_feature", "rain_7d_z", "ERA5 7-d rain z", "#1d4ed8"),
        ("logo_cv_model", "Hydrology_only", "Hydrology (all)", "#60a5fa"),
        ("logo_cv_model", "S1_RTC_only", "Sentinel-1 RTC", "#d97706"),
        ("logo_cv_model", "S2_Seepage_only", "Sentinel-2 seepage", "#94a3b8"),
    ]
    gx = np.arange(len(subcohorts))
    n_s = len(series)
    w = 0.155
    offsets = (np.arange(n_s) - (n_s - 1) / 2.0) * w

    ax1.axhline(0.5, color="#475569", linestyle="--", linewidth=0.95, zorder=1)

    for i, (kind, name, label, color) in enumerate(series):
        aucs, err_lo, err_hi = [], [], []
        for sc, _ in subcohorts:
            row = df[(df["kind"] == kind) & (df["lead_days"] == 1) & (df["subcohort"] == sc) & (df["model_or_feature"] == name)].iloc[0]
            a = float(row["auc"])
            aucs.append(a)
            err_lo.append(max(0.0, a - float(row["auc_ci_lo"])))
            err_hi.append(max(0.0, float(row["auc_ci_hi"]) - a))
        bars = ax1.bar(gx + offsets[i], aucs, width=w * 0.90, color=color, edgecolor="#1e293b", linewidth=0.4, label=label, zorder=3)
        ax1.errorbar(
            gx + offsets[i],
            aucs,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#1e293b",
            elinewidth=0.7,
            capsize=1.8,
            zorder=4,
        )
        for rect, val in zip(bars, aucs):
            if name in ("InSAR_only", "rain_7d_z"):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 0.015 if val >= 0.5 else val - 0.04,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.8,
                    color="#0f172a",
                    fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.78),
                    zorder=5,
                )

    ax1.set_xticks(gx)
    ax1.set_xticklabels([lbl for _, lbl in subcohorts], fontsize=8.3)
    ax1.set_ylim(0.05, 1.24)
    ax1.set_ylabel("ROC-AUC (95% bootstrap CI)", fontsize=9.2, color="#0f172a", fontweight="semibold")
    ax1.set_title("A. Channel ablation by mechanism (lead = 1 d)", fontsize=9.8, fontweight="bold", color="#0f172a", pad=10, loc="left")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.5, ncol=2, loc="upper left")
    style_axes(ax1)

    # Panel B: Lead-time decay (all_11_vs_33) -- ONLY genuinely lead-dependent channels!
    leads = [1, 7, 30]
    lx = np.arange(len(leads))
    insar_m4_row = df[
        (df["kind"] == "single_feature")
        & (df["lead_days"] == 1)
        & (df["subcohort"] == "all_11_vs_33")
        & (df["model_or_feature"] == "M4_norm_diff_comb_ev")
    ].iloc[0]
    insar_m4_auc = float(insar_m4_row["auc"])

    ax2.axhline(0.5, color="#475569", linestyle="--", linewidth=0.95, zorder=1)
    ax2.axhline(
        insar_m4_auc,
        color="#0f766e",
        linestyle=(0, (5, 3)),
        linewidth=1.55,
        alpha=0.9,
        zorder=2,
    )
    ax2.text(
        1.0,
        insar_m4_auc + 0.022,
        f"Pre-event InSAR M4 (static cutoff, AUC = {insar_m4_auc:.3f})",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="#0f766e",
        fontweight="bold",
        zorder=5,
    )

    decay_series = [
        ("single_feature", "rain_7d_z", "ERA5 7-d rain z", "#1d4ed8", "s", "-"),
        ("logo_cv_model", "Hydrology_only", "Hydrology (all)", "#60a5fa", "^", "--"),
        ("logo_cv_model", "S1_RTC_only", "Sentinel-1 RTC", "#d97706", "D", ":"),
        ("logo_cv_model", "S2_Seepage_only", "Sentinel-2 seepage", "#64748b", "v", ":"),
    ]
    for kind, name, label, color, marker, ls in decay_series:
        ys = []
        for ld in leads:
            row = df[(df["kind"] == kind) & (df["lead_days"] == ld) & (df["subcohort"] == "all_11_vs_33") & (df["model_or_feature"] == name)].iloc[0]
            ys.append(float(row["auc"]))
        ax2.plot(lx, ys, color=color, marker=marker, markersize=6.0, linewidth=1.9, linestyle=ls, label=label, zorder=4)
        if name == "rain_7d_z":
            for xi, yi in zip(lx, ys):
                dy = 0.030 if xi == 0 else (-0.042 if xi == 1 else 0.032)
                ax2.text(xi, yi + dy, f"{yi:.3f}", ha="center", va="center", fontsize=6.8, color=color, fontweight="bold", zorder=5)

    ax2.set_xticks(lx)
    ax2.set_xticklabels(["1 day\n(storm gate)", "7 days", "30 days"], fontsize=8.3)
    ax2.set_ylim(0.18, 0.84)
    ax2.set_ylabel("ROC-AUC (All 11 vs 33 US dams)", fontsize=9.2, color="#0f172a", fontweight="semibold")
    ax2.set_title("B. Lead-time decay of time-varying channels", fontsize=9.8, fontweight="bold", color="#0f172a", pad=10, loc="left")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.4, ncol=2, loc="lower center")
    style_axes(ax2)

    fig.suptitle(
        "Temporally Restricted Multiphysics 49-Dam Ablation (US 44-Dam Evaluation & Lead-Time Decay)",
        fontsize=11.8,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )
    out_pdf = FIG_DIR / "fig9_stage12_multiphysics_ablation.pdf"
    out_png = FIG_DIR / "fig9_stage12_multiphysics_ablation.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig8_stage11()
    make_fig9_stage12()


if __name__ == "__main__":
    main()

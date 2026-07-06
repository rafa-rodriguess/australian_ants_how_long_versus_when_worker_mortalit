"""
E3_figures.py — Paper 3: Publication-quality figures
=====================================================
Generates all final figures for Paper 3 submission.

Fig 1 : ICC per species dot-plot with 95% CrI (H1a)
Fig 2 : ICC vs. log body mass scatter (H1b null)
Fig 3 : Cross-correlation heatmap species × lag (H1c)
Fig 4 : Mortality + temperature time series — top-3 species (H1c)
Fig 5 : 4-panel summary: ICC strip + size scatter + xcorr heatmap + time series

Author : ant_survival pipeline
Date   : 2026-06-24
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE   = Path(__file__).resolve().parent
ROOT    = _HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_TAB = ROOT / "outputs" / "paperB" / "tables"
OUT_FIG = ROOT / "outputs" / "paperB" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

from src.common.viz import apply_theme, save_fig

def _info(msg):   print(f"  [INFO]  {msg}")
def _header(msg): print(f"\n{'='*65}\n{msg}\n{'='*65}")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_all():
    icc    = pd.read_csv(OUT_TAB / "E0_icc_species.csv")
    peak   = pd.read_csv(OUT_TAB / "E2_h1c_summary.csv")
    xcorr  = pd.read_csv(OUT_TAB / "E2_cross_correlations.csv")
    dm     = pd.read_csv(OUT_TAB / "E0_daily_mortality.csv", parse_dates=["Date"])
    return icc, peak, xcorr, dm


# ---------------------------------------------------------------------------
# Fig 1 — ICC per species (H1a evidence)
# ---------------------------------------------------------------------------
def fig1_icc_per_species(icc: pd.DataFrame) -> None:
    """
    Horizontal dot plot of ICC mean ± 95% CrI per species,
    ordered by ICC mean. Colour + shape = circadian group.
    Y-axis labels include cohort count per species.
    """
    apply_theme()

    niche_colors   = {"matinal": "#4878CF", "crepuscular": "#D65F5F", "diurnal": "#6ACC65"}
    niche_markers  = {"matinal": "o",       "crepuscular": "s",       "diurnal": "^"}
    sp = icc.sort_values("icc_mean").reset_index(drop=True)
    sp["color"]  = sp["temp_niche"].map(niche_colors).fillna("gray")
    sp["marker"] = sp["temp_niche"].map(niche_markers).fillna("o")

    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    for i, row in sp.iterrows():
        ax.errorbar(
            row["icc_mean"], i,
            xerr=[[row["icc_mean"] - row["icc_lo"]],
                  [row["icc_hi"]  - row["icc_mean"]]],
            fmt=row["marker"], color=row["color"], ms=7,
            elinewidth=1.2, capsize=4, zorder=3,
        )

    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_yticks(range(len(sp)))

    n_cohorts_col = "n_cohorts" if "n_cohorts" in sp.columns else None
    if n_cohorts_col:
        ylabels = [
            f"{row['SPEC'].replace('_', ' ')} (n={int(row[n_cohorts_col])})"
            for _, row in sp.iterrows()
        ]
    else:
        ylabels = [s.replace("_", " ") for s in sp["SPEC"]]
    ax.set_yticklabels(ylabels, fontsize=8.5)

    ax.set_xlabel("ICC (intra-species mortality synchrony, 95% CrI)", fontsize=11)
    ax.set_title("Fig. 1 — H1a: Mortality synchrony across all species",
                 fontsize=11, loc="left")

    legend_handles = [
        plt.Line2D([0], [0], marker=niche_markers[n], color=niche_colors[n],
                   linestyle="None", ms=8, label=n)
        for n in niche_colors
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="lower right",
              title="Circadian group", title_fontsize=8)
    ax.set_xlim(-0.05, 0.65)

    fig.tight_layout()
    save_fig(fig, OUT_FIG / "e3_fig1_icc_per_species.pdf")
    plt.close(fig)
    _info("Saved: e3_fig1_icc_per_species.pdf")


# ---------------------------------------------------------------------------
# Fig 2 — ICC vs. body size (H1b null)
# ---------------------------------------------------------------------------
def fig2_icc_vs_size(icc: pd.DataFrame) -> None:
    """
    Scatter ICC mean vs. log10 body mass, coloured + shaped by circadian group.
    Annotates notable outliers and shows WLS regression line.
    """
    apply_theme()
    import statsmodels.formula.api as smf

    niche_colors  = {"matinal": "#4878CF", "crepuscular": "#D65F5F", "diurnal": "#6ACC65"}
    niche_markers = {"matinal": "o",       "crepuscular": "s",       "diurnal": "^"}
    icc["color"]   = icc["temp_niche"].map(niche_colors).fillna("gray")
    icc["marker"]  = icc["temp_niche"].map(niche_markers).fillna("o")
    icc["weights"] = 1 / (icc["icc_ci_width"] ** 2 + 1e-6)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    ax.errorbar(
        icc["logw_mass"], icc["icc_mean"],
        yerr=[icc["icc_mean"] - icc["icc_lo"],
              icc["icc_hi"]  - icc["icc_mean"]],
        fmt="none", ecolor="lightgray", elinewidth=1, capsize=3, zorder=1,
    )
    for _, row in icc.iterrows():
        ax.scatter(row["logw_mass"], row["icc_mean"],
                   color=row["color"], marker=row["marker"],
                   s=75, zorder=3, edgecolors="white", linewidths=0.6)

    # Regression line
    wls_handle = []
    try:
        m = smf.wls("icc_mean ~ logw_mass", data=icc, weights=icc["weights"]).fit()
        xr = np.linspace(icc["logw_mass"].min() - 0.1, icc["logw_mass"].max() + 0.1, 100)
        yr = m.params["Intercept"] + m.params["logw_mass"] * xr
        ls = "--" if m.pvalues["logw_mass"] < 0.05 else ":"
        line, = ax.plot(xr, yr, ls, color="gray", lw=1.5,
                        label=f"WLS: β={m.params['logw_mass']:+.3f}, p={m.pvalues['logw_mass']:.2f}")
        wls_handle = [line]
    except Exception:
        pass

    # Annotate notable outliers
    for _, r in icc.iterrows():
        if r["icc_mean"] > 0.35 or (r["logw_mass"] > 0.8 and r["icc_mean"] > 0.3):
            short = r["SPEC"].split("_")[1][:9]
            ax.annotate(short, (r["logw_mass"], r["icc_mean"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=7.5)

    r_sp, p_sp = stats.spearmanr(icc["logw_mass"], icc["icc_mean"])
    ax.text(0.97, 0.97, f"Spearman ρ = {r_sp:+.2f}\np = {p_sp:.3f}",
            transform=ax.transAxes, fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    legend_handles = [
        plt.Line2D([0], [0], marker=niche_markers[n], color=niche_colors[n],
                   linestyle="None", ms=8, label=n)
        for n in niche_colors
    ] + wls_handle
    ax.legend(handles=legend_handles, fontsize=8, loc="lower right",
              title="Circadian group", title_fontsize=8)
    ax.set_xlabel("log\u2081\u2080 worker body mass (mg)", fontsize=11)
    ax.set_ylabel("ICC (95% CrI)", fontsize=11)
    ax.set_title("Fig. 2 — H1b: Weak, non-significant association between body size and ICC",
                 fontsize=11, loc="left")

    fig.tight_layout()
    save_fig(fig, OUT_FIG / "e3_fig2_icc_vs_size.pdf")
    plt.close(fig)
    _info("Saved: e3_fig2_icc_vs_size.pdf")


# ---------------------------------------------------------------------------
# Fig 3 — Cross-correlation heatmap (H1c)
# ---------------------------------------------------------------------------
def fig3_xcorr_heatmap(xcorr: pd.DataFrame, peak: pd.DataFrame) -> None:
    """
    Heatmap: species × lag Pearson r. Species ordered by peak r_peak.
    This is Figure 4 in the manuscript.
    """
    apply_theme()

    spec_order = peak.sort_values("r_peak", ascending=False)["SPEC"].tolist()
    lag_cols   = sorted(xcorr["lag"].unique())
    mat = xcorr.pivot(index="SPEC", columns="lag", values="r").reindex(
        index=spec_order, columns=lag_cols
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat.values, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5)

    ax.set_xticks(range(len(lag_cols)))
    ax.set_xticklabels([str(l) for l in lag_cols], fontsize=10)
    ax.set_yticks(range(len(spec_order)))
    ax.set_yticklabels([s.replace("_", " ") for s in spec_order], fontsize=10)

    # Highlight H1c zone (lag 1–7)
    lag_1 = lag_cols.index(1) - 0.5
    lag_7 = lag_cols.index(7) + 0.5
    ax.axvspan(lag_1, lag_7, alpha=0.12, color="green", zorder=0,
               label="H1c window (lag 1–7 d; temperature leads mortality)")
    ax.axvline(lag_cols.index(0) - 0.5 + 0.5, color="black", lw=1.5, ls="--",
               label="lag = 0 (contemporaneous)")

    cb = plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.75)
    ax.set_xlabel("Lag (days) — positive: temperature leads mortality", fontsize=10)
    ax.set_ylabel("Species (ordered by peak r, lag 1–7 d)", fontsize=10)
    ax.set_title(
        "Fig. 4 — H1c: Cross-correlation between daily mortality rate and maximum temperature",
        fontsize=11, loc="left")
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    save_fig(fig, OUT_FIG / "e3_fig3_xcorr_heatmap.pdf")
    plt.close(fig)
    _info("Saved: e3_fig3_xcorr_heatmap.pdf")


# ---------------------------------------------------------------------------
# Fig 4 — Mortality + temperature time series (H1c top species)
# ---------------------------------------------------------------------------
def fig4_time_series(dm: pd.DataFrame, peak: pd.DataFrame) -> None:
    """
    Dual-axis time series for the 3 most temperature-responsive species.
    Panels labelled A, B, C with n_obs per species in titles.
    """
    apply_theme()

    # Build species-daily mortality
    sp_daily = (
        dm.groupby(["SPEC", "Date"])
        .agg(mean_mortality_rate=("daily_mortality_rate", "mean"),
             maxt=("maxt", "first"))
        .reset_index()
        .dropna(subset=["mean_mortality_rate", "maxt"])
    )
    sp_daily["Date"] = pd.to_datetime(sp_daily["Date"])

    top3 = peak.nlargest(3, "r_peak")["SPEC"].tolist()
    panel_labels = ["A", "B", "C"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)

    for ax, spec, panel_label in zip(axes, top3, panel_labels):
        sub = sp_daily[sp_daily["SPEC"] == spec].sort_values("Date")
        ax2 = ax.twinx()

        ax.plot(sub["Date"], sub["mean_mortality_rate"],
                color="#4878CF", lw=1.5, alpha=0.9, label="Mortality rate")
        ax.fill_between(sub["Date"], sub["mean_mortality_rate"],
                        alpha=0.15, color="#4878CF")
        ax2.plot(sub["Date"], sub["maxt"],
                 color="#D65F5F", lw=1.2, alpha=0.75, ls="--", label="Max temp (°C)")

        peak_row = peak[peak["SPEC"] == spec].iloc[0]
        n_obs = int(peak_row["n_obs"]) if "n_obs" in peak_row.index else len(sub)
        ax.set_title(
            f"{spec.replace('_', ' ')}  |  ICC={peak_row.icc_mean:.3f}  "
            f"r={peak_row.r_peak:.3f} at lag {peak_row.lag_peak:.0f} d  "
            f"(N={n_obs} obs. days)",
            fontsize=9.5, loc="left",
        )
        ax.set_ylabel("Daily mortality rate", fontsize=9, color="#4878CF")
        ax2.set_ylabel("Max temp (°C)", fontsize=9, color="#D65F5F")
        ax.tick_params(axis="y", labelcolor="#4878CF", labelsize=8)
        ax2.tick_params(axis="y", labelcolor="#D65F5F", labelsize=8)

        # Panel label A/B/C
        ax.text(0.01, 0.96, panel_label, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top", ha="left")

    axes[-1].set_xlabel("Date", fontsize=10)
    fig.suptitle("Fig. 5 — H1c: Mortality pulses lag temperature by 3–7 days\n"
                 "(r: Pearson cross-correlation at optimal lag; ICC: posterior mean)",
                 fontsize=11)
    fig.tight_layout()

    save_fig(fig, OUT_FIG / "e3_fig4_time_series.pdf")
    plt.close(fig)
    _info("Saved: e3_fig4_time_series.pdf")


# ---------------------------------------------------------------------------
# Fig 5 — Summary panel (2×2)
# ---------------------------------------------------------------------------
def fig5_summary_panel(icc: pd.DataFrame, peak: pd.DataFrame,
                        xcorr: pd.DataFrame) -> None:
    """
    2×2 summary panel:
      [A] ICC per species strip (H1a)
      [B] ICC vs. body size scatter (H1b null)
      [C] Cross-correlation heatmap (H1c)
      [D] Peak r distribution across species (H1c assemblage)
    """
    apply_theme()

    niche_colors = {"matinal": "#4878CF", "crepuscular": "#D65F5F", "diurnal": "#6ACC65"}
    icc["color"] = icc["temp_niche"].map(niche_colors).fillna("gray")

    fig = plt.figure(figsize=(13, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel A — ICC strip (H1a)
    sp = icc.sort_values("icc_mean").reset_index(drop=True)
    for i, row in sp.iterrows():
        ax_a.errorbar(row["icc_mean"], i,
                      xerr=[[row["icc_mean"] - row["icc_lo"]],
                            [row["icc_hi"]  - row["icc_mean"]]],
                      fmt="o", color=row["color"], ms=5,
                      elinewidth=0.9, capsize=3)
    ax_a.axvline(0, color="gray", lw=0.8, ls="--")
    ax_a.set_yticks(range(len(sp)))
    ax_a.set_yticklabels([s.replace("_", " ") for s in sp["SPEC"]], fontsize=6.5)
    ax_a.set_xlabel("ICC (95% CrI)", fontsize=9)
    ax_a.set_title("A  H1a: ICC > 0 (W=0, p<0.001)", fontsize=9, loc="left", fontweight="bold")

    # Panel B — ICC vs size
    ax_b.errorbar(icc["logw_mass"], icc["icc_mean"],
                  yerr=[icc["icc_mean"] - icc["icc_lo"],
                        icc["icc_hi"]  - icc["icc_mean"]],
                  fmt="none", ecolor="lightgray", elinewidth=0.8, capsize=2)
    ax_b.scatter(icc["logw_mass"], icc["icc_mean"],
                 c=icc["color"], s=55, edgecolors="white", linewidths=0.5)
    r_sp, p_sp = stats.spearmanr(icc["logw_mass"], icc["icc_mean"])
    ax_b.text(0.97, 0.97, f"ρ={r_sp:+.2f}\np={p_sp:.2f}",
              transform=ax_b.transAxes, fontsize=8, va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8))
    ax_b.set_xlabel("log₁₀ body mass (mg)", fontsize=9)
    ax_b.set_ylabel("ICC", fontsize=9)
    ax_b.set_title("B  H1b: Body size does not predict ICC (null)",
                   fontsize=9, loc="left", fontweight="bold")

    # Panel C — xcorr heatmap (condensed)
    spec_order = peak.sort_values("r_peak", ascending=False)["SPEC"].tolist()
    lag_cols   = sorted(xcorr["lag"].unique())
    mat = xcorr.pivot(index="SPEC", columns="lag", values="r").reindex(
        index=spec_order, columns=lag_cols
    )
    im = ax_c.imshow(mat.values, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax_c.set_xticks(range(len(lag_cols)))
    ax_c.set_xticklabels([str(l) for l in lag_cols], fontsize=7)
    ax_c.set_yticks(range(len(spec_order)))
    ax_c.set_yticklabels([s.replace("_", " ") for s in spec_order], fontsize=6.5)
    lag_1 = lag_cols.index(1) - 0.5
    lag_7 = lag_cols.index(7) + 0.5
    ax_c.axvspan(lag_1, lag_7, alpha=0.12, color="green")
    ax_c.set_xlabel("Lag (days)", fontsize=9)
    ax_c.set_title("C  H1c: Cross-correlation mortality × max temp",
                   fontsize=9, loc="left", fontweight="bold")

    # Panel D — peak r distribution
    ax_d.hist(peak["r_peak"], bins=8, color="#4878CF", alpha=0.7, edgecolor="white")
    ax_d.axvline(0, color="gray", lw=1, ls="--")
    ax_d.axvline(peak["r_peak"].mean(), color="#D65F5F", lw=1.5, ls="--",
                 label=f"mean r={peak['r_peak'].mean():.2f}")
    ax_d.set_xlabel("Peak r (lag 1–7d)", fontsize=9)
    ax_d.set_ylabel("N species", fontsize=9)
    ax_d.legend(fontsize=8)
    ax_d.set_title("D  H1c: Assemblage-level temperature coupling\n"
                   "(Wilcoxon p=0.0002)", fontsize=9, loc="left", fontweight="bold")

    patches = [mpatches.Patch(color=c, label=n) for n, c in niche_colors.items()]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.02), framealpha=0.9)

    save_fig(fig, OUT_FIG / "e3_fig5_summary_panel.pdf")
    plt.close(fig)
    _info("Saved: e3_fig5_summary_panel.pdf")


# ---------------------------------------------------------------------------
# Fig 5 — Peak-r histogram (standalone, H1c assemblage)
# ---------------------------------------------------------------------------
def fig5_rpeak_histogram(peak: pd.DataFrame) -> None:
    """
    Histogram of peak cross-correlation r_peak values.
    n species shown in title; rug plot shows individual species.
    Bin width is fixed and reported for reproducibility.
    This is Figure 3 in the manuscript.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    n_species = len(peak)
    bin_width  = 0.10
    bins       = np.arange(
        np.floor(peak["r_peak"].min() / bin_width) * bin_width - bin_width,
        np.ceil( peak["r_peak"].max() / bin_width) * bin_width + bin_width * 1.5,
        bin_width,
    )

    ax.hist(peak["r_peak"], bins=bins, color="#4878CF", alpha=0.7, edgecolor="white")
    ax.axvline(0, color="gray", lw=1, ls="--", label="$r = 0$")
    ax.axvline(peak["r_peak"].mean(), color="#D65F5F", lw=1.5, ls="--",
               label=f"mean $r = {peak['r_peak'].mean():.2f}$")

    # Rug plot — individual species values
    ax.plot(peak["r_peak"], np.zeros(n_species) - 0.15,
            "|", color="#333333", ms=10, mew=1.5,
            transform=ax.get_xaxis_transform(), clip_on=False,
            label="Individual species")

    ax.set_xlabel("Peak $r$ (lag 1–7 d)", fontsize=10)
    ax.set_ylabel("N species", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title(
        f"Fig. 3 — H1c: Assemblage-level temperature coupling\n"
        f"(n = {n_species} species; bin width = {bin_width}; "
        f"Wilcoxon $p = 0.0002$; {int((peak['r_peak'] > 0).sum())}/{n_species} positive)",
        fontsize=9, loc="left",
    )

    save_fig(fig, OUT_FIG / "e3_fig5_rpeak_histogram.pdf")
    plt.close(fig)
    _info("Saved: e3_fig5_rpeak_histogram.pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "="*65)
    print("E3 — Publication figures (Paper 3)")
    print("="*65)

    apply_theme()
    icc, peak, xcorr, dm = load_all()

    _header("Generating figures")
    fig1_icc_per_species(icc)
    fig2_icc_vs_size(icc)
    fig3_xcorr_heatmap(xcorr, peak)
    fig4_time_series(dm, peak)
    fig5_summary_panel(icc, peak, xcorr)
    fig5_rpeak_histogram(peak)

    print("\n  Generated 6 figures in outputs/figures/paper3/")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()

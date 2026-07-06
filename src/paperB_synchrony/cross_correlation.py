"""
E2_temperature.py — Paper 3: H1c cross-correlation mortality × temperature
===========================================================================
Tests H1c: do pulses of synchronised mortality coincide with heat events
(maxt), with a lag of 1–7 days?

Strategy
--------
1. Aggregate daily cohort mortality to species-level daily mean mortality
   rate (averaging across cohorts active on that day).
2. For each species, compute the Pearson cross-correlation between the
   species-level mortality time series and the site-level maxt time series
   at lags −7 to +14 days (negative lag: mortality precedes temperature;
   positive lag: temperature precedes mortality — our hypothesis).
3. Extract peak positive lag (0–7 d) and its correlation coefficient.
4. Test assemblage-level H1c: are cross-correlations at lag 1–7 d
   significantly > 0 (one-sample Wilcoxon against 0)?
5. Test whether the cross-correlation magnitude correlates with species
   ICC (high-ICC species should show stronger temperature coupling).

Outputs
-------
outputs/tables/paper3/E2_cross_correlations.csv   — per-species lag profile
outputs/tables/paper3/E2_h1c_summary.csv          — peak lag + r per species
outputs/figures/paper3/e2_fig1_xcorr_heatmap.pdf  — heatmap species × lag
outputs/figures/paper3/e2_fig2_icc_vs_xcorr.pdf   — ICC vs. peak r scatter
outputs/figures/paper3/e2_fig3_mortality_temp.pdf  — time series overlay (top 3)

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
from scipy import stats
from scipy.signal import correlate, correlation_lags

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
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

from src.common.viz import apply_theme, save_fig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _info(msg):   print(f"  [INFO]  {msg}")
def _result(msg): print(f"  [★]     {msg}")
def _warn(msg):   print(f"  [WARN]  {msg}")
def _header(msg): print(f"\n{'='*65}\n{msg}\n{'='*65}")

LAG_MIN, LAG_MAX = -3, 14   # days; positive = temperature leads mortality


# ---------------------------------------------------------------------------
# Pyper-Peterman effective sample size correction
# ---------------------------------------------------------------------------
def pyper_peterman_neff(x: np.ndarray, y: np.ndarray) -> float:
    """
    Effective sample size following Pyper & Peterman (1998, Can. J. Fish.
    Aquat. Sci. 55:2127-2140), eq. 1:

        1/N_eff = 1/N + (2/N) * Σ_{k=1}^{K} [(N-k)/N * r_xx(k) * r_yy(k)]

    K = min(N//5, 40)  (Chelton 1983 convention).
    Returns N_eff clamped to [4, N].
    """
    n = len(x)
    if n < 10:
        return float(n)

    # Remove mean (autocorrelation is mean-corrected anyway, but be explicit)
    xc = x - np.mean(x)
    yc = y - np.mean(y)

    K = min(n // 5, 40)
    sum_term = 0.0
    for k in range(1, K + 1):
        if k >= n:
            break
        rxx = np.corrcoef(xc[:-k], xc[k:])[0, 1]
        ryy = np.corrcoef(yc[:-k], yc[k:])[0, 1]
        if np.isnan(rxx) or np.isnan(ryy):
            continue
        sum_term += ((n - k) / n) * rxx * ryy

    neff_inv = 1.0 / n + (2.0 / n) * sum_term
    if neff_inv <= 0:
        return float(n)
    neff = 1.0 / neff_inv
    return float(max(4.0, min(neff, float(n))))


def pearsonr_corrected(r: float, n_eff: float,
                       alternative: str = "two-sided") -> float:
    """
    One- or two-sided p-value for Pearson r using Pyper-Peterman N_eff.
    """
    df = n_eff - 2.0
    if df <= 0 or abs(r) >= 1.0:
        return 1.0
    t_stat = r * np.sqrt(df) / np.sqrt(1.0 - r ** 2)
    if alternative == "greater":
        return float(stats.t.sf(t_stat, df))
    elif alternative == "less":
        return float(stats.t.cdf(t_stat, df))
    return float(2.0 * stats.t.sf(abs(t_stat), df))


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_data():
    dm  = pd.read_csv(OUT_TAB / "E0_daily_mortality.csv", parse_dates=["Date"])
    icc = pd.read_csv(OUT_TAB / "E0_icc_species.csv")
    return dm, icc


# ---------------------------------------------------------------------------
# Aggregate to species-level daily mortality
# ---------------------------------------------------------------------------
def build_species_daily(dm: pd.DataFrame) -> pd.DataFrame:
    """
    Compute species-level daily mean mortality rate by averaging across
    all cohorts of the same species active on the same day.

    Also attaches maxt (same for all species on same day).

    Returns
    -------
    DataFrame indexed by (SPEC, Date) with columns:
        mean_mortality_rate, n_cohorts_active, maxt, logw_mass
    """
    _header("Building species-level daily mortality × temperature")

    sp_daily = (
        dm.groupby(["SPEC", "Date"])
        .agg(
            mean_mortality_rate = ("daily_mortality_rate", "mean"),
            n_cohorts_active    = ("cohort_id", "nunique"),
            maxt                = ("maxt", "first"),
            logw_mass           = ("logw_mass", "first"),
            SF                  = ("SF", "first"),
        )
        .reset_index()
    )

    sp_daily = sp_daily.dropna(subset=["mean_mortality_rate", "maxt"])
    _info(f"Species-daily table: {sp_daily.shape[0]} rows")
    _info(f"Date range: {sp_daily['Date'].min().date()} – {sp_daily['Date'].max().date()}")
    _info(f"Species: {sp_daily['SPEC'].nunique()}")

    return sp_daily


# ---------------------------------------------------------------------------
# Cross-correlation per species
# ---------------------------------------------------------------------------
def compute_cross_correlations(sp_daily: pd.DataFrame) -> pd.DataFrame:
    """
    For each species, compute Pearson cross-correlation between
    mean_mortality_rate and maxt at lags LAG_MIN to LAG_MAX days.

    Cross-correlation convention:
      lag > 0 : maxt leads mortality (temperature spike → deaths later)
      lag < 0 : mortality leads temperature (less interesting biologically)

    Returns
    -------
    DataFrame with one row per (species, lag) with columns:
        SPEC, lag, r, n_obs, p_value
    """
    _header("Computing cross-correlations per species")

    records = []
    lag_range = range(LAG_MIN, LAG_MAX + 1)

    for spec, grp in sp_daily.groupby("SPEC"):
        grp   = grp.sort_values("Date").set_index("Date")
        mort  = grp["mean_mortality_rate"]
        temp  = grp["maxt"]

        n_obs = len(mort)
        if n_obs < 20:
            _warn(f"Skipping {spec}: only {n_obs} observations")
            continue

        for lag in lag_range:
            if lag > 0:
                # temperature leads mortality: align temp[t-lag] with mort[t]
                temp_shifted = temp.shift(lag)
            elif lag < 0:
                temp_shifted = temp.shift(lag)
            else:
                temp_shifted = temp

            paired = pd.DataFrame({"m": mort, "t": temp_shifted}).dropna()
            if len(paired) < 10:
                continue

            r, p = stats.pearsonr(paired["m"], paired["t"])

            # Pyper-Peterman corrected p-value (accounts for autocorrelation)
            n_eff = pyper_peterman_neff(paired["m"].values, paired["t"].values)
            p_corr = pearsonr_corrected(r, n_eff, alternative="two-sided")

            records.append({
                "SPEC": spec, "lag": lag, "r": r,
                "p_value": p,
                "p_value_corrected": round(p_corr, 4),
                "n_eff": round(n_eff, 1),
                "n_obs": len(paired),
            })

    xcorr = pd.DataFrame(records)
    _info(f"Cross-correlation table: {len(xcorr)} rows "
          f"({xcorr['SPEC'].nunique()} species × {len(lag_range)} lags)")
    return xcorr


# ---------------------------------------------------------------------------
# H1c summary: peak lag and assemblage test
# ---------------------------------------------------------------------------
def summarise_h1c(xcorr: pd.DataFrame, icc: pd.DataFrame) -> pd.DataFrame:
    """
    Extract peak positive-lag correlation per species and test H1c.

    H1c: cross-correlations at lag 1–7 d are significantly > 0
         (one-sample Wilcoxon on peak-lag r values).
    Also test: does ICC predict the strength of temperature coupling?

    Sensitivity: also tests using mean r across lags 1–7 d (unbiased
    alternative to peak selection) and saves E2_h1c_sensitivity_lag.csv.
    """
    _header("H1c — Mortality pulses coincide with heat events?")

    # Peak lag (lag 1–7) per species
    pos_lags = xcorr[xcorr["lag"].between(1, 7)]
    peak = (
        pos_lags.loc[pos_lags.groupby("SPEC")["r"].idxmax()]
        .copy()
        .rename(columns={
            "r": "r_peak", "lag": "lag_peak", "p_value": "p_peak",
            "p_value_corrected": "p_peak_corrected", "n_eff": "n_eff_peak",
        })
    )

    # Sensitivity: mean r across lags 1–7 (no peak-selection bias)
    r_mean_window = (
        pos_lags.groupby("SPEC")["r"]
        .mean()
        .reset_index()
        .rename(columns={"r": "r_mean_lag1_7"})
    )
    peak = peak.merge(r_mean_window, on="SPEC", how="left")

    # Lag-0 correlation too (contemporaneous)
    r0 = xcorr[xcorr["lag"] == 0][["SPEC", "r", "p_value"]].rename(
        columns={"r": "r_lag0", "p_value": "p_lag0"}
    )
    peak = peak.merge(r0, on="SPEC", how="left")

    # Merge ICC
    peak = peak.merge(
        icc[["SPEC", "icc_mean", "icc_lo", "icc_hi", "logw_mass", "SF", "temp_niche"]],
        on="SPEC", how="left",
    )

    # Assemblage test: r_peak > 0?
    w_stat, p_wilcox = stats.wilcoxon(peak["r_peak"], alternative="greater")
    mean_r = peak["r_peak"].mean()
    _result(f"Peak lag r (lag 1–7d): mean = {mean_r:.3f} ± {peak['r_peak'].std():.3f}")
    _result(f"Wilcoxon (r_peak > 0): W={w_stat:.1f}, p={p_wilcox:.4f}")
    _result(f"H1c {'SUPPORTED' if p_wilcox < 0.05 else 'NOT supported'}: "
            f"mortality {'does' if p_wilcox < 0.05 else 'does not'} lag temperature")

    # Sensitivity test: mean r (lag 1–7) > 0?
    w_sens, p_sens = stats.wilcoxon(peak["r_mean_lag1_7"].dropna(), alternative="greater")
    _result(f"[SENSITIVITY] Mean r (lag 1–7d): mean = {peak['r_mean_lag1_7'].mean():.3f} "
            f"± {peak['r_mean_lag1_7'].std():.3f}")
    _result(f"[SENSITIVITY] Wilcoxon (mean_r > 0): W={w_sens:.1f}, p={p_sens:.4f}")
    _result(f"[SENSITIVITY] H1c {'ROBUST' if p_sens < 0.05 else 'CHANGES'} "
            f"to peak-selection bias when using mean r instead of peak r")

    # Save sensitivity comparison table
    n_spec = len(peak)
    sens = pd.DataFrame([
        {
            "metric":       "peak_r (max r in lag 1-7d)",
            "mean":         round(peak["r_peak"].mean(), 3),
            "sd":           round(peak["r_peak"].std(),  3),
            "n_positive":   int((peak["r_peak"] > 0).sum()),
            "n_species":    n_spec,
            "wilcoxon_W":   w_stat,
            "wilcoxon_p":   round(p_wilcox, 4),
            "h1c_supported": "Yes" if p_wilcox < 0.05 else "No",
        },
        {
            "metric":       "mean_r (average r across lags 1-7d)",
            "mean":         round(peak["r_mean_lag1_7"].mean(), 3),
            "sd":           round(peak["r_mean_lag1_7"].std(),  3),
            "n_positive":   int((peak["r_mean_lag1_7"] > 0).sum()),
            "n_species":    n_spec,
            "wilcoxon_W":   w_sens,
            "wilcoxon_p":   round(p_sens, 4),
            "h1c_supported": "Yes" if p_sens < 0.05 else "No",
        },
    ])
    sens.to_csv(OUT_TAB / "E2_h1c_sensitivity_lag.csv", index=False)
    _info("Saved: E2_h1c_sensitivity_lag.csv")

    # Species with individually significant positive lag correlation
    sig_pos = peak[(peak["r_peak"] > 0) & (peak["p_peak"] < 0.05)]
    _result(f"Species with individually significant positive lag (p<0.05, uncorrected): "
            f"{len(sig_pos)}/{len(peak)}")
    for _, r in sig_pos.iterrows():
        _info(f"  {r.SPEC:<38s} lag={r.lag_peak:.0f}d  r={r.r_peak:.3f}  p={r.p_peak:.4f}")

    # Corrected p-values (Pyper-Peterman)
    if "p_peak_corrected" in peak.columns:
        sig_corr = peak[(peak["r_peak"] > 0) & (peak["p_peak_corrected"] < 0.05)]
        _result(f"Species significant after PP autocorrelation correction (p_corr<0.05): "
                f"{len(sig_corr)}/{len(peak)}")
        mean_neff = peak["n_eff_peak"].mean() if "n_eff_peak" in peak.columns else None
        if mean_neff:
            _result(f"Mean N_eff across species at peak lag: {mean_neff:.1f} "
                    f"(vs mean N_obs: {peak['n_obs'].mean():.1f})")

    # Does ICC predict r_peak?
    r_sp, p_sp = stats.spearmanr(peak["icc_mean"], peak["r_peak"])
    _result(f"Spearman ρ(ICC, r_peak) = {r_sp:.3f}, p = {p_sp:.4f}")
    _result(f"High-ICC species {'show' if r_sp > 0 else 'do not show'} "
            f"stronger temperature coupling (ρ={'positive' if r_sp > 0 else 'negative'})")

    # Most responsive species
    _result("Top-5 species by temperature-mortality coupling (r_peak):")
    for _, r in peak.nlargest(5, "r_peak").iterrows():
        _info(f"  {r.SPEC:<38s} lag={r.lag_peak:.0f}d  r={r.r_peak:.3f}  ICC={r.icc_mean:.3f}")

    peak.to_csv(OUT_TAB / "E2_h1c_summary.csv", index=False)
    _info("Saved: E2_h1c_summary.csv")

    return peak


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig1_xcorr_heatmap(xcorr: pd.DataFrame, peak: pd.DataFrame) -> None:
    """
    Heatmap: species (rows) × lag (columns), colour = Pearson r.
    Species ordered by peak r_peak (most responsive first).
    Positive-lag region highlighted.
    """
    apply_theme()

    spec_order = peak.sort_values("r_peak", ascending=False)["SPEC"].tolist()
    lag_cols   = sorted(xcorr["lag"].unique())

    # Pivot to matrix
    mat = xcorr.pivot(index="SPEC", columns="lag", values="r").reindex(
        index=spec_order, columns=lag_cols
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(mat.values, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)

    # Axes labels
    ax.set_xticks(range(len(lag_cols)))
    ax.set_xticklabels([str(l) for l in lag_cols], fontsize=8)
    ax.set_yticks(range(len(spec_order)))
    ax.set_yticklabels(
        [s.replace("_", " ") for s in spec_order], fontsize=8
    )

    # Highlight positive-lag region (lag 1–7)
    lag_1 = lag_cols.index(1) - 0.5
    lag_7 = lag_cols.index(7) + 0.5
    ax.axvspan(lag_1, lag_7, alpha=0.1, color="green", zorder=0)
    ax.axvline(lag_cols.index(0) - 0.5 + 0.5, color="black", lw=1.5, ls="--",
               label="lag = 0")

    plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.7)
    ax.set_xlabel("Lag (days) — positive: temperature leads mortality", fontsize=10)
    ax.set_ylabel("Species (ordered by peak r, lag 1–7d)", fontsize=10)
    ax.set_title("H1c: Cross-correlation between daily mortality rate and max temperature",
                 fontsize=11)

    save_fig(fig, OUT_FIG / "e2_fig1_xcorr_heatmap.pdf")
    plt.close(fig)
    _info("Saved: e2_fig1_xcorr_heatmap.pdf")


def fig2_icc_vs_xcorr(peak: pd.DataFrame) -> None:
    """
    Scatter: ICC mean vs. peak cross-correlation (r_peak at lag 1–7d).
    Tests whether high-ICC species show stronger temperature coupling.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(6.5, 5))

    # Error bars for ICC uncertainty
    ax.errorbar(
        peak["r_peak"], peak["icc_mean"],
        yerr=[peak["icc_mean"] - peak["icc_lo"],
              peak["icc_hi"]  - peak["icc_mean"]],
        fmt="none", ecolor="lightgray", elinewidth=1, capsize=3, zorder=1,
    )

    # Colour by circadian group
    niche_colors = {"matinal": "#4878CF", "crepuscular": "#D65F5F", "diurnal": "#6ACC65"}
    colors = peak["temp_niche"].map(niche_colors).fillna("gray")
    ax.scatter(peak["r_peak"], peak["icc_mean"], c=colors, s=70,
               edgecolors="white", linewidths=0.6, zorder=3)

    # Spearman annotation
    r_sp, p_sp = stats.spearmanr(peak["icc_mean"], peak["r_peak"])
    ax.text(0.05, 0.95, f"Spearman ρ = {r_sp:.2f}, p = {p_sp:.3f}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    # Annotate notable points
    for _, r in peak.nlargest(3, "r_peak").iterrows():
        short = r.SPEC.split("_")[1][:8]
        ax.annotate(short, (r.r_peak, r.icc_mean),
                    xytext=(5, 3), textcoords="offset points", fontsize=7)

    ax.axvline(0, color="lightgray", lw=0.8, ls="--")
    ax.axhline(peak["icc_mean"].mean(), color="gray", lw=0.8, ls=":", alpha=0.5)

    from matplotlib.patches import Patch
    legend_patches = [Patch(color=c, label=n) for n, c in niche_colors.items()]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right")

    ax.set_xlabel("Peak cross-correlation r (lag 1–7d, temperature → mortality)",
                  fontsize=10)
    ax.set_ylabel("ICC (intra-species mortality synchrony)", fontsize=10)
    ax.set_title("H1c × H1a: Does temperature coupling predict ICC?", fontsize=11)

    save_fig(fig, OUT_FIG / "e2_fig2_icc_vs_xcorr.pdf")
    plt.close(fig)
    _info("Saved: e2_fig2_icc_vs_xcorr.pdf")


def fig3_mortality_temp_overlay(sp_daily: pd.DataFrame, peak: pd.DataFrame) -> None:
    """
    Time series overlay for top-3 most temperature-responsive species.
    Dual-axis: mortality rate (left) and maxt (right).
    """
    apply_theme()
    top3 = peak.nlargest(3, "r_peak")["SPEC"].tolist()

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)

    for ax, spec in zip(axes, top3):
        sub = sp_daily[sp_daily["SPEC"] == spec].sort_values("Date")

        ax2  = ax.twinx()
        ax.plot(sub["Date"], sub["mean_mortality_rate"],
                color="#4878CF", lw=1.5, alpha=0.8, label="Mortality rate")
        ax.fill_between(sub["Date"], sub["mean_mortality_rate"],
                        alpha=0.2, color="#4878CF")
        ax2.plot(sub["Date"], sub["maxt"],
                 color="#D65F5F", lw=1.2, alpha=0.7, ls="--", label="Max temp (°C)")

        short = spec.replace("_", " ")
        peak_row = peak[peak["SPEC"] == spec].iloc[0]
        ax.set_title(
            f"{short}  |  ICC={peak_row.icc_mean:.3f}  "
            f"peak r={peak_row.r_peak:.3f} at lag {peak_row.lag_peak:.0f}d",
            fontsize=10, loc="left",
        )
        ax.set_ylabel("Daily mortality rate", fontsize=9, color="#4878CF")
        ax2.set_ylabel("Max temp (°C)", fontsize=9, color="#D65F5F")
        ax.tick_params(axis="y", labelcolor="#4878CF")
        ax2.tick_params(axis="y", labelcolor="#D65F5F")

    axes[-1].set_xlabel("Date", fontsize=10)
    fig.suptitle("H1c: Mortality pulses vs. temperature — top-3 species",
                 fontsize=12, y=1.01)
    fig.tight_layout()

    save_fig(fig, OUT_FIG / "e2_fig3_mortality_temp.pdf")
    plt.close(fig)
    _info("Saved: e2_fig3_mortality_temp.pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "="*65)
    print("E2 — Temperature × Mortality cross-correlation (H1c)")
    print("="*65)

    apply_theme()

    dm, icc = load_data()

    # Aggregate to species × day
    sp_daily = build_species_daily(dm)

    # Cross-correlations
    xcorr = compute_cross_correlations(sp_daily)
    xcorr.to_csv(OUT_TAB / "E2_cross_correlations.csv", index=False)
    _info("Saved: E2_cross_correlations.csv")

    # H1c summary
    peak = summarise_h1c(xcorr, icc)

    # Figures
    _header("Generating figures")
    fig1_xcorr_heatmap(xcorr, peak)
    fig2_icc_vs_xcorr(peak)
    fig3_mortality_temp_overlay(sp_daily, peak)

    print("\n" + "="*65)
    print("E2 complete. Next: E3_figures.py + E4_tables.py")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()

"""
E1_icc_analysis.py — Paper 3: ICC exists + body size as predictor
==================================================================
Tests H1a (synchronised mortality exists) and H1b (body size buffers
synchrony) using the species-level ICC table prepared in E0.

Hypotheses
----------
H1a : ICC_intra-species > 0 — tested via posterior credible intervals
      (CrI_lo > 0 = individual species), permutation baseline, and
      one-sample Wilcoxon against 0.
H1b : β(body_size → ICC) < 0 — tested via WLS regression (weights =
      1 / icc_ci_width²) and Spearman correlation. Larger species
      should have lower synchrony (body size buffers temperature shocks).
H1d : subfamily ICC rank ≈ inverse of subfamily body size rank —
      tested via Spearman rank correlation across subfamily means.

Outputs
-------
outputs/tables/paper3/E1_h1a_test.csv          — per-species CrI evidence
outputs/tables/paper3/E1_h1b_regression.csv    — WLS + Spearman results
outputs/tables/paper3/E1_h1d_subfamily.csv     — subfamily-level summary
outputs/figures/paper3/e1_fig1_icc_vs_size.pdf — scatter ICC ~ body mass
outputs/figures/paper3/e1_fig2_subfamily.pdf   — ICC by subfamily (dot plot)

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
import matplotlib.patches as mpatches
from scipy import stats
import statsmodels.formula.api as smf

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
from src.common.taxonomy import SUBFAMILY_ORDER

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _info(msg):   print(f"  [INFO]  {msg}")
def _result(msg): print(f"  [★]     {msg}")
def _warn(msg):   print(f"  [WARN]  {msg}")
def _header(msg): print(f"\n{'='*65}\n{msg}\n{'='*65}")


# ---------------------------------------------------------------------------
# Load E0 output
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    path = OUT_TAB / "E0_icc_species.csv"
    sp   = pd.read_csv(path)
    sp["obs_start"] = pd.to_datetime(sp["obs_start"])
    sp["obs_end"]   = pd.to_datetime(sp["obs_end"])
    _info(f"Loaded species table: {sp.shape[0]} rows")
    return sp


# ---------------------------------------------------------------------------
# H1a — Does synchronised mortality exist?
# ---------------------------------------------------------------------------
def test_h1a(sp: pd.DataFrame) -> pd.DataFrame:
    """
    Tests whether ICC > 0 at the species level.

    Evidence levels:
      Strong   : CrI_lo > 0.05  (lower bound clearly positive)
      Moderate : CrI_lo > 0.01  (lower bound clearly above near-zero)
      Weak     : CrI_lo > 0.00  (lower bound marginally positive)
      None     : CrI_lo <= 0.00 (interval includes 0)

    Also tests the assemblage-level hypothesis via a one-sample Wilcoxon
    signed-rank test on ICC means vs. a null of 0.
    """
    _header("H1a — Does synchronised mortality exist? (ICC > 0)")

    # Per-species CrI evidence
    def evidence(row):
        if row["icc_lo"] > 0.05:  return "Strong"
        if row["icc_lo"] > 0.01:  return "Moderate"
        if row["icc_lo"] > 0.00:  return "Weak"
        return "None"

    sp["h1a_evidence"] = sp.apply(evidence, axis=1)

    counts = sp["h1a_evidence"].value_counts()
    _result(f"Evidence per species: {counts.to_dict()}")

    # One-sample Wilcoxon: ICC means > 0
    stat, p_two = stats.wilcoxon(sp["icc_mean"], alternative="two-sided")
    _, p_one    = stats.wilcoxon(sp["icc_mean"], alternative="greater")
    _result(f"Wilcoxon signed-rank (vs. 0): W={stat:.1f}, p(two-sided)={p_two:.4f}, "
            f"p(one-sided greater)={p_one:.4f}")
    _result(f"H1a {'SUPPORTED' if p_one < 0.05 else 'NOT supported'}: "
            f"ICC means are {'significantly' if p_one < 0.05 else 'not significantly'} > 0")

    # Proportion with CrI_lo > 0.01
    prop = (sp["icc_lo"] > 0.01).mean()
    _result(f"Species with CrI_lo > 0.01: {(sp['icc_lo'] > 0.01).sum()}/18 ({prop:.0%})")

    # Assemblage mean
    _result(f"Assemblage mean ICC: {sp['icc_mean'].mean():.3f} ± {sp['icc_mean'].std():.3f} (SD)")

    # Output table
    out = sp[["SPEC", "SF", "logw_mass", "icc_mean", "icc_lo", "icc_hi",
              "icc_ci_width", "h1a_evidence", "temp_niche", "n_cohorts"]].copy()
    out = out.sort_values("icc_mean", ascending=False).reset_index(drop=True)
    out.to_csv(OUT_TAB / "E1_h1a_test.csv", index=False)
    _info(f"Saved: E1_h1a_test.csv")

    return sp


# ---------------------------------------------------------------------------
# H1b — Does body size predict ICC?
# ---------------------------------------------------------------------------
def test_h1b(sp: pd.DataFrame) -> dict:
    """
    Tests whether larger species have lower ICC (H1b: β < 0).

    Approach:
      1. Spearman rank correlation: logw_mass vs icc_mean
      2. WLS regression: icc_mean ~ logw_c + C(SF)
         weights = 1 / icc_ci_width² (inverse CI width squared)
         — downweights species with highly uncertain ICC estimates
      3. Sensitivity: WLS without subfamily control
      4. Spearman on subfamily means (H1d preview)
    """
    _header("H1b — Does body size predict ICC? (β < 0 expected)")

    # 1. Spearman correlation (no controls)
    r, p = stats.spearmanr(sp["logw_mass"], sp["icc_mean"])
    _result(f"Spearman ρ(logw_mass, ICC) = {r:.3f}, p = {p:.4f}")
    direction = "negative (H1b direction)" if r < 0 else "POSITIVE (H1b reversed)"
    _info(f"  Direction: {direction}")

    # 2. WLS with subfamily control
    sp["weights"] = 1 / (sp["icc_ci_width"] ** 2 + 1e-6)
    try:
        m_wls = smf.wls("icc_mean ~ logw_c + C(SF)", data=sp,
                         weights=sp["weights"]).fit()
        coef_size = m_wls.params.get("logw_c", np.nan)
        pval_size = m_wls.pvalues.get("logw_c", np.nan)
        r2_adj    = m_wls.rsquared_adj
        _result(f"WLS (ICC ~ body_size + subfamily):")
        _result(f"  β(logw_c) = {coef_size:.4f}  p = {pval_size:.4f}  R²_adj = {r2_adj:.3f}")
        _result(f"  H1b {'SUPPORTED' if pval_size < 0.05 and coef_size < 0 else 'NOT supported'}")
        wls_ok = True
    except Exception as e:
        _warn(f"WLS failed: {e}")
        coef_size, pval_size, r2_adj = np.nan, np.nan, np.nan
        wls_ok = False

    # 3. WLS without subfamily (simpler model)
    try:
        m_simple = smf.wls("icc_mean ~ logw_c", data=sp,
                            weights=sp["weights"]).fit()
        coef_s = m_simple.params["logw_c"]
        pval_s = m_simple.pvalues["logw_c"]
        _result(f"WLS simple (ICC ~ body_size, no SF control):")
        _result(f"  β(logw_c) = {coef_s:.4f}  p = {pval_s:.4f}  R²_adj = {m_simple.rsquared_adj:.3f}")
    except Exception as e:
        _warn(f"Simple WLS failed: {e}")
        coef_s, pval_s = np.nan, np.nan

    # 4. Notable outliers
    _result("Notable outliers:")
    # Highest ICC species by body size quartile
    sp_sorted = sp.sort_values("logw_mass")
    top_icc   = sp.nlargest(3, "icc_mean")[["SPEC", "logw_mass", "icc_mean"]]
    for _, r_ in top_icc.iterrows():
        _info(f"  High ICC: {r_.SPEC:<35s} logw={r_.logw_mass:.3f}  ICC={r_.icc_mean:.3f}")

    # Output table
    results = {
        "spearman_rho":   r,
        "spearman_p":     p,
        "wls_beta_size":  coef_size,
        "wls_p_size":     pval_size,
        "wls_r2_adj":     r2_adj,
        "wls_simple_beta": coef_s,
        "wls_simple_p":   pval_s,
    }
    out = pd.DataFrame([results])
    out.to_csv(OUT_TAB / "E1_h1b_regression.csv", index=False)
    _info(f"Saved: E1_h1b_regression.csv")

    return results


# ---------------------------------------------------------------------------
# H1d — Subfamily ICC ranking vs. body size ranking
# ---------------------------------------------------------------------------
def test_h1d(sp: pd.DataFrame) -> pd.DataFrame:
    """
    Tests whether subfamily ICC rank correlates inversely with
    subfamily mean body size rank.
    """
    _header("H1d — Subfamily ICC rank vs. body size rank")

    sf_summary = (
        sp.groupby("SF")
        .agg(
            n_species     = ("SPEC",     "count"),
            icc_mean_sf   = ("icc_mean", "mean"),
            icc_sd_sf     = ("icc_mean", "std"),
            logw_mean_sf  = ("logw_mass", "mean"),
        )
        .reset_index()
        .sort_values("icc_mean_sf", ascending=False)
        .reset_index(drop=True)
    )

    sf_summary["icc_rank"]  = sf_summary["icc_mean_sf"].rank(ascending=False)
    sf_summary["size_rank"] = sf_summary["logw_mean_sf"].rank(ascending=True)

    _info("Subfamily summary:")
    for _, r in sf_summary.iterrows():
        _info(f"  {r.SF:<20s}  n={r.n_species:.0f}  ICC={r.icc_mean_sf:.3f}±{r.icc_sd_sf:.3f}  "
              f"log10_mass={r.logw_mean_sf:.3f}  ICC_rank={r.icc_rank:.0f}  size_rank={r.size_rank:.0f}")

    # Spearman rank correlation
    if len(sf_summary) >= 4:
        rho, p = stats.spearmanr(sf_summary["logw_mean_sf"], sf_summary["icc_mean_sf"])
        _result(f"Spearman ρ(subfamily body size, ICC) = {rho:.3f}, p = {p:.4f}")
        if rho < 0 and p < 0.05:
            _result("H1d SUPPORTED: larger subfamilies have lower ICC")
        elif rho < 0:
            _result(f"H1d DIRECTIONAL but not significant (p={p:.3f})")
        else:
            _result(f"H1d NOT supported: correlation is {rho:.3f} (expected < 0)")
    else:
        _warn("Too few subfamilies for reliable Spearman test")
        rho, p = np.nan, np.nan

    sf_summary["spearman_rho"] = rho
    sf_summary["spearman_p"]   = p
    sf_summary.to_csv(OUT_TAB / "E1_h1d_subfamily.csv", index=False)
    _info("Saved: E1_h1d_subfamily.csv")

    return sf_summary


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig1_icc_vs_size(sp: pd.DataFrame) -> None:
    """
    Scatter: ICC mean vs. log10 body mass. Point size = CI width (uncertainty).
    Error bars = 95% Bayesian CrI. Regression line from WLS simple model.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=(7, 5.5))

    # Colour by subfamily
    sf_list   = sorted(sp["SF"].unique())
    cmap      = plt.cm.get_cmap("tab10", len(sf_list))
    sf_colors = {sf: cmap(i) for i, sf in enumerate(sf_list)}
    colors    = sp["SF"].map(sf_colors)

    # Error bars
    yerr_lo = (sp["icc_mean"] - sp["icc_lo"]).clip(lower=0)
    yerr_hi = (sp["icc_hi"]  - sp["icc_mean"]).clip(lower=0)
    ax.errorbar(
        sp["logw_mass"], sp["icc_mean"],
        yerr=[yerr_lo, yerr_hi],
        fmt="none", ecolor="lightgray", elinewidth=1, capsize=3, zorder=1,
    )

    # Scatter
    sc = ax.scatter(
        sp["logw_mass"], sp["icc_mean"],
        c=colors, s=80, zorder=3, edgecolors="white", linewidths=0.6,
    )

    # Regression line (simple WLS)
    x_range = np.linspace(sp["logw_mass"].min() - 0.1, sp["logw_mass"].max() + 0.1, 100)
    try:
        w = 1 / (sp["icc_ci_width"] ** 2 + 1e-6)
        m = smf.wls("icc_mean ~ logw_mass", data=sp, weights=w).fit()
        y_pred = m.params["Intercept"] + m.params["logw_mass"] * x_range
        ls     = "--" if m.pvalues["logw_mass"] < 0.05 else ":"
        ax.plot(x_range, y_pred, ls, color="gray", lw=1.5,
                label=f"WLS: β={m.params['logw_mass']:.3f}, p={m.pvalues['logw_mass']:.3f}")
    except Exception:
        pass

    # Annotate outliers
    for _, r in sp.iterrows():
        if r["icc_mean"] > 0.34 or r["icc_mean"] < 0.115:
            short = r["SPEC"].split("_")[1][:8]
            ax.annotate(
                short,
                (r["logw_mass"], r["icc_mean"]),
                xytext=(5, 4), textcoords="offset points",
                fontsize=7, color="dimgray",
            )

    # Legend for subfamilies
    patches = [mpatches.Patch(color=sf_colors[sf], label=sf) for sf in sf_list]
    ax.legend(handles=patches, fontsize=8, loc="upper right", framealpha=0.9)

    ax.axhline(0, color="lightgray", lw=0.8, ls="--")
    ax.set_xlabel("log₁₀ worker body mass (mg)", fontsize=11)
    ax.set_ylabel("ICC (intra-species mortality synchrony)", fontsize=11)
    ax.set_title("H1b: Does body size buffer mortality synchrony?", fontsize=12)
    ax.set_ylim(-0.05, 0.62)

    save_fig(fig, OUT_FIG / "e1_fig1_icc_vs_size.pdf")
    plt.close(fig)
    _info("Saved: e1_fig1_icc_vs_size.pdf")


def fig2_icc_by_subfamily(sp: pd.DataFrame, sf_summary: pd.DataFrame) -> None:
    """
    Dot plot: ICC by subfamily, ordered by subfamily mean body size.
    Shows individual species (points) + subfamily mean (diamond).
    """
    apply_theme()

    # Order subfamilies by mean body size (ascending)
    sf_order = sf_summary.sort_values("logw_mean_sf")["SF"].tolist()
    sp["SF_ord"] = pd.Categorical(sp["SF"], categories=sf_order, ordered=True)
    sp_s = sp.sort_values("SF_ord")

    fig, ax = plt.subplots(figsize=(8, 5))

    y_pos   = {sf: i for i, sf in enumerate(sf_order)}
    cmap    = plt.cm.get_cmap("tab10", len(sf_order))

    for sf in sf_order:
        sub   = sp_s[sp_s["SF"] == sf]
        yi    = y_pos[sf]
        color = cmap(yi)

        # Individual species error bars
        for _, r in sub.iterrows():
            ax.errorbar(
                r["icc_mean"], yi,
                xerr=[[r["icc_mean"] - r["icc_lo"]], [r["icc_hi"] - r["icc_mean"]]],
                fmt="o", color=color, ms=6, elinewidth=1, capsize=3, alpha=0.8,
            )

        # Subfamily mean diamond
        mean_icc = sub["icc_mean"].mean()
        ax.scatter([mean_icc], [yi], marker="D", s=100, color=color,
                   edgecolors="black", linewidths=0.8, zorder=5)

        # Subfamily mean body size annotation
        mean_mass = sf_summary[sf_summary["SF"] == sf]["logw_mean_sf"].values[0]
        ax.text(0.57, yi, f"log₁₀m={mean_mass:.2f}", va="center", fontsize=8, color="gray")

    ax.set_yticks(list(y_pos.values()))
    ax.set_yticklabels(sf_order, fontsize=10)
    ax.axvline(0, color="lightgray", lw=0.8, ls="--")
    ax.set_xlabel("ICC (intra-species mortality synchrony)", fontsize=11)
    ax.set_title("H1d: Subfamily ICC vs. body size ranking\n"
                 "(ordered by increasing mean body mass, small → large)", fontsize=11)
    ax.set_xlim(-0.05, 0.65)
    ax.invert_yaxis()

    fig.tight_layout()
    save_fig(fig, OUT_FIG / "e1_fig2_subfamily.pdf")
    plt.close(fig)
    _info("Saved: e1_fig2_subfamily.pdf")


# ---------------------------------------------------------------------------
# Sensitivity: restrict to Moderate/Strong CrI species (CrI_lo > 0.01)
# ---------------------------------------------------------------------------
def sensitivity_strong_moderate(sp: pd.DataFrame) -> dict:
    """
    Re-runs body-size null (H1b) restricted to the 9 species whose credible
    intervals clearly exclude zero (CrI_lo > 0.01: Moderate + Strong evidence).

    Tests whether the size-null is robust to excluding the 9 'Weak' species
    that have the widest posterior distributions.

    Outputs
    -------
    E1_h1b_sensitivity_strong.csv — n_species, Spearman ρ/p, WLS β/p
    """
    sp_sub = sp[sp["icc_lo"] > 0.01].copy()
    n = len(sp_sub)
    _header(f"H1b Sensitivity — restrict to CrI_lo > 0.01  (N = {n})")

    # Spearman correlation
    r, p = stats.spearmanr(sp_sub["logw_mass"], sp_sub["icc_mean"])
    _result(f"Spearman ρ(logw_mass, ICC) = {r:.3f}, p = {p:.4f}  (N={n})")

    # WLS simple (no subfamily — too few groups at N=9 for a reliable control)
    sp_sub["logw_c"]  = sp_sub["logw_mass"] - sp_sub["logw_mass"].mean()
    sp_sub["weights"] = 1 / (sp_sub["icc_ci_width"] ** 2 + 1e-6)
    try:
        m    = smf.wls("icc_mean ~ logw_c", data=sp_sub,
                       weights=sp_sub["weights"]).fit()
        beta = m.params["logw_c"]
        pval = m.pvalues["logw_c"]
        _result(f"WLS β(logw_c) = {beta:.4f},  p = {pval:.4f},  "
                f"R²_adj = {m.rsquared_adj:.3f}")
        _result(f"H1b sensitivity: "
                + ("NULL maintained" if pval > 0.05 or beta > 0 else "⚠️ CHANGED"))
    except Exception as e:
        _warn(f"WLS failed: {e}")
        beta, pval = float("nan"), float("nan")

    result = {
        "n_species":    n,
        "spearman_rho": r,
        "spearman_p":   p,
        "wls_beta":     beta,
        "wls_p":        pval,
    }
    pd.DataFrame([result]).to_csv(OUT_TAB / "E1_h1b_sensitivity_strong.csv", index=False)
    _info("Saved: E1_h1b_sensitivity_strong.csv")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "="*65)
    print("E1 — ICC analysis: H1a (exists), H1b (size→ICC), H1d (subfamily)")
    print("="*65)

    apply_theme()
    sp = load_data()

    # H1a
    sp = test_h1a(sp)

    # H1b
    h1b_results = test_h1b(sp)

    # H1b sensitivity: restrict to Moderate/Strong CrI species
    sens_results = sensitivity_strong_moderate(sp)

    # H1d
    sf_summary = test_h1d(sp)

    # Figures
    _header("Generating figures")
    fig1_icc_vs_size(sp)
    fig2_icc_by_subfamily(sp, sf_summary)

    # Final summary
    _header("Summary of E1 results")
    _result(f"H1a: Assemblage ICC > 0 — Wilcoxon test (see output)")
    _result(f"H1b: Spearman ρ(size, ICC) = {h1b_results['spearman_rho']:.3f}, "
            f"p = {h1b_results['spearman_p']:.4f}")
    _result(f"H1b: WLS β = {h1b_results['wls_simple_beta']:.4f}, "
            f"p = {h1b_results['wls_simple_p']:.4f}")
    _result(f"H1b sensitivity (CrI_lo>0.01, N={sens_results['n_species']}): "
            f"ρ = {sens_results['spearman_rho']:.3f}, p = {sens_results['spearman_p']:.4f}  |  "
            f"WLS β = {sens_results['wls_beta']:.4f}, p = {sens_results['wls_p']:.4f}")
    rho_sf = sf_summary["spearman_rho"].iloc[0]
    p_sf   = sf_summary["spearman_p"].iloc[0]
    _result(f"H1d: Spearman ρ(subfamily size, ICC) = {rho_sf:.3f}, p = {p_sf:.4f}")

    print("\n" + "="*65)
    print("E1 complete. Next: E2_temperature.py (H1c cross-correlation)")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()

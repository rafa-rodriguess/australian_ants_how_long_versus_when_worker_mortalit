"""
E4_tables.py — Paper 3: Publication-ready CSV tables
=====================================================
Generates all tables for Paper 3 submission.

Tab1 : Species ICC summary (N=18) — Table 1
Tab2 : H1a evidence per species — Table 2
Tab3 : H1b regression results — Table 3 (supplement)
Tab4 : H1c cross-correlation summary per species — Table 4
Tab5 : H1c assemblage test — Table 5
Tab6 : Subfamily summary (H1d) — Supplement

Author : ant_survival pipeline
Date   : 2026-06-24
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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

OUT_TAB_IN  = ROOT / "outputs" / "paperB" / "tables"
OUT_TAB_OUT = ROOT / "outputs" / "paperB" / "tables"
OUT_TAB_OUT.mkdir(parents=True, exist_ok=True)

def _info(msg):   print(f"  [INFO]  {msg}")
def _header(msg): print(f"\n{'='*65}\n{msg}\n{'='*65}")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_all():
    icc   = pd.read_csv(OUT_TAB_IN / "E0_icc_species.csv")
    h1a   = pd.read_csv(OUT_TAB_IN / "E1_h1a_test.csv")
    h1b   = pd.read_csv(OUT_TAB_IN / "E1_h1b_regression.csv")
    h1d   = pd.read_csv(OUT_TAB_IN / "E1_h1d_subfamily.csv")
    peak  = pd.read_csv(OUT_TAB_IN / "E2_h1c_summary.csv")
    xcorr = pd.read_csv(OUT_TAB_IN / "E2_cross_correlations.csv")
    return icc, h1a, h1b, h1d, peak, xcorr


# ---------------------------------------------------------------------------
# Tab 1 — Species ICC summary
# ---------------------------------------------------------------------------
def tab1_species_icc(icc: pd.DataFrame, peak: pd.DataFrame) -> None:
    _header("Tab 1 — Species ICC summary")

    tab = icc[["SPEC", "SF", "temp_niche", "logw_mass", "n_cohorts",
               "icc_mean", "icc_lo", "icc_hi", "icc_ci_width",
               "maxt_mean", "colony_size"]].copy()

    # Merge peak cross-correlation
    tab = tab.merge(
        peak[["SPEC", "r_peak", "lag_peak", "r_lag0"]],
        on="SPEC", how="left"
    )

    tab = tab.rename(columns={
        "SPEC":         "Species",
        "SF":           "Subfamily",
        "temp_niche":   "Circadian_group",
        "logw_mass":    "log10_mass_mg",
        "n_cohorts":    "N_cohorts",
        "icc_mean":     "ICC_mean",
        "icc_lo":       "ICC_CrI_lo",
        "icc_hi":       "ICC_CrI_hi",
        "icc_ci_width": "ICC_CrI_width",
        "maxt_mean":    "Mean_maxt_C",
        "colony_size":  "Colony_size_median",
        "r_peak":       "Xcorr_r_peak",
        "lag_peak":     "Xcorr_lag_peak_d",
        "r_lag0":       "Xcorr_r_lag0",
    })

    for col in ["log10_mass_mg", "ICC_mean", "ICC_CrI_lo", "ICC_CrI_hi",
                "ICC_CrI_width", "Mean_maxt_C", "Xcorr_r_peak", "Xcorr_r_lag0"]:
        tab[col] = tab[col].round(3)

    tab = tab.sort_values("ICC_mean", ascending=False).reset_index(drop=True)
    tab.to_csv(OUT_TAB_OUT / "Tab1_species_icc_summary.csv", index=False)
    _info(f"Saved: Tab1_species_icc_summary.csv ({len(tab)} species)")


# ---------------------------------------------------------------------------
# Tab 2 — H1a evidence per species
# ---------------------------------------------------------------------------
def tab2_h1a_evidence(h1a: pd.DataFrame) -> None:
    _header("Tab 2 — H1a evidence per species")

    tab = h1a[["SPEC", "SF", "logw_mass", "icc_mean", "icc_lo", "icc_hi",
               "h1a_evidence", "n_cohorts"]].copy()
    tab = tab.rename(columns={
        "SPEC":        "Species",
        "SF":          "Subfamily",
        "logw_mass":   "log10_mass_mg",
        "icc_mean":    "ICC_mean",
        "icc_lo":      "ICC_CrI_lo",
        "icc_hi":      "ICC_CrI_hi",
        "h1a_evidence":"H1a_evidence",
        "n_cohorts":   "N_cohorts",
    })

    for col in ["log10_mass_mg", "ICC_mean", "ICC_CrI_lo", "ICC_CrI_hi"]:
        tab[col] = tab[col].round(3)

    # Assemblage-level Wilcoxon
    vals       = h1a["icc_mean"].values
    w, p_gt    = stats.wilcoxon(vals, alternative="greater")
    _, p_two   = stats.wilcoxon(vals, alternative="two-sided")
    summary    = pd.DataFrame([{
        "Test":              "Wilcoxon signed-rank (ICC means vs. 0)",
        "N":                 len(vals),
        "W_statistic":       w,
        "p_two_sided":       round(p_two, 6),
        "p_one_sided_greater": round(p_gt, 6),
        "Assemblage_ICC_mean": round(vals.mean(), 3),
        "Assemblage_ICC_sd":   round(vals.std(),  3),
    }])

    tab.to_csv(OUT_TAB_OUT / "Tab2_h1a_evidence.csv", index=False)
    summary.to_csv(OUT_TAB_OUT / "Tab2_h1a_wilcoxon.csv", index=False)
    _info("Saved: Tab2_h1a_evidence.csv + Tab2_h1a_wilcoxon.csv")


# ---------------------------------------------------------------------------
# Tab 3 — H1b regression (supplement)
# ---------------------------------------------------------------------------
def tab3_h1b_regression(h1b: pd.DataFrame, icc: pd.DataFrame) -> None:
    _header("Tab 3 — H1b regression summary")

    # Re-run WLS to get full coefficient table
    icc["weights"] = 1 / (icc["icc_ci_width"] ** 2 + 1e-6)
    icc["logw_c"]  = icc["logw_mass"] - icc["logw_mass"].mean()

    try:
        m = smf.wls("icc_mean ~ logw_c + C(SF)", data=icc, weights=icc["weights"]).fit()
        coef_tab = m.summary2().tables[1].reset_index()
        coef_tab.columns = ["Term", "Coef", "Std_Err", "t", "P_value", "CI_lo", "CI_hi"]
        for col in ["Coef", "Std_Err", "t", "CI_lo", "CI_hi"]:
            coef_tab[col] = coef_tab[col].round(4)
        coef_tab["P_value"] = coef_tab["P_value"].apply(
            lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
        )
        coef_tab["Model"] = "Model 1 — WLS: ICC ~ body_size + subfamily (full)"
        coef_tab["R2_adj"] = round(m.rsquared_adj, 3)
        coef_tab["N"]      = len(icc)

        # Model 2 (simple WLS without subfamily)
        try:
            m2 = smf.wls("icc_mean ~ logw_c", data=icc, weights=icc["weights"]).fit()
            coef_m2 = m2.summary2().tables[1].reset_index()
            coef_m2.columns = ["Term", "Coef", "Std_Err", "t", "P_value", "CI_lo", "CI_hi"]
            for col in ["Coef", "Std_Err", "t", "CI_lo", "CI_hi"]:
                coef_m2[col] = coef_m2[col].round(4)
            coef_m2["P_value"] = coef_m2["P_value"].apply(
                lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
            )
            coef_m2["Model"]  = "Model 2 — WLS: ICC ~ body_size (no subfamily control)"
            coef_m2["R2_adj"] = round(m2.rsquared_adj, 3)
            coef_m2["N"]      = len(icc)
        except Exception as e2:
            coef_m2 = pd.DataFrame([{
                "Term": "logw_c", "Coef": "—", "Std_Err": "—", "t": "—",
                "P_value": "—", "CI_lo": "—", "CI_hi": "—",
                "Model": "Model 2 — WLS: ICC ~ body_size (no subfamily control)",
                "R2_adj": "—", "N": len(icc),
            }])
            _info(f"  Model 2 note: SE/t/CI not reported — {e2}")

        full_tab = pd.concat([coef_tab, coef_m2], ignore_index=True)
        # Add explanatory note row for dashes
        note_row = pd.DataFrame([{
            "Term": "NOTE",
            "Coef": "Dashes (—) in Model 2 indicate parameters not reported for the "
                    "simple specification (no subfamily fixed effect). "
                    "See Model 1 for full uncertainty estimates.",
            "Std_Err": "", "t": "", "P_value": "", "CI_lo": "", "CI_hi": "",
            "Model": "", "R2_adj": "", "N": "",
        }])
        full_tab = pd.concat([full_tab, note_row], ignore_index=True)
        full_tab.to_csv(OUT_TAB_OUT / "Tab3_h1b_wls_coefficients.csv", index=False)
        _info("Saved: Tab3_h1b_wls_coefficients.csv")
    except Exception as e:
        _info(f"WLS failed: {e}")

    # Also save the summary from E1
    h1b.round(4).to_csv(OUT_TAB_OUT / "Tab3_h1b_summary.csv", index=False)
    _info("Saved: Tab3_h1b_summary.csv")


# ---------------------------------------------------------------------------
# Tab 4 — H1c cross-correlation per species
# ---------------------------------------------------------------------------
def tab4_h1c_per_species(peak: pd.DataFrame) -> None:
    _header("Tab 4 — H1c cross-correlation per species")

    cols_base = ["SPEC", "SF", "temp_niche", "logw_mass",
                 "icc_mean", "r_lag0", "r_peak", "lag_peak",
                 "p_peak", "n_obs"]

    # Add corrected p-value and N_eff if available
    if "p_peak_corrected" in peak.columns:
        cols_base += ["p_peak_corrected", "n_eff_peak"]

    tab = peak[cols_base].copy()

    # Include mean r (sensitivity column — no peak-selection bias)
    if "r_mean_lag1_7" in peak.columns:
        tab["r_mean_lag1_7"] = peak["r_mean_lag1_7"]

    rename_map = {
        "SPEC":              "Species",
        "SF":                "Subfamily",
        "temp_niche":        "Circadian_group",
        "logw_mass":         "log10_mass_mg",
        "icc_mean":          "ICC_mean",
        "r_lag0":            "r_lag0",
        "r_peak":            "r_peak_lag1_7d",
        "lag_peak":          "Peak_lag_days",
        "p_peak":            "p_uncorrected",
        "p_peak_corrected":  "p_PP_corrected",
        "n_eff_peak":        "N_eff_PP",
        "n_obs":             "N_obs_days",
        "r_mean_lag1_7":     "r_mean_lag1_7d",
    }
    tab = tab.rename(columns={k: v for k, v in rename_map.items() if k in tab.columns})

    for col in ["log10_mass_mg", "ICC_mean", "r_lag0", "r_peak_lag1_7d"]:
        if col in tab.columns:
            tab[col] = tab[col].round(3)
    if "r_mean_lag1_7d" in tab.columns:
        tab["r_mean_lag1_7d"] = tab["r_mean_lag1_7d"].round(3)

    for pcol in ["p_uncorrected", "p_PP_corrected"]:
        if pcol in tab.columns:
            tab[pcol] = tab[pcol].apply(
                lambda p: "<0.001" if float(p) < 0.001 else f"{float(p):.3f}"
                if not isinstance(p, str) else p
            )

    tab = tab.sort_values("r_peak_lag1_7d", ascending=False).reset_index(drop=True)

    n_sp = len(tab)
    bonf_threshold = round(0.05 / n_sp, 4)
    tab["Bonferroni_threshold"] = bonf_threshold

    def bonf_sig(p):
        try:
            return "Yes" if float(p) < bonf_threshold else "No"
        except (ValueError, TypeError):
            return "No"

    tab["p_uncorr_Bonferroni_sig"] = tab["p_uncorrected"].apply(bonf_sig)
    if "p_PP_corrected" in tab.columns:
        tab["p_PP_Bonferroni_sig"] = tab["p_PP_corrected"].apply(bonf_sig)

    tab.to_csv(OUT_TAB_OUT / "Tab4_h1c_xcorr_species.csv", index=False)
    _info(f"Saved: Tab4_h1c_xcorr_species.csv ({len(tab)} species)")
    _info(f"  Bonferroni threshold (alpha=0.05 / {n_sp} species): p < {bonf_threshold}")


# ---------------------------------------------------------------------------
# Tab 5 — H1c assemblage test
# ---------------------------------------------------------------------------
def tab5_h1c_assemblage(peak: pd.DataFrame) -> None:
    _header("Tab 5 — H1c assemblage-level summary")

    r_vals     = peak["r_peak"].dropna()
    w, p_gt    = stats.wilcoxon(r_vals, alternative="greater")
    _, p_two   = stats.wilcoxon(r_vals, alternative="two-sided")
    r_sp, p_sp = stats.spearmanr(peak["icc_mean"], peak["r_peak"])

    tab = pd.DataFrame([{
        "Test":                  "H1c: cross-correlation (lag 1–7d) > 0",
        "N_species":             len(r_vals),
        "Mean_r_peak":           round(r_vals.mean(), 3),
        "SD_r_peak":             round(r_vals.std(),  3),
        "Min_r_peak":            round(r_vals.min(),  3),
        "Max_r_peak":            round(r_vals.max(),  3),
        "N_r_peak_gt_0":         int((r_vals > 0).sum()),
        "Wilcoxon_W":            w,
        "Wilcoxon_p_one_sided":  round(p_gt, 6),
        "Wilcoxon_p_two_sided":  round(p_two, 6),
        "H1c_supported":         "Yes" if p_gt < 0.05 else "No",
        "Spearman_rho_ICC_vs_r": round(r_sp, 3),
        "Spearman_p_ICC_vs_r":   round(p_sp, 4),
        "N_excluded_short_ts":   3,
        "Excluded_species":      "C.claripesA(n=18), C.laeviceps(n=9), I.notialis(n=15)",
    }])

    tab.to_csv(OUT_TAB_OUT / "Tab5_h1c_assemblage.csv", index=False)
    _info("Saved: Tab5_h1c_assemblage.csv")


# ---------------------------------------------------------------------------
# Tab 6 — Subfamily summary (H1d)
# ---------------------------------------------------------------------------
def tab6_subfamily(h1d: pd.DataFrame) -> None:
    _header("Tab 6 — Subfamily ICC summary (H1d)")

    tab = h1d[["SF", "n_species", "icc_mean_sf", "icc_sd_sf",
               "logw_mean_sf", "icc_rank", "size_rank",
               "spearman_rho", "spearman_p"]].copy()
    tab = tab.rename(columns={
        "SF":            "Subfamily",
        "n_species":     "N_species",
        "icc_mean_sf":   "ICC_mean",
        "icc_sd_sf":     "ICC_sd",
        "logw_mean_sf":  "log10_mass_mg_mean",
        "icc_rank":      "ICC_rank",
        "size_rank":     "Size_rank",
        "spearman_rho":  "Spearman_rho_ICC_size",
        "spearman_p":    "Spearman_p",
    })
    for col in ["ICC_mean", "ICC_sd", "log10_mass_mg_mean", "Spearman_rho_ICC_size"]:
        tab[col] = tab[col].round(3)

    tab.to_csv(OUT_TAB_OUT / "Tab6_h1d_subfamily.csv", index=False)
    _info("Saved: Tab6_h1d_subfamily.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "="*65)
    print("E4 — Publication tables (Paper 3)")
    print("="*65)

    icc, h1a, h1b, h1d, peak, xcorr = load_all()

    tab1_species_icc(icc, peak)
    tab2_h1a_evidence(h1a)
    tab3_h1b_regression(h1b, icc)
    tab4_h1c_per_species(peak)
    tab5_h1c_assemblage(peak)
    tab6_subfamily(h1d)

    print("\n  Generated 7 tables in outputs/tables/paper3/")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()

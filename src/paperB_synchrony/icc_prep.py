"""
E0_prepare_data.py — Paper 3: Body size buffers mortality synchrony
====================================================================
Prepares all datasets for Paper 3 (synchrony + temperature) analyses.

Hypotheses tested downstream:
  H1a: ICC_intra-species > 0  (synchronised mortality exists)
  H1b: β(body_size → ICC) < 0  (larger species have less synchronised mortality)
  H1c: cross-corr(daily_mortality_rate, maxt) > 0 at lag 1–7 days
  H1d: subfamily ICC ranking ≈ inverse of subfamily mean body size

Outputs:
  outputs/tables/paper3/E0_icc_species.csv       — ICC merged with traits (N=18)
  outputs/tables/paper3/E0_daily_mortality.csv   — daily cohort-level mortality rates
  outputs/tables/paper3/E0_species_overlap.csv   — temporal overlap audit per species pair

Author: ant_survival pipeline
Date  : 2026-06-24
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[2]
DRYAD   = ROOT / "DRYAD_DATA" / "DATA"
OUT_TAB = ROOT / "outputs" / "paperB" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from common.load import load_field
from common.taxonomy import SUBFAMILY_ORDER

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _info(msg: str)    -> None: print(f"  [INFO]  {msg}")
def _result(msg: str)  -> None: print(f"  [★]     {msg}")
def _warn(msg: str)    -> None: print(f"  [WARN]  {msg}")
def _header(msg: str)  -> None: print(f"\n{'='*65}\n{msg}\n{'='*65}")


# ---------------------------------------------------------------------------
# 1. Load ICC table (published posterior means from Riskas et al. 2026)
# ---------------------------------------------------------------------------
def load_icc() -> pd.DataFrame:
    """
    Load the Bayesian ICC estimates (TableB_ICC_by_species.csv) from the
    Dryad export folder. ICC is the intra-class correlation of daily
    survival probability across cohorts within the same species.

    ICC ≈ 0: cohort deaths are independent (no synchrony)
    ICC > 0: cohort deaths are correlated (synchronised mortality)

    Returns
    -------
    pd.DataFrame with columns: species, icc_mean, icc_lo, icc_hi
    """
    _header("Loading ICC by species (Riskas et al. 2026 Bayesian estimates)")
    path = DRYAD / "exports" / "cohort_effects" / "TableB_ICC_by_species.csv"
    icc  = pd.read_csv(path)
    icc  = icc.rename(columns={
        "species":  "SPEC",
        "mean":     "icc_mean",
        "CrI_2.5":  "icc_lo",
        "CrI_97.5": "icc_hi",
    })
    _info(f"Loaded {len(icc)} species, columns: {icc.columns.tolist()}")
    _info(f"ICC range: {icc['icc_mean'].min():.3f} – {icc['icc_mean'].max():.3f}")
    _result(f"Species with ICC credible interval excluding 0 "
            f"(CrI_lo > 0.01): "
            f"{(icc['icc_lo'] > 0.01).sum()}/{len(icc)}")
    return icc


# ---------------------------------------------------------------------------
# 2. Merge ICC with species-level traits
# ---------------------------------------------------------------------------
def build_species_table(icc: pd.DataFrame, field: pd.DataFrame) -> pd.DataFrame:
    """
    Merge ICC estimates with species-level body mass, subfamily, circadian group,
    colony size, foraging rate, and temperature exposure.

    Parameters
    ----------
    icc   : DataFrame with icc_mean, icc_lo, icc_hi per SPEC
    field : Raw field DataFrame (cohort × day level)

    Returns
    -------
    DataFrame at the species level (N=18) with all ICC + trait columns.
    """
    _header("Building species-level ICC + trait table")

    # Species-level aggregation from field data
    sp = (
        field.groupby("SPEC")
        .agg(
            SF           = ("SF",           "first"),
            logw_mass    = ("logw_mass",     "first"),
            peak_niche   = ("peak_niche",    "first"),
            temp_niche   = ("temp_niche",    "first"),
            colony_size  = ("colony_size",   "median"),
            forage_rate  = ("forage_rate",   "mean"),
            n_cohorts    = ("cohort_id",     "nunique"),
            n_obs_days   = ("Day",           "nunique"),
            maxt_mean    = ("maxt",          "mean"),
            maxt_max     = ("maxt",          "max"),
            obs_start    = ("Date",          "min"),
            obs_end      = ("Date",          "max"),
        )
        .reset_index()
    )

    # Merge ICC
    sp = sp.merge(icc, on="SPEC", how="left")

    # Derived: CI width (uncertainty in ICC estimate)
    sp["icc_ci_width"] = sp["icc_hi"] - sp["icc_lo"]

    # Centering for regression
    sp["logw_c"] = sp["logw_mass"] - sp["logw_mass"].mean()

    # Sort by ICC descending for readability
    sp = sp.sort_values("icc_mean", ascending=False).reset_index(drop=True)

    _info(f"Species table: {sp.shape[0]} rows × {sp.shape[1]} cols")
    _info(f"ICC mean range: {sp['icc_mean'].min():.3f} – {sp['icc_mean'].max():.3f}")
    _info(f"Body mass (log10) range: {sp['logw_mass'].min():.3f} – {sp['logw_mass'].max():.3f}")

    # Show top/bottom ICC species
    _result("Top 5 ICC species (most synchronised):")
    for _, r in sp.head(5).iterrows():
        _info(f"  {r.SPEC:<35s}  ICC={r.icc_mean:.3f} [{r.icc_lo:.3f}, {r.icc_hi:.3f}]  "
              f"log10_mass={r.logw_mass:.3f}")
    _result("Bottom 5 ICC species (least synchronised):")
    for _, r in sp.tail(5).iterrows():
        _info(f"  {r.SPEC:<35s}  ICC={r.icc_mean:.3f} [{r.icc_lo:.3f}, {r.icc_hi:.3f}]  "
              f"log10_mass={r.logw_mass:.3f}")

    return sp


# ---------------------------------------------------------------------------
# 3. Build daily mortality rates at cohort level
# ---------------------------------------------------------------------------
def build_daily_mortality(field: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily mortality rate per cohort as:
        deaths_on_day_t / workers_alive_at_start_of_day_t

    This is the primary time series used for H1c (cross-correlation with maxt).

    Parameters
    ----------
    field : Raw field DataFrame (cohort × day)

    Returns
    -------
    DataFrame with cohort_id, Date, SPEC, SF, logw_mass, maxt,
    daily_mortality_rate, workers_alive, deaths.
    """
    _header("Building daily cohort mortality rates")

    df = field.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # 'total' = workers alive; 'obs' = original cohort size at start
    # Estimate deaths as decrease in 'total' across consecutive days within cohort
    df = df.sort_values(["cohort_id", "Day"])

    def cohort_deaths(grp):
        grp = grp.sort_values("Day").copy()
        grp["workers_alive"] = grp["total"]
        # deaths = decrease from previous day (clipped at 0)
        grp["deaths"] = grp["total"].diff(-1).clip(lower=0).fillna(0).astype(int)
        grp["daily_mortality_rate"] = np.where(
            grp["workers_alive"] > 0,
            grp["deaths"] / grp["workers_alive"],
            np.nan,
        )
        return grp

    dm = df.groupby("cohort_id", group_keys=False).apply(cohort_deaths)

    keep = ["cohort_id", "Date", "Day", "SPEC", "SF", "logw_mass",
            "peak_niche", "temp_niche", "colony_size", "forage_rate",
            "maxt", "mint", "avgt", "precip",
            "workers_alive", "deaths", "daily_mortality_rate"]
    dm = dm[keep].copy()

    _info(f"Daily mortality table: {dm.shape[0]} rows × {dm.shape[1]} cols")
    _info(f"Date range: {dm['Date'].min()} – {dm['Date'].max()}")
    _info(f"Cohorts: {dm['cohort_id'].nunique()}")
    _info(f"Species: {dm['SPEC'].nunique()}")
    _result(f"Mean daily mortality rate: {dm['daily_mortality_rate'].mean():.4f}")
    _result(f"Max daily mortality rate: {dm['daily_mortality_rate'].max():.4f}")

    return dm


# ---------------------------------------------------------------------------
# 4. Temporal overlap audit
# ---------------------------------------------------------------------------
def temporal_overlap_audit(sp: pd.DataFrame) -> pd.DataFrame:
    """
    Identify which species were observed simultaneously (overlapping windows).
    Required for H1c: we can only compute cross-correlations between species
    that share sufficient overlapping time periods.

    Parameters
    ----------
    sp : Species-level DataFrame with obs_start and obs_end columns.

    Returns
    -------
    DataFrame with all species pairs and their overlap in days.
    """
    _header("Temporal overlap audit")

    sp["obs_start"] = pd.to_datetime(sp["obs_start"])
    sp["obs_end"]   = pd.to_datetime(sp["obs_end"])

    records = []
    specs = sp["SPEC"].tolist()
    for i, s1 in enumerate(specs):
        r1 = sp[sp["SPEC"] == s1].iloc[0]
        for j, s2 in enumerate(specs):
            if j <= i:
                continue
            r2    = sp[sp["SPEC"] == s2].iloc[0]
            start = max(r1["obs_start"], r2["obs_start"])
            end   = min(r1["obs_end"],   r2["obs_end"])
            days  = max(0, (end - start).days)
            records.append({"SPEC_A": s1, "SPEC_B": s2, "overlap_days": days})

    overlap_df = pd.DataFrame(records)

    # How many species have ≥30 days of overlap with at least 5 others?
    eligible = []
    for spec in specs:
        mask = ((overlap_df["SPEC_A"] == spec) | (overlap_df["SPEC_B"] == spec))
        n_partners = (overlap_df.loc[mask, "overlap_days"] >= 30).sum()
        eligible.append({"SPEC": spec, "n_partners_ge30d": n_partners})

    elig_df = pd.DataFrame(eligible).sort_values("n_partners_ge30d", ascending=False)

    _info(f"Total species pairs: {len(overlap_df)}")
    _result(f"Species with ≥30d overlap with ≥5 others (H1c eligible):")
    for _, r in elig_df[elig_df["n_partners_ge30d"] >= 5].iterrows():
        _info(f"  {r.SPEC:<40s}  partners≥30d: {r.n_partners_ge30d:.0f}")

    _result(f"Species eligible for H1c cross-correlation: "
            f"{(elig_df['n_partners_ge30d'] >= 5).sum()}")

    return overlap_df


# ---------------------------------------------------------------------------
# 5. Data integrity checks
# ---------------------------------------------------------------------------
def integrity_checks(sp: pd.DataFrame, dm: pd.DataFrame) -> None:
    """
    Validate key assumptions before running Paper 3 analyses.

    Checks:
      - All 18 species have ICC estimates
      - No missing body mass values
      - Daily mortality rates in [0, 1]
      - Temperature variables present
    """
    _header("Data Integrity Checks")

    checks_passed = 0
    checks_total  = 0

    def _check(cond: bool, label: str) -> None:
        nonlocal checks_passed, checks_total
        checks_total += 1
        if cond:
            checks_passed += 1
            _result(f"PASS  {label}")
        else:
            _warn(f"FAIL  {label}")

    _check(len(sp) == 18,                  "Species table has 18 rows")
    _check(sp["icc_mean"].notna().all(),   "ICC mean: no missing values")
    _check(sp["logw_mass"].notna().all(),  "logw_mass: no missing values")
    valid_rates = dm["daily_mortality_rate"].dropna()
    _check(
        valid_rates.between(0, 1, inclusive="both").all(),
        f"Valid daily mortality rates in [0, 1] ({len(valid_rates)} non-NaN rows)"
    )
    _check(dm["maxt"].notna().mean() > 0.95,  "maxt: <5% missing")
    _check(dm["cohort_id"].nunique() == 106,  "Cohort count = 106")

    print(f"\n  → {checks_passed}/{checks_total} checks passed")
    if checks_passed < checks_total:
        _warn("Resolve failures before proceeding to E1.")
    else:
        _result("All checks passed. Ready for E1_icc_analysis.py")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "="*65)
    print("E0 — Paper 3 data preparation")
    print("="*65)

    # Load field data
    field = load_field()
    _info(f"Field data loaded: {field.shape[0]} rows × {field.shape[1]} cols")

    # 1. ICC table
    icc = load_icc()

    # 2. Species-level table
    sp = build_species_table(icc, field)
    sp.to_csv(OUT_TAB / "E0_icc_species.csv", index=False)
    _info(f"Saved: {OUT_TAB}/E0_icc_species.csv")

    # 3. Daily mortality rates
    dm = build_daily_mortality(field)
    dm.to_csv(OUT_TAB / "E0_daily_mortality.csv", index=False)
    _info(f"Saved: {OUT_TAB}/E0_daily_mortality.csv")

    # 4. Temporal overlap
    overlap = temporal_overlap_audit(sp)
    overlap.to_csv(OUT_TAB / "E0_species_overlap.csv", index=False)
    _info(f"Saved: {OUT_TAB}/E0_species_overlap.csv")

    # 5. Integrity checks
    integrity_checks(sp, dm)

    print("\n" + "="*65)
    print("E0 complete. Next: E1_icc_analysis.py")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()

"""
pgls_icc.py — Paper B: PGLS for ICC ~ body_size and ICC ~ temperature coupling
===============================================================================
Tests whether the body-size null (H1b) and temperature-coupling null (H1c)
survive phylogenetic correction with Pagel's λ estimated by maximum likelihood.

Rationale
---------
The 18-species assemblage is phylogenetically structured: all analyses using
species as replicates assume independence across the phylogeny. PGLS with a
Brownian-motion covariance matrix and Pagel's λ provides a principled
robustness check.

Tree: DRYAD_DATA/DATA/mr_phylo.tre — confirmed 18/18 study species present.

Outputs
-------
  outputs/paperB/tables/B_pgls_icc_bodysize.csv   — coef, SE, t, p, 95% CI, λ
  outputs/paperB/tables/B_pgls_icc_xcorr.csv      — coef, SE, t, p, 95% CI, λ (N≤15)
  outputs/paperB/tables/B_pgls_pagel_lambda.csv   — λ, LRT χ², LRT p for both models

Author: ant_survival pipeline (B4 revision — reviewer response)
Date  : 2026-06-28
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

warnings.filterwarnings("ignore")

_HERE    = Path(__file__).resolve().parent
# source_files/ — where outputs/ lives (same convention as existence_test.py)
ROOT_SRC = _HERE.parent.parent
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

# Walk up from source_files/ to find DRYAD_DATA/DATA/mr_phylo.tre
_DATA_ROOT = ROOT_SRC
for _candidate in [ROOT_SRC, ROOT_SRC.parent,
                   ROOT_SRC.parents[1], ROOT_SRC.parents[2]]:
    if (_candidate / "DRYAD_DATA" / "DATA" / "mr_phylo.tre").exists():
        _DATA_ROOT = _candidate
        break

OUT_TAB   = ROOT_SRC / "outputs" / "paperB" / "tables"
TREE_PATH = _DATA_ROOT / "DRYAD_DATA" / "DATA" / "mr_phylo.tre"
OUT_TAB.mkdir(parents=True, exist_ok=True)


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>  {m}")
def _ok(m):     print(f"  [OK] {m}")
def _warn(m):   print(f"  [WARN] {m}")


# ── Phylogenetic variance-covariance matrix (Brownian motion) ─────────────────

def build_phylo_vcov(species_list: list[str]) -> np.ndarray:
    """
    Build phylogenetic VCV matrix from mr_phylo.tre (ultrametric).
    V[i,j] = (root-to-tip_i + root-to-tip_j - patristic_distance_ij) / 2
    V[i,i] = root-to-tip_i
    Species absent from the tree get V[i,j]=0 (treated as unrelated).
    """
    import dendropy
    _header("Phylogenetic VCV matrix")

    tree = dendropy.Tree.get(
        path=str(TREE_PATH), schema="newick", preserve_underscores=True
    )

    # Root-to-tip distances
    rtt: dict[str, float] = {}
    for leaf in tree.leaf_node_iter():
        dist, node = 0.0, leaf
        while node.parent_node is not None:
            if node.edge.length is not None:
                dist += node.edge.length
            node = node.parent_node
        rtt[leaf.taxon.label] = dist

    T   = np.mean(list(rtt.values()))
    pdm = tree.phylogenetic_distance_matrix()
    ns  = pdm.taxon_namespace
    _result(f"Tree height T = {T:.4f} Myr  ({len(rtt)} tips)")

    def _lab(sp: str) -> str:
        return sp.replace(" ", "_")

    n = len(species_list)
    V = np.zeros((n, n))
    missing = []
    for i, si in enumerate(species_list):
        ti = ns.get_taxon(label=_lab(si))
        ri = rtt.get(_lab(si), T)
        if ti is None:
            missing.append(si)
        for j, sj in enumerate(species_list):
            tj = ns.get_taxon(label=_lab(sj))
            rj = rtt.get(_lab(sj), T)
            if i == j:
                V[i, j] = ri
            elif ti is not None and tj is not None:
                V[i, j] = (ri + rj - pdm.distance(ti, tj)) / 2.0
            # else V[i,j] = 0 (unrelated)

    if missing:
        _warn(f"Species not found in tree: {missing}")
    _result(f"V matrix {n}×{n}  min_offdiag={V[V != np.diag(V)].min():.4f}  "
            f"max_offdiag={V[V != np.diag(V)].max():.4f}")
    return V


# ── GLS log-likelihood ────────────────────────────────────────────────────────

def _gls_loglik(y: np.ndarray, X: np.ndarray, V: np.ndarray) -> float:
    n  = len(y)
    Vi = np.linalg.inv(V)
    b  = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    r  = y - X @ b
    s2 = (r @ Vi @ r) / n
    _, ld = np.linalg.slogdet(V)
    if s2 <= 0:
        return -np.inf
    return -n / 2 * np.log(2 * np.pi) - 0.5 * ld - n / 2 * np.log(s2) - n / 2


# ── Pagel's λ via ML ──────────────────────────────────────────────────────────

def estimate_pagel_lambda(y: np.ndarray, X: np.ndarray,
                          V: np.ndarray) -> dict:
    """Estimate Pagel's λ by maximising GLS log-likelihood over λ ∈ [0, 1]."""
    D = np.diag(np.diag(V))

    res = minimize_scalar(
        lambda lam: -_gls_loglik(y, X, lam * V + (1 - lam) * D),
        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6}
    )
    lam     = res.x
    ll_hat  = -res.fun
    ll_lam0 = _gls_loglik(y, X, D)
    ll_lam1 = _gls_loglik(y, X, V)

    lr  = 2 * (ll_hat - ll_lam0)
    p   = chi2.sf(lr, df=1)

    _result(f"Pagel λ = {lam:.4f}  "
            f"(LL_λ̂={ll_hat:.2f}, LL_λ=0={ll_lam0:.2f}, LL_λ=1={ll_lam1:.2f})")
    _result(f"LRT χ²(1) = {lr:.3f}  p = {p:.4f}")

    label = ("low — trait evolves independently of phylogeny" if lam < 0.3
             else "high — strong phylogenetic signal" if lam > 0.7
             else "moderate — partial phylogenetic signal")
    _result(f"Interpretation: {label}")

    return {
        "lambda_hat":    lam,
        "ll_lambda_hat": ll_hat,
        "ll_lambda_0":   ll_lam0,
        "ll_lambda_1":   ll_lam1,
        "LRT_chi2":      lr,
        "LRT_p":         p,
    }


# ── PGLS fit (intercept + one continuous predictor) ───────────────────────────

def fit_pgls(y: np.ndarray, X: np.ndarray, col_names: list[str],
             V: np.ndarray, lam: float) -> pd.DataFrame:
    """Fit GLS with Pagel-scaled VCV and return coefficients table."""
    import statsmodels.api as sm

    D     = np.diag(np.diag(V))
    V_lam = lam * V + (1 - lam) * D

    res  = sm.GLS(y, X, sigma=V_lam).fit()
    ci   = np.asarray(res.conf_int())          # shape (k, 2) — works for both ndarray and DataFrame
    rows = []
    for idx, (name, coef, se, tval, pval) in enumerate(zip(
            col_names, res.params, res.bse, res.tvalues, res.pvalues)):
        ci_lo = float(ci[idx, 0])
        ci_hi = float(ci[idx, 1])
        _result(f"  {name:20s}: coef={coef:.4f}  SE={se:.4f}  "
                f"t={tval:.3f}  p={pval:.4f}"
                + ("  ✱" if pval < 0.05 else ""))
        rows.append({
            "term":   name,
            "coef":   coef,
            "SE":     se,
            "t":      tval,
            "p":      pval,
            "ci_lo":  ci_lo,
            "ci_hi":  ci_hi,
        })
    return pd.DataFrame(rows)


# ── Model 1: ICC ~ body_size (N=18) ──────────────────────────────────────────

def pgls_icc_bodysize(icc_df: pd.DataFrame) -> dict:
    """PGLS: ICC mean ~ log10 body mass (H1b phylogenetic robustness check)."""
    _header("PGLS Model 1 — ICC ~ body_size  (N = 18)")

    df = icc_df.dropna(subset=["SPEC", "icc_mean", "logw_mass"]).copy()
    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()
    species = df["SPEC"].tolist()
    _result(f"Species: {len(species)}")

    V     = build_phylo_vcov(species)
    y     = df["icc_mean"].values
    X     = np.column_stack([np.ones(len(y)), df["logw_c"].values])
    pagel = estimate_pagel_lambda(y, X, V)

    pgls_df = fit_pgls(y, X, ["intercept", "logw_c"], V, pagel["lambda_hat"])
    pgls_df["lambda_hat"] = pagel["lambda_hat"]
    pgls_df["LRT_p"]      = pagel["LRT_p"]
    pgls_df["N"]          = len(species)
    pgls_df.to_csv(OUT_TAB / "B_pgls_icc_bodysize.csv", index=False)
    _ok("Saved B_pgls_icc_bodysize.csv")

    # Interpret body-size result
    bs_row = pgls_df[pgls_df["term"] == "logw_c"].iloc[0]
    _result(f"PGLS body-size: coef={bs_row['coef']:.4f}  "
            f"95%CI=[{bs_row['ci_lo']:.4f}, {bs_row['ci_hi']:.4f}]  "
            f"p={bs_row['p']:.4f}  λ={pagel['lambda_hat']:.4f}")
    _result("H1b PGLS: " + ("SIZE SIGNIFICANT" if bs_row["p"] < 0.05
                             else "NULL maintained after phylogenetic correction"))

    return {"pgls_df": pgls_df, "pagel": pagel}


# ── Model 2: ICC ~ r_peak temperature coupling (N ≤ 15) ──────────────────────

def pgls_icc_xcorr(icc_df: pd.DataFrame) -> dict:
    """
    PGLS: ICC mean ~ r_peak cross-correlation (H1c decoupling robustness).
    Requires E2_xcorr_species.csv from cross_correlation.py.
    """
    _header("PGLS Model 2 — ICC ~ r_peak  (species with xcorr data)")

    # Try multiple candidate column names from cross_correlation.py output
    xcorr_candidates = [
        OUT_TAB / "E2_xcorr_species.csv",
        OUT_TAB / "E2_h1c_summary.csv",
    ]
    xcorr_path = next((p for p in xcorr_candidates if p.exists()), None)

    if xcorr_path is None:
        _warn("No xcorr species file found — run cross_correlation.py first. "
              "Tried: " + ", ".join(str(p) for p in xcorr_candidates))
        return {}

    _ok(f"Loading xcorr from {xcorr_path.name}")
    xcorr = pd.read_csv(xcorr_path)

    # Normalise column name
    r_col = next((c for c in xcorr.columns if "r_peak" in c.lower() or
                  "peak_r" in c.lower() or c.lower() == "r"), None)
    if r_col is None:
        _warn(f"Cannot find r_peak column in {xcorr_path.name}. "
              f"Available columns: {list(xcorr.columns)}")
        return {}
    if r_col != "r_peak":
        xcorr = xcorr.rename(columns={r_col: "r_peak"})

    df = icc_df.merge(xcorr[["SPEC", "r_peak"]], on="SPEC")
    df = df.dropna(subset=["icc_mean", "r_peak"]).copy()
    _result(f"N species with ICC + xcorr: {len(df)}")

    df["r_peak_c"] = df["r_peak"] - df["r_peak"].mean()
    species = df["SPEC"].tolist()

    V     = build_phylo_vcov(species)
    y     = df["icc_mean"].values
    X     = np.column_stack([np.ones(len(y)), df["r_peak_c"].values])
    pagel = estimate_pagel_lambda(y, X, V)

    pgls_df = fit_pgls(y, X, ["intercept", "r_peak_c"], V, pagel["lambda_hat"])
    pgls_df["lambda_hat"] = pagel["lambda_hat"]
    pgls_df["LRT_p"]      = pagel["LRT_p"]
    pgls_df["N"]          = len(species)
    pgls_df.to_csv(OUT_TAB / "B_pgls_icc_xcorr.csv", index=False)
    _ok("Saved B_pgls_icc_xcorr.csv")

    xc_row = pgls_df[pgls_df["term"] == "r_peak_c"].iloc[0]
    _result(f"PGLS r_peak: coef={xc_row['coef']:.4f}  "
            f"95%CI=[{xc_row['ci_lo']:.4f}, {xc_row['ci_hi']:.4f}]  "
            f"p={xc_row['p']:.4f}  λ={pagel['lambda_hat']:.4f}")
    _result("H1c decoupling PGLS: " + ("COUPLED" if xc_row["p"] < 0.05
                                        else "NULL maintained — ICC decoupled from temp coupling"))

    return {"pgls_df": pgls_df, "pagel": pagel}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    _header("PAPER B — PGLS: ICC ~ body_size  and  ICC ~ r_peak")

    _result(f"OUT_TAB   = {OUT_TAB}")
    _result(f"TREE_PATH = {TREE_PATH}  (exists: {TREE_PATH.exists()})")

    icc_path = OUT_TAB / "E0_icc_species.csv"
    if not icc_path.exists():
        raise FileNotFoundError(
            f"ICC data not found: {icc_path}\n"
            "Run E0 (icc_prep.py) first."
        )
    icc_df = pd.read_csv(icc_path)
    _ok(f"Loaded ICC data: {len(icc_df)} species")

    # Model 1: ICC ~ body_size
    res_size  = pgls_icc_bodysize(icc_df)

    # Model 2: ICC ~ r_peak
    res_xcorr = pgls_icc_xcorr(icc_df)

    # Combined λ table
    lambda_rows = []
    for model_name, res in [("ICC~body_size", res_size),
                             ("ICC~r_peak",   res_xcorr)]:
        if res:
            lambda_rows.append({"model": model_name, **res["pagel"]})
    if lambda_rows:
        pd.DataFrame(lambda_rows).to_csv(
            OUT_TAB / "B_pgls_pagel_lambda.csv", index=False
        )
        _ok("Saved B_pgls_pagel_lambda.csv")

    # Final summary
    _header("PGLS Summary — Paper B")
    if res_size:
        bs = res_size["pgls_df"][res_size["pgls_df"]["term"] == "logw_c"].iloc[0]
        _result(f"ICC ~ body_size:  PGLS coef={bs['coef']:.4f}  "
                f"p={bs['p']:.4f}  λ={res_size['pagel']['lambda_hat']:.4f}")
    if res_xcorr:
        xc = res_xcorr["pgls_df"][res_xcorr["pgls_df"]["term"] == "r_peak_c"].iloc[0]
        _result(f"ICC ~ r_peak:    PGLS coef={xc['coef']:.4f}  "
                f"p={xc['p']:.4f}  λ={res_xcorr['pagel']['lambda_hat']:.4f}")

    _header("E5 PGLS complete.")


if __name__ == "__main__":
    main()

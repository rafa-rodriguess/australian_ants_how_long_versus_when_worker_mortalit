# Paper B — Verification Checklist

**Source of truth:** `main.tex`  
**How to use:** after running `paperB_pipeline.ipynb` end-to-end, locate each value in the output CSV and compare with the expected value below.

---

## Step E0 — `icc_prep.py`
Output: `outputs/paperB/tables/E0_icc_species.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 1 | Number of species | **18** | row count | ☐ |
| 2 | Number of cohorts (field) | **106** | sum of `n_cohorts` col | ☐ |
| 3 | All daily mortality rates in [0, 1] | **True** | integrity check in script output | ☐ |

---

## Step E1 — `existence_test.py`

### H1a — ICC existence
Output: `outputs/paperB/tables/Tab2_h1a_wilcoxon.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 4 | Assemblage mean ICC | **0.21** | `Assemblage_ICC_mean` col | ☐ |
| 5 | Assemblage ICC SD | **0.088** | `Assemblage_ICC_sd` col | ☐ |
| 6 | Wilcoxon W statistic | **171.0** | `W_statistic` col | ☐ |
| 7 | N species | **18** | `N` col | ☐ |
| 8 | p-value (two-sided) | **8 × 10⁻⁶** | `p_two_sided` col | ☐ |
| 9 | p-value (one-sided, > 0) | **4 × 10⁻⁶** | `p_one_sided_greater` col | ☐ |

Output: `outputs/paperB/tables/Tab2_h1a_evidence.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 10 | Species with Strong evidence (ICC > 0) | **1** (*R. metallica*) | `h1a_evidence == "Strong"` | ☐ |
| 11 | Species with Moderate evidence | **9** | `h1a_evidence == "Moderate"` | ☐ |
| 12 | Species with Weak evidence | **8** | `h1a_evidence == "Weak"` | ☐ |

### H1b — body size → ICC
Output: `outputs/paperB/tables/Tab3_h1b_summary.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 13 | Spearman ρ (logw vs ICC) | **+0.10** | `spearman_rho` col | ☐ |
| 14 | Spearman p-value | **p = 0.69** | `spearman_p` col | ☐ |
| 15 | WLS β (body size) | **0.049** | `wls_beta_size` col | ☐ |
| 16 | WLS p (body size) | **p = 0.35** | `wls_p_size` col | ☐ |
| 17 | WLS adjusted R² | **0.062** | `wls_r2_adj` col | ☐ |

### H1d — subfamily-level ICC rank
Output: `outputs/paperB/tables/Tab6_h1d_subfamily.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 18 | Subfamily Spearman ρ (ICC vs size) | **−0.30** | `Spearman_rho_ICC_size` col (any row — all equal) | ☐ |
| 19 | Subfamily Spearman p | **p = 0.624** | `Spearman_p` col | ☐ |
| 20 | Highest-ICC subfamily | **Myrmicinae** (mean 0.297) | `ICC_rank == 1` row | ☐ |
| 21 | Lowest-ICC subfamily | **Myrmeciinae** (mean 0.163) | `ICC_rank == 5` row | ☐ |

---

## Step E2 — `cross_correlation.py`

### H1c — mortality × temperature cross-correlation
Output: `outputs/paperB/tables/Tab5_h1c_assemblage.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 22 | N species tested | **15** | `N_species` col | ☐ |
| 23 | N species r_peak > 0 | **13** | `N_r_peak_gt_0` col | ☐ |
| 24 | Mean r_peak (lag 1–7 d) | **0.159** | `Mean_r_peak` col | ☐ |
| 25 | SD r_peak | **0.107** | `SD_r_peak` col | ☐ |
| 26 | Wilcoxon W | **117.0** | `Wilcoxon_W` col | ☐ |
| 27 | Wilcoxon p (one-sided) | **p = 0.000153** | `Wilcoxon_p_one_sided` col | ☐ |
| 28 | H1c supported | **Yes** | `H1c_supported` col | ☐ |
| 29 | N species excluded (short ts) | **3** | `N_excluded_short_ts` col | ☐ |

Output: `outputs/paperB/tables/Tab4_h1c_xcorr_species.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 30 | ICC vs r_peak Spearman ρ | **−0.004** | `Spearman_rho_ICC_vs_r` col in assemblage table | ☐ |
| 31 | ICC vs r_peak p | **p = 0.990** | `Spearman_p_ICC_vs_r` col | ☐ |

---

## Summary

**Total values to verify:** 31  
**Critical failures** (any of items 6–9, 13–14, 22–28): rerun the relevant script and check for data path issues.

**Run order:** A0 → B0 → E0 → E1 → E2 → E3 → E4 (GA optional)

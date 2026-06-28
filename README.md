# Worker mortality synchrony is widespread but decoupled from body size in Australian ants

**Paper B — Reproducible Analysis Pipeline**

Riskas et al. (2026) — *Ecological Entomology*  
Code: [github.com/rafa-rodriguess/australian_ants_how_long_versus_when_worker_mortalit](https://github.com/rafa-rodriguess/australian_ants_how_long_versus_when_worker_mortalit)

---

## How to reproduce

### 1. Install dependencies

```bash
conda env create -f ../environment.yml   # environment.yml lives one level up, in formatted_paperB/
conda activate main
```

### 2. Get the data

Run Step A0 in the notebook — it downloads `DATA.zip` from [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.j0zpc86s4) automatically.

If the pre-signed URL has expired (HTTP 403):
1. Go to: https://datadryad.org/dataset/doi:10.5061/dryad.j0zpc86s4
2. Click **Download dataset** to get `DATA.zip`
3. Save it to this directory (`source_files/DATA.zip`)
4. Re-run Step A0 — it will extract automatically

### 3. Run the notebook

Open `paperB_pipeline.ipynb` and run all cells **sequentially from top to bottom**.

Expected runtime: ~3–5 minutes on a standard laptop.

---

## Pipeline structure

| Step | Script | Description |
|------|--------|-------------|
| A0 | `src/A0_download_datasets.py` | Download Dryad DATA.zip |
| B0 | `src/B0_setup_common.py` | Validate data & imports |
| E0 | `src/paperB_synchrony/icc_prep.py` | ICC + daily mortality preparation |
| E1 | `src/paperB_synchrony/existence_test.py` | H1a/H1b/H1d: existence, size, subfamily |
| E2 | `src/paperB_synchrony/cross_correlation.py` | H1c: mortality × temperature lag |
| E3 | `src/paperB_synchrony/B_figures.py` | All Paper B publication figures |
| E4 | `src/paperB_synchrony/B_tables.py` | All Paper B publication tables |
| GA | `src/paperB_synchrony/graphical_abstract.py` | Graphical abstract (optional) |

---

## Key results reproduced

| Claim | Value | Script |
|-------|-------|--------|
| Assemblage mean ICC | 0.21 ± 0.09 | `icc_prep.py` |
| H1a: ICC > 0 (Wilcoxon W) | W = 171, p = 8 × 10⁻⁶ | `existence_test.py` |
| H1b: body size → ICC (Spearman ρ) | ρ = +0.10, p = 0.69 (null) | `existence_test.py` |
| H1b: WLS β (body size) | β = 0.049, p = 0.35 (null) | `existence_test.py` |
| H1c: species with r_peak > 0 | 13 / 15 | `cross_correlation.py` |
| H1c: assemblage Wilcoxon p (one-sided) | p = 0.00015 | `cross_correlation.py` |
| H1d: subfamily Spearman ρ | ρ = −0.30, p = 0.62 (null) | `existence_test.py` |

---

## Data

Raw data available at Dryad: https://doi.org/10.5061/dryad.j0zpc86s4

*Note: `DATA.zip` and `DRYAD_DATA/` are excluded from this repository (see `.gitignore`). All generated outputs (`outputs/`) are also excluded as they are fully reproducible by running the pipeline.*

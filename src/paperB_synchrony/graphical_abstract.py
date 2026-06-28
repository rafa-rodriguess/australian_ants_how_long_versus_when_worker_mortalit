"""
graphical_abstract.py — Graphical abstract for Paper B  (v3)
=============================================================
Changes over v2:
  - Panel 1: sqrt-mass scale for bars (avoids 19:1 ratio); ant legs
             now extend downward/lateral as expected
  - Panel 2: I.septentrionalis (r=0.245 at lag 6 d, 50 obs days);
             gaussian smoothing; lag text fixed
  - Panel 3: thinner CrI bars, non-overlapping labels with bbox
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress, spearmanr
from pathlib import Path as PathLib

# ── Paths ────────────────────────────────────────────────────────────────────
_HERE   = PathLib(__file__).resolve().parent
ROOT    = _HERE.parent.parent
OUT_TAB = ROOT / "outputs" / "paperB" / "tables"
OUT_FIG = ROOT / "outputs" / "paperB" / "figures"

# ── Palette ──────────────────────────────────────────────────────────────────
BLUE   = "#4878CF"
RED    = "#D65F5F"
SAND   = "#F7F3EB"
GREY   = "#777777"
LGREY  = "#C8C8C8"
WHITE  = "#FFFFFF"
DARK   = "#222222"
GREEN  = "#2E8B57"

plt.rcParams.update({"font.family": "sans-serif"})


# ── Improved ant silhouette ───────────────────────────────────────────────────
def draw_ant(ax, cx, cy, s=1.0, color=BLUE, alpha=0.88):
    """
    Formicid: head on TOP, gaster at BOTTOM.
    Legs extend downward/lateral from thorax.
    All in axis data-space [0,1]×[0,1].
    """
    def oval(x, y, w, h, fc=color):
        ax.add_patch(mpatches.Ellipse((x, y), w, h,
                     fc=fc, ec=DARK, lw=0.45*s, alpha=alpha, zorder=5))
    def seg(x0, y0, x1, y1):
        ax.plot([x0, x1], [y0, y1], color=DARK,
                lw=0.85*s, alpha=alpha, zorder=4)

    # gaster (bottom) → petiole → thorax → head (top)
    oval(cx, cy,              0.068*s, 0.100*s)   # gaster
    oval(cx, cy + 0.080*s,   0.022*s, 0.022*s)   # petiole
    oval(cx, cy + 0.155*s,   0.054*s, 0.068*s)   # thorax
    oval(cx, cy + 0.255*s,   0.038*s, 0.042*s)   # head

    # antennae from head upward
    for sgn in (-1, 1):
        seg(cx, cy+0.275*s, cx+sgn*0.048*s, cy+0.340*s)
        seg(cx+sgn*0.048*s, cy+0.340*s,
            cx+sgn*0.078*s, cy+0.390*s)

    # 3 leg pairs from thorax, angled DOWNWARD
    offsets = [(0.045*s, 0.030*s), (0.000*s, 0.025*s), (-0.040*s, 0.020*s)]
    for (dy_attach, knee_drop) in offsets:
        for sgn in (-1, 1):
            # shoulder to knee
            kx = cx + sgn * 0.095*s
            ky = cy + 0.155*s + dy_attach - knee_drop
            seg(cx, cy+0.155*s+dy_attach, kx, ky)
            # knee to foot (downward)
            fx = kx + sgn * 0.045*s
            fy = ky - 0.055*s
            seg(kx, ky, fx, fy)


def make():
    # ── Data ─────────────────────────────────────────────────────────────────
    icc  = pd.read_csv(OUT_TAB / "E0_icc_species.csv")
    dm   = pd.read_csv(OUT_TAB / "E0_daily_mortality.csv", parse_dates=["Date"])

    SMALL = "Chelaner_cinctum"
    LARGE = "Rhytidoponera_metallica"
    row_s = icc[icc.SPEC == SMALL].iloc[0]
    row_l = icc[icc.SPEC == LARGE].iloc[0]

    mass_s = 10**row_s["logw_mass"]   # ~0.18 mg
    mass_l = 10**row_l["logw_mass"]   # ~3.46 mg

    # Panel 1 bar heights: sqrt(mass) scale → ratio √(3.46/0.18) ≈ 4.4
    bh_s = np.sqrt(mass_s)
    bh_l = np.sqrt(mass_l)
    bh_max = bh_l * 1.05

    # Panel 2: Iridomyrmex septentrionalis (r=0.245 at lag 6 d, 50 obs days)
    TS_SPEC = "Iridomyrmex_septentrionalis"
    sp_ts = (dm[dm.SPEC == TS_SPEC]
               .groupby("Date")[["daily_mortality_rate", "maxt"]]
               .mean().dropna().sort_index())

    anchor = sp_ts["maxt"].idxmax()
    sp_win = sp_ts.loc[anchor - pd.Timedelta(days=16):
                       anchor + pd.Timedelta(days=38)].copy()
    sp_win["day"] = (sp_win.index - sp_win.index[0]).days
    days_x   = sp_win["day"].values.astype(float)
    mort_raw = sp_win["daily_mortality_rate"].values
    temp_raw = sp_win["maxt"].values

    # Gaussian smoothing (sigma=1.5 gives nice curve)
    mort_sm = gaussian_filter1d(mort_raw.astype(float), sigma=1.5)

    t_pk = int(np.argmax(temp_raw))
    end  = min(t_pk + 10, len(mort_sm) - 1)
    m_pk = t_pk + int(np.argmax(mort_sm[t_pk:end + 1]))
    lag_days = int(round(days_x[m_pk] - days_x[t_pk]))

    # Panel 3: all 18 species
    rho_val, p_val = spearmanr(icc["logw_mass"], icc["icc_mean"])
    sl, ic_, *_    = linregress(icc["logw_mass"], icc["icc_mean"])

    # ── Canvas ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(17, 5.6), facecolor=SAND)
    fig.text(0.5, 0.982,
             "How long vs. When:  worker mortality synchrony in Australian ants",
             ha="center", va="top", fontsize=12, fontweight="bold", color=DARK)

    ax1 = fig.add_axes([0.030, 0.10, 0.265, 0.80], facecolor=WHITE)
    ax2 = fig.add_axes([0.378, 0.14, 0.253, 0.70], facecolor=WHITE)
    ax3 = fig.add_axes([0.717, 0.14, 0.258, 0.70], facecolor=WHITE)

    for ax in [ax1, ax2, ax3]:
        for sp in ax.spines.values():
            sp.set_linewidth(0.7); sp.set_color(LGREY)

    for xf in (0.328, 0.660):
        fig.text(xf, 0.49, "→", ha="center", va="center",
                 fontsize=24, color=LGREY)

    for ax, t in [(ax2, "The Finding"),
                  (ax3, "The Decoupling")]:
        ax.set_title(t, fontsize=10, fontweight="bold", color=DARK, pad=6)

    # =========================================================================
    # PANEL 1 — The Question
    # =========================================================================
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")

    xs, xl = 0.25, 0.73
    bw = 0.13
    bb = 0.50        # bar bottom — shifted up to leave room for ants+labels below
    bscale = 0.30

    for x, bh, fc, al, mass, lw_mass in [
        (xs, bh_s, BLUE, 0.40, mass_s, row_s["logw_mass"]),
        (xl, bh_l, BLUE, 0.85, mass_l, row_l["logw_mass"]),
    ]:
        h = bscale * bh / bh_max
        ax1.add_patch(mpatches.Rectangle(
            (x - bw, bb), 2*bw, h,
            fc=fc, alpha=al, ec=BLUE, lw=1.0, zorder=3))
        ax1.text(x, bb + h + 0.018, f"{mass:.2f} mg",
                 ha="center", va="bottom", fontsize=7.5,
                 color=BLUE, fontweight="bold")

    ax1.text(0.50, bb - 0.030,
             r"body mass  (bars: $\sqrt{\rm mass}$ scale)",
             ha="center", fontsize=6.5, color=GREY)

    # ants
    draw_ant(ax1, xs, 0.21, s=0.52, color=BLUE, alpha=0.80)
    draw_ant(ax1, xl, 0.21, s=0.88, color=BLUE, alpha=0.90)

    # species labels — below the ants
    ax1.text(xs, 0.06,
             r"$\it{Chelaner\ cinctum}$" + "\n(Myrmicinae)\n~0.18 mg",
             ha="center", fontsize=6.5, color=DARK, linespacing=1.4)
    ax1.text(xl, 0.06,
             r"$\it{Rhytidoponera\ metallica}$" + "\n(Ectatomminae)\n~3.46 mg",
             ha="center", fontsize=6.5, color=DARK, linespacing=1.4)

    ax1.text(0.50, 0.975,
             "Does larger size = more buffered\nagainst synchrony?",
             ha="center", va="top", fontsize=8.5,
             color=RED, fontweight="bold", linespacing=1.3)

    # =========================================================================
    # PANEL 2 — The Finding
    # =========================================================================
    ax2r = ax2.twinx()

    # temperature
    ax2r.fill_between(days_x, temp_raw, temp_raw.min()-1,
                      alpha=0.07, color=GREY, zorder=1)
    ax2r.plot(days_x, temp_raw, color="#AAAAAA", lw=1.8, zorder=2)
    ax2r.set_ylabel("Max temp (°C)", fontsize=7.5, color=GREY, labelpad=3)
    ax2r.tick_params(axis="y", labelsize=7, colors=GREY)
    for s in ["top", "left"]:
        ax2r.spines[s].set_visible(False)
    ax2r.spines["right"].set_color(LGREY)

    # mortality
    ax2.fill_between(days_x, mort_sm, 0, alpha=0.18, color=RED, zorder=2)
    ax2.plot(days_x, mort_sm, color=RED, lw=2.4, zorder=3)
    ax2.set_ylabel("Daily mortality rate", fontsize=7.5, color=RED, labelpad=3)
    ax2.set_xlabel("Days from first observation", fontsize=7.5, color=GREY)
    ax2.tick_params(axis="both", labelsize=7)
    ax2.tick_params(axis="y", colors=RED)
    ax2.set_ylim(-0.04, max(mort_sm) * 1.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # peak markers
    ax2r.axvline(days_x[t_pk], color=GREY, lw=0.9, ls=":", alpha=0.6)
    ax2.axvline( days_x[m_pk], color=RED,  lw=0.9, ls=":", alpha=0.6)

    # lag arrow
    y_arr = max(mort_sm) * 1.32
    ax2.annotate("",
                 xy=(days_x[m_pk], y_arr),
                 xytext=(days_x[t_pk], y_arr),
                 arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.2))
    lag_label = f"{lag_days}-day lag" if lag_days > 0 else "1–7 day lag"
    ax2.text((days_x[t_pk] + days_x[m_pk]) / 2,
             y_arr + max(mort_sm)*0.09,
             lag_label, ha="center", fontsize=8, color=DARK,
             fontweight="bold", style="italic")

    ax2.plot([], [], color=RED,      lw=2, label="Mortality rate")
    ax2.plot([], [], color="#AAAAAA", lw=2, label="Max temp (°C)")
    ax2.legend(fontsize=7, loc="upper left", framealpha=0.85,
               edgecolor=LGREY, handlelength=1.2)

    spec_label = TS_SPEC.replace("_", " ")
    ax2.text(0.99, 0.98, rf"$\it{{{spec_label}}}$",
             ha="right", va="top", fontsize=6.5, color=GREY,
             transform=ax2.transAxes)

    ax2.text(0.50, -0.24,
             "ICC = 0.21  ⟹  shared mortality pulses  (18 species)",
             ha="center", fontsize=8.5, color=BLUE, fontweight="bold",
             transform=ax2.transAxes)

    # =========================================================================
    # PANEL 3 — The Decoupling
    # =========================================================================
    # thin CrI bars (all species)
    ax3.errorbar(icc["logw_mass"], icc["icc_mean"],
                 yerr=[icc["icc_mean"] - icc["icc_lo"],
                       icc["icc_hi"]  - icc["icc_mean"]],
                 fmt="none", ecolor="#DEDEDE", elinewidth=0.7,
                 capsize=1.5, capthick=0.6, zorder=2)

    # grey dots (non-focal)
    mask = icc["SPEC"].isin([SMALL, LARGE])
    ax3.scatter(icc.loc[~mask, "logw_mass"],
                icc.loc[~mask, "icc_mean"],
                c=LGREY, s=30, edgecolors=WHITE, lw=0.5, zorder=3)

    # regression line
    xr = np.linspace(icc["logw_mass"].min()-0.15, icc["logw_mass"].max()+0.15, 80)
    ax3.plot(xr, sl*xr + ic_, color=LGREY, lw=1.4, ls="--", zorder=2)

    # focal species
    label_cfg = [
        (row_s,
         r"$\it{Chelaner\ cinctum}$"    + "\nICC = 0.40  (small)",
         (-0.10, +0.09), "bottom"),
        (row_l,
         r"$\it{Rhytidoponera\ metallica}$" + "\nICC = 0.37  (large)",
         (+0.04, -0.07), "top"),
    ]
    for row, lbl, (xo, yo), va in label_cfg:
        ax3.scatter(row["logw_mass"], row["icc_mean"],
                    c=BLUE, s=75, edgecolors=WHITE, lw=0.9, zorder=5)
        tx = row["logw_mass"] + xo
        ty = row["icc_mean"]  + yo
        ax3.annotate(lbl,
                     xy=(row["logw_mass"], row["icc_mean"]),
                     xytext=(tx, ty),
                     fontsize=6.5, color=DARK, va=va,
                     bbox=dict(boxstyle="round,pad=0.18",
                               fc=WHITE, ec=LGREY, alpha=0.85),
                     arrowprops=dict(arrowstyle="-", color=LGREY, lw=0.8),
                     zorder=6)

    ax3.set_xlabel(r"log$_{10}$ body mass (mg)", fontsize=8.5, color=GREY)
    ax3.set_ylabel("ICC  (mortality synchrony)",  fontsize=8.5, color=GREY)
    ax3.tick_params(axis="both", labelsize=7)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    ax3.text(0.97, 0.97,
             rf"Spearman $\rho$ = {rho_val:+.2f},  $p$ = {p_val:.2f}",
             transform=ax3.transAxes, fontsize=7.5, ha="right", va="top",
             color=GREY,
             bbox=dict(boxstyle="round,pad=0.25", fc=WHITE,
                       ec=LGREY, alpha=0.9))

    ax3.text(0.18, -0.20, "Body size → HOW LONG  ✓",
             ha="center", fontsize=9, color=GREEN, fontweight="bold",
             transform=ax3.transAxes)
    ax3.text(0.80, -0.20, "Body size → WHEN together  ✗",
             ha="center", fontsize=9, color=RED, fontweight="bold",
             transform=ax3.transAxes)

    # ── Save ─────────────────────────────────────────────────────────────────
    for ext in ("pdf", "png"):
        out = OUT_FIG / f"graphical_abstract.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None,
                    bbox_inches="tight", facecolor=SAND)
        print(f"Saved: {out}")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    make()

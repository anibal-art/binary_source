#!/usr/bin/env python3
"""
Intrinsic BSPL--PSPL mismatch in the exact variables (xi_E, P/tE) for one
luminous source, marginalised over isotropic orbital orientations.

Input : results/final_<commit>/xiE_ptE_maps/summary_xiE_ptE.npz
        (binary_source/scan_codes/scan_xiE_ptE.py)
Output (figures/current/):
    D_xiE_ptE_three_u0.{pdf,png}   one panel per u0 (full text width)
    D_xiE_ptE_u0_0p1.{pdf,png}     u0 = 0.1 only (same size as Fig. 2a)

Colour: median of D_BSPL-PSPL over the random orientations (viridis, same
LogNorm as Fig. 2). Crimson contours: median D = 1e-2 (solid) and 1e-3
(dashed). White curves: physical families with M1 + M2 = 3 Msun,
q_M = 0.5, rEhat = 5 AU (the family of Fig. 2), for tE = 30 d (solid) and
tE = 150 d (dashed); each curve is xi_E(P/tE) from Kepler's law.
Points on the white curves mark orbital periods (10 d ... 100 yr); on the
tE = 30 d curve they are labelled with P and the relative separation a_rel
(which depends only on P and the total mass, so it is the same on both curves).
Grey region: xi_E larger than any system with M1 + M2 <= MTOT_MAX,
tE <= TE_MAX and rEhat >= REHAT_MIN can reach (q_M -> infinity).

With --interacting, an extra single-panel figure (D_xiE_ptE_u0_0p1_interacting)
shows two families of a luminous 1 Msun giant with a dark compact companion
(white dwarf 0.6 Msun, neutron star 1.4 Msun), rEhat = 5 AU, tE = 30 d, and
marks for giant radii GIANT_RADII the period at which the giant fills its
Roche lobe (Eggleton 1983); shorter periods correspond to Roche-lobe overflow.
Open diamonds: rho = R/rEhat >= u0/2, where finite-source effects (not in the
point-source map) are important.

With --biases, a figure of the best-fitting PSPL parameter offsets over the
random orientations (PSPL_biases_one_luminous), replacing the reference-geometry
bias figures of plot_intrinsic_biases_paper.py (legacy). A PSPL fit absorbs the
almost constant orbital velocity of the luminous star during the event: the
trajectory stays straight, with another speed and direction. With
A = 2 pi xi_E tE/P (orbital speed in theta_E per tE) and v_par, v_perp the
projected unit-velocity components along and across the motion, to first order
    |Delta tE/tE| = A |v_par|,  |Delta t0/tE| = u0 A |v_perp|,  Delta u0/u0 = O(A^2),
so Delta tE/(tE A) and Delta t0/(tE u0 A) lie in [-1, 1] (uniform for isotropic
orbits). Panels: (a) median |Delta tE/tE| over orientations at u0 = U0_BIAS_MAP,
only where the median D < BIAS_D_MAX, with lines of constant A; (b) for each
orientation, the median of Delta tE/(tE A) and Delta t0/(tE u0 A) over the
first-order cells (A <= BIAS_A_MAX, P/tE >= BIAS_PTE_MIN, D < BIAS_D_MAX, all
u0), against the first-order prediction -v_par, -v_perp (projected_unit_velocity);
(c) median |Delta u0/u0| against A.

Usage:
    python binary_source/plot_codes/plot_xiE_ptE_maps.py [--summary PATH] [--biases]
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import (apply_paper_style, fig_width, heatmap, panel_label,  # noqa: E402
                         save_figure, d_norm, halo, place_contour_labels,
                         D_CMAP, D_LABEL, FS_ANNOT, LW_MAIN, LW_THIN,
                         C_BLACK, C_BLUE, C_VERMILION, C_GREEN, C_PURPLE, C_ORANGE)

REPO_ROOT = Path(__file__).resolve().parents[2]
YEAR_D = 365.25

# physical family of Fig. 2
FAMILY_MTOT, FAMILY_QM, FAMILY_REHAT = 3.0, 0.5, 5.0
FAMILY_TE = (30.0, 150.0)

# limits for the reachable region (hatched outside)
# MTOT_MAX = 100 Msun (was 20): Figure 2 shows a 60 Msun black-hole companion.
MTOT_MAX, TE_MAX, REHAT_MIN = 100.0, 300.0, 1.0

PERIOD_MARKS = ((10.0, r"10\,d"), (100.0, r"100\,d"), (YEAR_D, r"1\,yr"),
                (10 * YEAR_D, r"10\,yr"), (100 * YEAR_D, r"100\,yr"))

# interacting-binary overlay: a 1 Msun giant (the luminous source) with a dark
# compact companion. Roche-lobe filling from Eggleton (1983).
GIANT_M1 = 1.0
GIANT_FAMILIES = (                          # label, companion mass, colour, linestyle
    (r"giant $+$ white dwarf ($0.6\,M_\odot$)", 0.6, "#E69F00", "-"),
    (r"giant $+$ neutron star ($1.4\,M_\odot$)", 1.4, "#CC79A7", "-"),
)
GIANT_RADII = (10.0, 30.0, 100.0)           # R_sun
RSUN_AU = 1.0 / 215.032

D_LEVELS = (1e-3, 1e-2)
U0_SINGLE = 0.1

# PSPL bias figure (--biases)
U0_BIAS_MAP = 0.3
BIAS_D_MAX = 1e-2          # biases only where the PSPL fit is acceptable
BIAS_A_MAX = 0.1           # first-order (constant-velocity) regime
BIAS_PTE_MIN = 10.0
BIAS_CMAP = "magma"
A_LINES = (1e-3, 1e-2, 1e-1)
VORB_LABEL_PTE = 30.0    # all v_orb labels in Fig. 3a at the same P/tE, above their lines
OFFSET_FLOOR = 1e-3        # |tangent - barycentre| below this: fraction f not computed
OFFSET_PTE_TANGENT = 30.0  # panel (c): fits compared with the tangent line for P/tE >= this
OFFSET_PTE_REPORT = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

PANEL_W = fig_width(0.48)          # same printed size as Fig. 2a
PANEL_H = 2.75
AX_RECT = [0.175, 0.135, 0.785, 0.640]
CAX_RECT = [0.175, 0.845, 0.785, 0.028]


def log_edges(x):
    lx = np.log10(np.asarray(x, float))
    mid = 0.5 * (lx[1:] + lx[:-1])
    return 10 ** np.concatenate([[lx[0] - (mid[0] - lx[0])], mid,
                                 [lx[-1] + (lx[-1] - mid[-1])]])


def xi_family(pte, tE, mtot=FAMILY_MTOT, qM=FAMILY_QM, rehat=FAMILY_REHAT):
    a_au = (mtot * (pte * tE / YEAR_D) ** 2) ** (1.0 / 3.0)
    return qM / (1.0 + qM) * a_au / rehat


def a_rel_au(P_days, mtot):
    return (mtot * (P_days / YEAR_D) ** 2) ** (1.0 / 3.0)


def roche_fraction(q):
    """Eggleton (1983): R_L / a for a donor with mass ratio q = M_donor / M_other."""
    return 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log(1.0 + q ** (1 / 3)))


def fmt_au(a):
    return rf"{a:.2g}\,AU" if a < 10 else rf"{a:.0f}\,AU"


def xi_reachable_max(pte):
    return (MTOT_MAX * (pte * TE_MAX / YEAR_D) ** 2) ** (1.0 / 3.0) / REHAT_MIN


def find_summary():
    files = sorted(glob.glob(str(REPO_ROOT / "results" / "*" / "xiE_ptE_maps"
                                 / "summary_xiE_ptE.npz")), key=os.path.getmtime)
    if not files:
        raise SystemExit("no summary_xiE_ptE.npz found; pass --summary")
    return files[-1]


def top_colorbar(fig, cax, mappable, label):
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(which="both", direction="in", pad=1.5)
    cbar.set_label(label, labelpad=3)
    cbar.ax.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
    return cbar


def right_colorbar(fig, cax, mappable, label):
    cbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
    cbar.ax.tick_params(which="both", direction="in", pad=1.5)
    cbar.set_label(label, labelpad=3)
    cbar.ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    return cbar


def label_on_curve(ax, x, y, x_at, text, color, dy_pts=1.5, above=True, dark=False,
                   fontsize=None):
    """Text aligned with a log-log curve at abscissa x_at (as in Fig. 2)."""
    import matplotlib.transforms as mtransforms
    good = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[good], np.asarray(y)[good]
    i = int(np.argmin(np.abs(np.log10(x) - np.log10(x_at))))
    j, k = min(i + 3, len(x) - 1), max(i - 3, 0)
    p1, p2 = ax.transData.transform((x[k], y[k])), ax.transData.transform((x[j], y[j]))
    angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    off = mtransforms.offset_copy(ax.transData, fig=ax.figure, x=0.0,
                                  y=(dy_pts if above else -dy_pts), units="points")
    return ax.text(x[i], y[i], text, color=color,
                   fontsize=FS_ANNOT if fontsize is None else fontsize, rotation=angle,
                   rotation_mode="anchor", ha="center", va="bottom" if above else "top",
                   transform=off, zorder=30,
                   path_effects=halo(1.8, "black" if dark else "white"))


def contour_xy(cs):
    segs = [s for s in cs.allsegs[0] if len(s) > 1]
    seg = max(segs, key=len)
    return seg[:, 0], seg[:, 1]


def family_legend(ax, y0=0.84):
    """System of the white curves, with line styles for the two tE values."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="white", lw=LW_MAIN, ls=ls) for ls in ("-", "--")]
    labels = [rf"$t_E={tE:.0f}$\,d" for tE in FAMILY_TE]
    leg = ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, y0 + 0.02),
                    fontsize=FS_ANNOT - 1.5, labelcolor="white", handlelength=1.6,
                    borderaxespad=0.3)
    leg.set_zorder(30)


def draw_D_contours(ax, xi, pte, Dmed, label=True, color="crimson"):
    """Crimson D_BSPL-PSPL contours at D_LEVELS (dashed, solid); returns the contour sets."""
    X, Y = np.meshgrid(xi, pte, indexing="ij")
    logD = np.log10(np.where(np.isfinite(Dmed), Dmed, np.nan))
    cs = []
    for lev, ls in zip(D_LEVELS, ("--", "-")):
        c = ax.contour(X, Y, logD, levels=[np.log10(lev)], colors=color,
                       linewidths=LW_MAIN, linestyles=ls, zorder=10)
        cs.append(c)
    if label:
        for c, txt in zip(cs, (r"$10^{-3}$", r"$10^{-2}$")):
            cx, cy = contour_xy(c)
            label_on_curve(ax, cx, cy, 2.2, txt, color, above=True)
    return cs


def draw_unreachable(ax, xi, pte):
    """Grey region beyond xi_reachable_max; returns the P/tE samples of its edge."""
    p_line = np.logspace(np.log10(pte[0]) - 0.1, np.log10(pte[-1]) + 0.1, 400)
    xmax = xi_reachable_max(p_line)
    ax.fill_betweenx(p_line, xmax, xi[-1] * 10, facecolor="0.82", edgecolor="none",
                     zorder=12)
    ax.plot(xmax, p_line, color="0.45", lw=LW_THIN, zorder=12)
    return p_line


def draw_map(ax, xi, pte, Dmed, label_family=False, label_contours=True,
             period_labels="full", label_unreachable=True, show_families=True,
             max_label_P=np.inf, return_contours=False):
    pcm = heatmap(ax, log_edges(xi), log_edges(pte), np.ma.masked_invalid(Dmed).T,
                  norm=d_norm(), cmap=D_CMAP)
    cs = draw_D_contours(ax, xi, pte, Dmed, label=label_contours)

    # unreachable region
    p_line = draw_unreachable(ax, xi, pte)
    if label_unreachable:
        ax.text(0.97, 0.03, "not\nreachable", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=FS_ANNOT - 1.5, color="0.25", zorder=13,
                linespacing=0.9)

    # physical families
    for tE, ls in (zip(FAMILY_TE, ("-", "--")) if show_families else ()):
        ax.plot(xi_family(p_line, tE), p_line, color="white", lw=LW_MAIN, ls=ls, zorder=15)
    if label_family and show_families:
        family_legend(ax)
    for k_te, tE in enumerate(FAMILY_TE if show_families else ()):
        for P, ptxt in PERIOD_MARKS:
            pt = P / tE
            if not (pte[0] <= pt <= pte[-1]):
                continue
            x = xi_family(pt, tE)
            ax.plot(x, pt, "o", ms=3.2, mfc="white", mec="black", mew=0.5, zorder=16)
            if k_te == 0 and period_labels and P <= max_label_P:
                txt = ptxt if period_labels == "period" else \
                    ptxt + ", " + fmt_au(a_rel_au(P, FAMILY_MTOT))
                ax.text(x / 1.35, pt, txt, ha="right", va="center", color="white",
                        fontsize=FS_ANNOT - 1.5, zorder=30, path_effects=halo(1.5, "black"))

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(log_edges(xi)[0], log_edges(xi)[-1])
    ax.set_ylim(log_edges(pte)[0], log_edges(pte)[-1])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=12))
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="both", direction="in", top=True, right=True)
    return (pcm, cs) if return_contours else pcm


def label_contours_avoiding(ax, cs, avoid_lines=(), box=(0.10, 0.90, 0.10, 0.85)):
    """
    Inline labels 1e-3 and 1e-2 on the crimson contours returned by draw_map
    (return_contours=True), placed with paper_style.place_contour_labels inside
    `box` (axes fraction) and as far as possible from `avoid_lines` (data
    coordinates), so that they are neither clipped nor drawn over other curves.
    """
    fmts = [{c.levels[0]: txt} for c, txt in zip(cs, (r"$10^{-3}$", r"$10^{-2}$"))]
    return place_contour_labels(ax, cs, fmts, avoid_lines=avoid_lines, box=box,
                                label_halo=[halo(1.8, "white")] * len(cs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", default=os.path.join(os.path.expanduser("~"),
                                                  "binary_source", "figures", "current"))
    ap.add_argument("--no-usetex", action="store_true")
    ap.add_argument("--interacting", action="store_true",
                    help="also draw the u0=0.1 figure with a giant-donor family")
    ap.add_argument("--biases", action="store_true",
                    help="also draw the PSPL parameter-offset figure over orientations")
    ap.add_argument("--roman", default=None, metavar="CSV",
                    help="with --biases: Roman D_det table (roman_sec6_power.py --ddet) for panel (a)")
    ap.add_argument("--roman-f146", type=float, default=21.0)
    ap.add_argument("--roman-g", type=float, default=0.0)
    ap.add_argument("--terms-pairs", nargs="+", default=None, metavar="SUMMARY",
                    help="two-luminous summaries: draw the expansion-terms maps and exit")
    ap.add_argument("--terms-u0", type=float, default=0.3)
    ap.add_argument("--terms-marks", nargs="+", default=(), metavar="XI:PTE",
                    help="numbered marks (xi_rel:P/tE) on the panel of --terms-marks-q")
    ap.add_argument("--terms-marks-q", type=float, nargs=2, default=None,
                    metavar=("QM", "QF"))
    ap.add_argument("--frontier-figure", nargs="+", default=None, metavar="SUMMARY",
                    help="figure of P*(xi_rel) from D_orb = D_static_pair, panels per u0")
    ap.add_argument("--frontier-u0", type=float, nargs="+", default=[0.01, 0.3, 1.0],
                    help="panels of --frontier-figure")
    ap.add_argument("--frontier-clean", action="store_true",
                    help="--frontier-figure: cut at xi_rel <= u0, no markers, no guide")
    ap.add_argument("--frontier-name", default="frontier_pstar_xirel",
                    help="output stem of --frontier-figure")
    ap.add_argument("--frontier-diagnostic", default=None, metavar="SUMMARY",
                    help="D_orb(P) and D_static_pair(P) at a few xi_rel (one pair, --terms-u0)")
    ap.add_argument("--static-pair-frontier", nargs="+", default=None, metavar="SUMMARY",
                    help="P* from D_orb = D_static_pair (summaries run with --static-pair)")
    ap.add_argument("--crossover-compare", nargs="+", default=None, metavar="SUMMARY",
                    help="P*(xi_rel) for several summaries of one pair (first = reference)")
    ap.add_argument("--terms-expansion", action="store_true",
                    help="overlay the expansion boundary and its validity limit")
    ap.add_argument("--terms-eps", type=float, default=TERMS_EPS,
                    help="tolerance on |R3/T2| ~ |1-2 eta| xi_rel/u0 for the validity region")
    ap.add_argument("--terms-dthr", type=float, default=0.0,
                    help="lighter shade for D below this value; 0 = none "
                         f"(Roman D_det at u0 = 0.3: {TERMS_D_THRESHOLD:g})")
    args = ap.parse_args()
    if args.frontier_figure or args.frontier_diagnostic:
        apply_paper_style(usetex=not args.no_usetex)
        if args.frontier_figure:
            print("saved:", *frontier_figure(args.frontier_figure, args.out,
                                             u0_values=args.frontier_u0,
                                             clean=args.frontier_clean,
                                             name=args.frontier_name))
        if args.frontier_diagnostic:
            print("saved:", *frontier_diagnostic(args.frontier_diagnostic, args.out,
                                                 u0=args.terms_u0))
        return
    if args.static_pair_frontier:
        for path in args.static_pair_frontier:
            static_pair_frontier(path, u0=args.terms_u0)
        return
    if args.crossover_compare:
        crossover_compare(args.crossover_compare, u0=args.terms_u0)
        return
    apply_paper_style(usetex=not args.no_usetex)
    if args.terms_pairs:
        if not args.summary:
            raise SystemExit("--terms-pairs needs --summary (the dark-companion map)")
        marks = [tuple(float(v) for v in m.split(":")) for m in args.terms_marks]
        print("saved:", *terms_figure(args.summary, args.terms_pairs, args.terms_u0, args.out,
                                       d_threshold=args.terms_dthr, eps=args.terms_eps,
                                       show_expansion=args.terms_expansion,
                                       marks=marks,
                                       marks_q=args.terms_marks_q))
        return

    path = args.summary or find_summary()
    S = np.load(path, allow_pickle=False)
    u0s, xi, pte = S["u0"], S["xi_E"], S["P_over_tE"]
    # D_p16_p50_p84 is (percentile, u0, xi, P/tE): np.nanpercentile puts the percentile axis first
    Dmed = S["D_p16_p50_p84"][1]                       # median: (u0, xi, P/tE)
    print("summary:", path, "| commit", S["code_commit"], "dirty", bool(S["code_dirty"]),
          "| random orientations:", int(S["n_random_geometries"]))

    # ---------------- three panels ----------------
    fig = plt.figure(figsize=(fig_width(1.0), 2.85))
    left, right, gap, bottom, top = 0.085, 0.985, 0.025, 0.145, 0.735
    w = (right - left - 2 * gap) / 3
    axes = [fig.add_axes([left + k * (w + gap), bottom, w, top - bottom]) for k in range(3)]
    cax = fig.add_axes([left, 0.815, right - left, 0.025])
    for k, (ax, u0) in enumerate(zip(axes, u0s)):
        pcm = draw_map(ax, xi, pte, Dmed[k], label_family=(k == 0), label_contours=True,
                       period_labels=("period" if k == 0 else None), label_unreachable=False,
                       max_label_P=20 * YEAR_D)
        ax.set_xlabel(r"$\xi_E$")
        if k == 0:
            ax.set_ylabel(r"$P/t_E$")
        else:
            ax.set_yticklabels([])
        panel_label(ax, "abc"[k], color="white")
        ax.text(0.19, 0.95, rf"$u_0={u0:g}$", transform=ax.transAxes, ha="left", va="top",
                color="white", fontsize=FS_ANNOT, zorder=30)
    top_colorbar(fig, cax, pcm, D_LABEL)
    out3 = save_figure(fig, os.path.join(args.out, "D_xiE_ptE_three_u0"))
    plt.close(fig)

    # ---------------- single u0 ----------------
    k = int(np.argmin(np.abs(np.log(u0s / U0_SINGLE))))
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_axes(AX_RECT)
    cax = fig.add_axes(CAX_RECT)
    out1 = single_panel(xi, pte, Dmed[k], u0s[k], args.out, interacting=False)
    outs = [*out3, *out1]
    if args.interacting:
        outs += single_panel(xi, pte, Dmed[k], u0s[k], args.out, interacting=True)
    if args.biases:
        outs += bias_figure(S, args.out, args.roman, args.roman_f146, args.roman_g)
    print("saved:", *outs)


# Expansion of a luminous pair about its light centroid (Section 5):
#   A = A(u_ph) + 1/2 eta(1-eta) xi^T H xi + O(xi^3).
# Term 1 is the dark-companion curve with xi_E = |B - eta| xi_rel, so its map is the
# dark map read at that amplitude, geometry by geometry (same seed, same 24 random
# orientations). R = D_term1 / D_pair is the fraction of D explained by the motion
# of the light centroid (xallarap); R << 1 means the separation term dominates.
TERMS_R_NORM = (1.0e-3, 2.0)
# Both boundaries mark equal contributions: if the two residuals add in quadrature,
# D^2 ~ D_1^2 + D_2^2, then D_1 = D_2 means D_term1 / D = 1/sqrt(2) and D / D_static = sqrt(2).
TERMS_R_LEVEL = 1.0 / np.sqrt(2.0)
TERMS_FLOOR_LEVEL = np.sqrt(2.0)
# Validity of the expansion about the light centroid. The first neglected term is
#   R3 = 1/6 eta(1-eta)(1-2 eta) xi^3 d^3A/ds^3,  and near the peak (A ~ 1/u)
#   |R3| / |T2| ~ |1 - 2 eta| xi_rel / u0.
# The expansion is used where this is <= TERMS_EPS; for eta = 1/2 the third order
# vanishes and the estimate becomes (xi_rel/u0)^2 <= TERMS_EPS. The series converges
# only for (1 - eta) xi_rel < u0 (the farther star closer to the centroid than the lens).
TERMS_EPS = 0.2


# Transition period between the two regimes, from the crossing of their asymptotes.
# For each xi_rel the median D(P/tE) is fitted, in log-log, by a power law where the
# orbital motion clearly dominates (P/tE >= TERMS_ASYM_PMIN and D > TERMS_ASYM_K
# D_static) and by the constant D_static (largest P/tE of the grid) at long periods;
# P* is where the two lines cross.
TERMS_ASYM_PMIN = 1.0
TERMS_ASYM_K = 4.0
TERMS_ASYM_MINPTS = 3


def crossover_period(pte, Dmed, k=TERMS_ASYM_K, pmin=TERMS_ASYM_PMIN):
    """
    P*/tE and the fitted logarithmic slope n of the orbital asymptote, for each row of
    Dmed (xi_rel, P/tE). NaN where fewer than TERMS_ASYM_MINPTS points qualify or the
    fitted slope is not negative.
    """
    lp = np.log10(pte)
    pstar = np.full(Dmed.shape[0], np.nan)
    slope = np.full(Dmed.shape[0], np.nan)
    for i, d in enumerate(Dmed):
        dst = d[-1]
        if not (np.isfinite(dst) and dst > 0):
            continue
        m = (pte >= pmin) & np.isfinite(d) & (d > k * dst)
        if m.sum() < TERMS_ASYM_MINPTS:
            continue
        n, a = np.polyfit(lp[m], np.log10(d[m]), 1)
        if n >= 0:
            continue
        slope[i] = n
        pstar[i] = 10.0 ** ((np.log10(dst) - a) / n)
    return pstar, slope


def crossover_compare(paths, u0=0.3):
    """P*(xi_rel) for several summaries of the same pair and grid; ratios to the first."""
    ref = None
    for path in paths:
        S = np.load(path, allow_pickle=False)
        k = int(np.argmin(np.abs(np.log(S["u0"] / u0))))
        xs = S["xi_rel"] if "xi_rel" in S.files else S["xi_E"]
        Dmed = np.nanmedian(S["D_all"][k][:, 1:], axis=1)
        pstar, slope = crossover_period(S["P_over_tE"], Dmed)
        if ref is None:
            ref = (xs, pstar)
            print("xi_rel :", " ".join(f"{x:8.3g}" for x in xs))
        assert np.allclose(xs, ref[0]), f"xi grid differs: {path}"
        print(f"P*/tE  :", " ".join(f"{p:8.3g}" for p in pstar), f"| n median "
              f"{np.nanmedian(slope):.2f} | {path}")
        if ref[1] is not pstar:
            r = pstar / ref[1]
            print(f"ratio  :", " ".join(f"{v:8.3f}" for v in r),
                  f"| median {np.nanmedian(r):.3f}, range [{np.nanmin(r):.3f}, "
                  f"{np.nanmax(r):.3f}]")


def static_pair_pstar(S, k):
    """
    P*/tE where D_orb = D_static_pair (first downward crossing of their ratio, log-log
    interpolation in P) for each xi row and orientation of summary S at u0 index k.
    Returns xi grid, P* (xi, geometry), D_orb and D_static_pair (xi, geometry, P).
    """
    xs = S["xi_rel"] if "xi_rel" in S.files else S["xi_E"]
    pte = S["P_over_tE"]
    Do, Ds = S["D_orb_all"][k], S["D_static_pair_all"][k]       # (xi, geo, P)
    lp = np.log10(pte)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log10(Do / Ds)
    pst = np.full(Do.shape[:2], np.nan)
    for i in range(Do.shape[0]):
        for g in range(Do.shape[1]):
            r = lr[i, g]
            j = np.where((r[:-1] > 0) & (r[1:] <= 0) & np.isfinite(r[:-1])
                         & np.isfinite(r[1:]))[0]
            if len(j):
                j = j[0]
                pst[i, g] = 10.0 ** (lp[j] + (lp[j + 1] - lp[j]) * r[j] / (r[j] - r[j + 1]))
    return xs, pst, Do, Ds


def static_pair_frontier(path, u0=0.3):
    """Prints P*(xi_rel) from D_orb = D_static_pair next to the asymptote crossing."""
    S = np.load(path, allow_pickle=False)
    k = int(np.argmin(np.abs(np.log(S["u0"] / u0))))
    xs, pst, Do, Ds = static_pair_pstar(S, k)
    pte = S["P_over_tE"]
    p_med = np.nanmedian(pst[:, 1:], axis=1)
    p16, p84 = np.nanpercentile(pst[:, 1:], [16, 84], axis=1)
    p_asym, _ = crossover_period(pte, np.nanmedian(S["D_all"][k][:, 1:], axis=1))
    print("xi_rel        :", " ".join(f"{x:8.3g}" for x in xs))
    print("P*(Dorb=Dst)  :", " ".join(f"{p:8.3g}" for p in p_med))
    print("  16-84%      :", " ".join(f"{a:.2g}-{b:.2g}".rjust(8) for a, b in zip(p16, p84)))
    print("P*(asymptotes):", " ".join(f"{p:8.3g}" for p in p_asym), f"| {path}")
    print("D_orb/D_static at the largest P/tE (median):",
          " ".join(f"{v:.2g}" for v in np.nanmedian((Do / Ds)[:, 1:, -1], axis=1)))
    return xs, p_med


FRONTIER_SLOPE = -0.5        # guide: orbital part ~ xi_rel, static part ~ xi_rel^2


def frontier_figure(paths, outdir, u0_values=(0.01, 0.3, 1.0), clean=False,
                    name="frontier_pstar_xirel"):
    """
    P*/tE (D_orb = D_static_pair) against xi_rel: one panel per u0, one curve per pair
    (median over random orientations, 16-84% band), with a xi^-1/2 guide.
    clean=True: curves and bands cut at xi_rel <= u0, no markers, no guide; Okabe-Ito
    colours, dashed for B = eta with one grey band (envelope of their 16-84%), legend
    above the panels.
    """
    data = []
    for path in paths:
        S = np.load(path, allow_pickle=False)
        data.append((S, float(S["q_mass_used"]), float(S["q_flux_used"])))
    u0s = [u for u in u0_values
           if any(np.min(np.abs(S["u0"] - u)) < 1e-9 for S, _, _ in data)]
    n = len(u0s)
    fig, axes = plt.subplots(1, n, figsize=(fig_width(min(1.0, 0.4 * n)), 2.7),
                             sharey=True, squeeze=False)
    cols = ((C_VERMILION, C_BLUE, C_GREEN, C_PURPLE, C_ORANGE)[:len(data)] if clean
            else plt.cm.viridis(np.linspace(0.05, 0.85, len(data))))
    assert len(cols) == len(data), "more pairs than colours"
    for c, u0 in enumerate(u0s):
        ax = axes[0, c]
        eq_band = None                       # (xs, lo, hi) over the B = eta pairs
        for (S, qm, qf), col in zip(data, cols):
            k = int(np.argmin(np.abs(S["u0"] - u0)))
            xs, pst, _, _ = static_pair_pstar(S, k)
            med = np.nanmedian(pst[:, 1:], axis=1)
            p16, p84 = np.nanpercentile(pst[:, 1:], [16, 84], axis=1)
            B, eta = qm / (1 + qm), qf / (1 + qf)
            keep = xs <= u0 * (1 + 1e-9) if clean else np.ones(len(xs), bool)
            equal = clean and abs(B - eta) < 1e-9
            if equal:
                if eq_band is None:
                    eq_band = (xs[keep], p16[keep], p84[keep])
                else:
                    assert np.allclose(eq_band[0], xs[keep]), "B = eta pairs on different xi"
                    eq_band = (eq_band[0], np.fmin(eq_band[1], p16[keep]),
                               np.fmax(eq_band[2], p84[keep]))
            else:
                ax.fill_between(xs[keep], p16[keep], p84[keep], color=col, alpha=0.2, lw=0)
            fmt = ("--" if equal else "-") if clean else "o-"
            ax.plot(xs[keep], med[keep], fmt, color=col, ms=2.5,
                    lw=LW_MAIN, label=rf"$({qm:g},{qf:g})$")
            print(f"u0={u0:g} (q_M,q_f)=({qm:g},{qf:g}) |B-eta|={abs(B - eta):.3f} "
                  f"eta(1-eta)={eta * (1 - eta):.3f} P*:",
                  " ".join(f"{p:.3g}" for p in med))
        if eq_band is not None:
            ax.fill_between(*eq_band, color="0.5", alpha=0.2, lw=0)
        xg = np.array([1.5e-3, 3e-2])
        if not clean:
            ax.plot(xg, 60.0 * (xg / xg[0]) ** FRONTIER_SLOPE, color="0.4", lw=LW_THIN,
                    ls="--")
        if not clean:
            ax.text(xg[-1], 60.0 * (xg[-1] / xg[0]) ** FRONTIER_SLOPE,
                    r"$\propto\xi_{\rm rel}^{-1/2}$", fontsize=FS_ANNOT - 2, color="0.3",
                    ha="left", va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$\xi_{\rm rel}$")
        ax.set_title(rf"$u_0={u0:g}$", fontsize=FS_ANNOT)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        if c == 0:
            ax.set_ylabel(r"$P_*/t_E$")
    if clean:
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, [r"$(q_M,q_f)=$" + l[0]] + l[1:], loc="upper center",
                   ncol=len(h), fontsize=FS_ANNOT - 2, frameon=False,
                   bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.90))
    else:
        axes[0, -1].legend(title=r"$(q_M,q_f)$", fontsize=FS_ANNOT - 2,
                           title_fontsize=FS_ANNOT - 2, frameon=False, loc="upper right")
        fig.tight_layout()
    out = save_figure(fig, os.path.join(outdir, name))
    plt.close(fig)
    return out


def frontier_diagnostic(path, outdir, u0=0.3, xi_show=(0.002, 0.01, 0.06, 0.3)):
    """
    Median D_orb(P/tE) and D_static_pair(P/tE) at a few xi_rel for one pair, and the
    crossing P* that separates the orbital and static regimes.
    """
    S = np.load(path, allow_pickle=False)
    k = int(np.argmin(np.abs(np.log(S["u0"] / u0))))
    xs, pst, Do, Ds = static_pair_pstar(S, k)
    pte = S["P_over_tE"]
    qm, qf = float(S["q_mass_used"]), float(S["q_flux_used"])
    fig, ax = plt.subplots(figsize=(fig_width(0.5), 2.7))
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(xi_show)))
    for x, col in zip(xi_show, cols):
        i = int(np.argmin(np.abs(np.log(xs / x))))
        do = np.nanmedian(Do[i, 1:], axis=0)
        ds = np.nanmedian(Ds[i, 1:], axis=0)
        ax.plot(pte, do, color=col, lw=LW_MAIN, label=rf"$\xi_{{\rm rel}}={xs[i]:.2g}$")
        ax.plot(pte, ds, color=col, lw=LW_MAIN, ls="--")
        p = np.nanmedian(pst[i, 1:])
        if np.isfinite(p):
            ax.plot(p, np.interp(np.log10(p), np.log10(pte), ds), "o", ms=4,
                    mfc="white", mec=col, mew=0.8, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$P/t_E$")
    ax.set_ylabel(r"$\mathcal{D}$")
    ax.set_title(rf"$(q_M,q_f)=({qm:g},{qf:g})$, $u_0={S['u0'][k]:g}$",
                 fontsize=FS_ANNOT - 1)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    h, l = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color="0.3", lw=LW_MAIN),
          plt.Line2D([], [], color="0.3", lw=LW_MAIN, ls="--")]
    l += [r"$\mathcal{D}_{\rm orb}$", r"$\mathcal{D}_{\rm static}$"]
    ax.legend(h, l, fontsize=FS_ANNOT - 2.5, frameon=False, loc="lower left")
    fig.tight_layout()
    stem = os.path.join(outdir, f"frontier_diagnostic_qM{qm:g}_qf{qf:g}_u0_{S['u0'][k]:g}"
                        .replace(".", "p"))
    out = save_figure(fig, stem)
    plt.close(fig)
    return out


def crossover_diagnostic(rows, outdir, xi_show=(0.003, 0.01, 0.03, 0.1)):
    """D(P/tE) at a few xi_rel per pair, with the two asymptotes and their crossing."""
    n = len(rows)
    fig, axes = plt.subplots(1, n, figsize=(fig_width(1.0), 2.6), sharey=False,
                             squeeze=False)
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(xi_show)))
    for r, (qm, qf, B, eta, u0k, xs, pte, R, F, Dmed) in enumerate(rows):
        ax = axes[0, r]
        pstar, slope = crossover_period(pte, Dmed)
        for x, col in zip(xi_show, cols):
            i = int(np.argmin(np.abs(np.log(xs / x))))
            d = Dmed[i]
            ax.plot(pte, d, color=col, lw=LW_MAIN, label=rf"$\xi_{{\rm rel}}={xs[i]:.2g}$")
            ax.axhline(d[-1], color=col, lw=LW_THIN, ls=":")
            if np.isfinite(pstar[i]):
                m = (pte >= TERMS_ASYM_PMIN) & (d > TERMS_ASYM_K * d[-1])
                n_, a_ = np.polyfit(np.log10(pte[m]), np.log10(d[m]), 1)
                pp = np.logspace(np.log10(TERMS_ASYM_PMIN), np.log10(pstar[i]) + 0.3, 50)
                ax.plot(pp, 10.0 ** (a_ + n_ * np.log10(pp)), color=col, lw=LW_THIN,
                        ls="--")
                ax.plot(pstar[i], d[-1], "o", ms=4, mfc="white", mec=col, mew=0.8,
                        zorder=5)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$P/t_E$")
        if r == 0:
            ax.set_ylabel(r"$\mathcal{D}$")
        ax.set_title(rf"$(q_M,q_f)=({qm:g},{qf:g})$, $u_0={u0k:g}$", fontsize=FS_ANNOT - 1)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.legend(fontsize=FS_ANNOT - 2.5, frameon=False, loc="lower left")
    fig.tight_layout()
    stem = os.path.join(outdir, f"D_terms_crossover_u0_{rows[0][4]:g}".replace(".", "p"))
    out = save_figure(fig, stem)
    plt.close(fig)
    return out


def expansion_xi_max(u0, eta, eps=TERMS_EPS):
    """Largest xi_rel at which the estimated |R3/T2| (or |R4/T2| at eta = 1/2) is <= eps."""
    a = abs(1.0 - 2.0 * eta)
    x = eps * u0 / a if a > 1.0e-3 else np.sqrt(eps) * u0
    return min(x, u0 / (1.0 - eta))
TERMS_D_THRESHOLD = 6.0e-4          # Roman D_det: u0 = 0.3, F146 = 21, no blending, tE = 30


def term1_from_dark(Ddark, xiE_grid, xi_eff):
    """
    D of term 1 at amplitudes xi_eff, interpolated in log D - log xi_E along axis 1 of
    Ddark (u0, xi_E, geometry, P/tE). Below the grid, D is continued as D ~ xi_E
    (first order in the amplitude); above it, NaN.
    """
    lx = np.log10(xiE_grid)
    out = np.full(Ddark.shape[:1] + (len(xi_eff),) + Ddark.shape[2:], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lD = np.log10(Ddark)
    for j, x in enumerate(np.log10(xi_eff)):
        if x > lx[-1]:
            continue
        if x < lx[0]:
            out[:, j] = Ddark[:, 0] * 10.0 ** (x - lx[0])
            continue
        i = min(int(np.searchsorted(lx, x)) - 1, len(lx) - 2)
        i = max(i, 0)
        w = (x - lx[i]) / (lx[i + 1] - lx[i])
        out[:, j] = 10.0 ** ((1.0 - w) * lD[:, i] + w * lD[:, i + 1])
    return out


def terms_figure(dark_path, pair_paths, u0, outdir, d_threshold=TERMS_D_THRESHOLD,
                 eps=TERMS_EPS, show_expansion=False,
                 marks=(), marks_q=None):
    """
    One panel per luminous pair, at the u0 of the grid closest to `u0`. Fill: the
    median over orientations of D_pair / D_static, with D_static the same pair with
    a frozen orbit (the largest P/tE of the grid, same xi_rel and orientation):
    > TERMS_FLOOR_LEVEL, orbital motion dominates; otherwise the static binary does.
    Dashed: R = median(D_term1 / D_pair) = TERMS_R_LEVEL, the boundary given by the
    expansion about the light centroid, drawn only where the expansion holds
    (xi_rel <= expansion_xi_max(u0, eta, eps), solid line). With d_threshold > 0 the
    cells with D < d_threshold are drawn in a lighter shade.
    """
    Sd = np.load(dark_path, allow_pickle=False)
    assert "xi_E" in Sd.files, f"{dark_path} is not a dark-companion summary"
    rows = []
    for path in pair_paths:
        Sp = np.load(path, allow_pickle=False)
        assert "xi_rel" in Sp.files, f"{path} is not a two-luminous-source summary"
        for key in ("P_over_tE", "geometries", "u0"):
            assert np.allclose(Sp[key], Sd[key]), f"{key} differs: {path} vs {dark_path}"
        qm, qf = float(Sp["q_mass_used"]), float(Sp["q_flux_used"])
        B, eta = qm / (1 + qm), qf / (1 + qf)
        k = int(np.argmin(np.abs(np.log(Sp["u0"] / u0))))
        xs, pte = Sp["xi_rel"], Sp["P_over_tE"]
        Dp = Sp["D_all"][k:k + 1]                               # (1, xi, geo, P)
        if abs(B - eta) > 1.0e-9:
            D1 = term1_from_dark(Sd["D_all"][k:k + 1], Sd["xi_E"], abs(B - eta) * xs)
        else:
            D1 = np.zeros_like(Dp)                              # B = eta: no term 1
        rnd = slice(1, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            R = np.nanmedian((D1 / Dp)[0, :, rnd], axis=1)       # (xi, P)
            Dst = Dp[0, :, :, -1:]                               # frozen orbit
            F = np.nanmedian((Dp[0] / Dst)[:, rnd], axis=1)
        Dmed = np.nanmedian(Dp[0, :, rnd], axis=1)
        rows.append((qm, qf, B, eta, float(Sp["u0"][k]), xs, pte, R, F, Dmed))
        print(f"(q_M, q_f) = ({qm:g}, {qf:g}): B={B:.3f} eta={eta:.3f} "
              f"|B-eta|={abs(B - eta):.3f} eta(1-eta)={eta * (1 - eta):.3f} u0={Sp['u0'][k]:g} "
              f"| median R over map {np.nanmedian(R):.3g} | {path}")

    from matplotlib.colors import ListedColormap, BoundaryNorm, to_rgb
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    def light(c, f=0.35):
        return tuple(f * np.array(to_rgb(c)) + (1.0 - f))

    shade = d_threshold > 0
    colors = (C_BLUE, light(C_BLUE), C_VERMILION, light(C_VERMILION))
    cmap, norm = ListedColormap(colors), BoundaryNorm(np.arange(-0.5, 4.0, 1.0), 4)
    n = len(rows)
    width = fig_width(1.0)
    height = (1.00 if shade else 0.85) + width / n
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(1, n, left=0.085, right=0.985, bottom=0.42 / height,
                          top=1.0 - (0.82 if shade else 0.62) / height, wspace=0.08)
    for r, (qm, qf, B, eta, u0k, xs, pte, R, F, Dmed) in enumerate(rows):
        x_cut = expansion_xi_max(u0k, eta, eps)
        # 0: orbital motion dominates (D_pair > 2 D_static); 2: static binary dominates;
        # +1: D < d_threshold (only if a threshold is given)
        pstar, slope = crossover_period(pte, Dmed)
        region = np.where(pte[None, :] < pstar[:, None], 0, 2).astype(float)
        region = np.where(np.isfinite(pstar)[:, None], region, np.nan)
        p8, _ = crossover_period(pte, Dmed, k=2 * TERMS_ASYM_K)
        okp = np.isfinite(pstar)
        sel = okp & (xs <= u0k / 3)
        mxi = (np.polyfit(np.log10(xs[sel]), np.log10(pstar[sel]), 1)[0]
               if sel.sum() >= 3 else np.nan)
        both = okp & np.isfinite(p8)
        print(f"(q_M, q_f) = ({qm:g}, {qf:g}), u0 = {u0k:g}: P*/tE from "
              f"{np.nanmin(pstar):.3g} to {np.nanmax(pstar):.3g}; orbital slope n: median "
              f"{np.nanmedian(slope):.2f} [{np.nanpercentile(slope, 16):.2f}, "
              f"{np.nanpercentile(slope, 84):.2f}]; d log P*/d log xi = {mxi:.2f} "
              f"(xi <= u0/3); no crossing in {np.mean(~okp):.2f} of the xi rows; "
              f"P*(K={2 * TERMS_ASYM_K:g}) / P*(K={TERMS_ASYM_K:g}) median "
              f"{np.nanmedian(p8[both] / pstar[both]):.2f}")
        region = np.where(np.isfinite(F) & np.isfinite(Dmed), region, np.nan)
        ok = np.isfinite(region)
        frac_orb = np.mean(region[ok] <= 1)
        # agreement with the expansion where it holds: R >= 1/2 <-> orbital region
        valid = ok & (xs[:, None] <= x_cut) & np.isfinite(R)
        agree = np.mean((R[valid] >= TERMS_R_LEVEL) == (region[valid] <= 1))
        print(f"(q_M, q_f) = ({qm:g}, {qf:g}): xi_rel limit of the expansion = {x_cut:.3g} "
              f"(eps = {eps:g}, u0 = {u0k:g}) | orbital-motion region {frac_orb:.2f} of the map"
              f" | expansion and frozen-orbit criteria agree in {agree:.3f} of the valid cells")
        ax = fig.add_subplot(gs[0, r])
        heatmap(ax, log_edges(xs), log_edges(pte), np.ma.masked_invalid(region).T,
                cmap=cmap, norm=norm)
        X, Y = np.meshgrid(xs, pte, indexing="ij")
        with np.errstate(divide="ignore", invalid="ignore"):
            if show_expansion:
                Rv = np.where(xs[:, None] <= x_cut, R, np.nan)
                ax.contour(X, Y, np.log10(Rv), levels=[np.log10(TERMS_R_LEVEL)],
                           colors="black", linewidths=LW_MAIN, linestyles="--", zorder=10)
            if shade:
                ax.contour(X, Y, np.log10(np.where(Dmed > 0, Dmed, np.nan)),
                           levels=[np.log10(d_threshold)], colors="white",
                           linewidths=LW_MAIN, linestyles=":", zorder=10)
        ax.plot(xs, pstar, color="white", lw=LW_MAIN, zorder=12)
        if show_expansion and x_cut < xs[-1]:
            ax.axvline(x_cut, color="black", lw=LW_THIN, zorder=11)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(log_edges(xs)[0], log_edges(xs)[-1])
        ax.set_ylim(log_edges(pte)[0], log_edges(pte)[-1])
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xlabel(r"$\xi_{\rm rel}$")
        if r == 0:
            ax.set_ylabel(r"$P/t_E$")
        else:
            ax.set_yticklabels([])
        ax.text(0.97, 0.04,
                rf"$(q_M,q_f)=({qm:g},{qf:g})$" + "\n"
                + rf"$|B-\eta|={abs(B - eta):.2f}$" + "\n"
                + rf"$\eta(1-\eta)={eta * (1 - eta):.2f}$",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_ANNOT - 1.5,
                color="white", zorder=30, path_effects=halo(1.5, "black"))
        panel_label(ax, "abcdefgh"[r], color="white", x=0.04, y=0.96)
        if marks_q is not None and np.allclose((qm, qf), marks_q):
            for k, (xm, pm) in enumerate(marks):
                ax.plot(xm, pm, "o", ms=8, mfc="white", mec="black", mew=0.7, zorder=31)
                ax.text(xm, pm, f"{k + 1}", ha="center", va="center", fontsize=6,
                        zorder=32)
    handles = [Patch(facecolor=C_BLUE, edgecolor="0.5", lw=0.4),
               Patch(facecolor=C_VERMILION, edgecolor="0.5", lw=0.4),
               Line2D([], [], color="0.5", lw=LW_MAIN)]
    labels = [r"$P<P_*$: orbital motion dominates",
              r"$P>P_*$: static binary dominates",
              r"$P_*$: crossing of the two asymptotes"]
    if show_expansion:
        handles += [Line2D([], [], color="black", lw=LW_MAIN, ls="--"),
                    Line2D([], [], color="black", lw=LW_THIN)]
        labels += [r"expansion: equal light-centroid and separation terms",
                   rf"limit of the expansion (estimated error $={eps:g}$)"]
    if shade:
        handles += [Line2D([], [], color="0.4", lw=LW_MAIN, ls=":")]
        labels += [r"$\mathcal{D}=\mathcal{D}_{\rm det}$ (Roman detection threshold)"]
    fig.legend(handles, labels,
               loc="upper center", ncol=2, frameon=False, fontsize=FS_ANNOT - 2,
               bbox_to_anchor=(0.53, 1.0), handlelength=1.6, columnspacing=1.5)
    note = rf"$u_0={rows[0][4]:g}$"
    if shade:
        m, e = f"{d_threshold:.1e}".split("e")
        note += rf", $\mathcal{{D}}_{{\rm det}}={float(m):g}\times10^{{{int(e)}}}$"
    fig.text(0.985, 1.0 - ((0.80 if shade else 0.60) / height), note,
             ha="right", va="bottom", fontsize=FS_ANNOT - 1.5)
    print("saved:", *crossover_diagnostic(rows, outdir))
    stem = os.path.join(outdir, f"D_terms_xirel_ptE_u0_{rows[0][4]:g}".replace(".", "p"))
    out = save_figure(fig, stem)
    plt.close(fig)
    return out


def single_panel(xi, pte, Dmed, u0, outdir, interacting=False):
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_axes(AX_RECT)
    cax = fig.add_axes(CAX_RECT)
    pcm = draw_map(ax, xi, pte, Dmed, label_family=not interacting,
                   show_families=not interacting)
    ax.set_xlabel(r"$\xi_E$"); ax.set_ylabel(r"$P/t_E$")
    ax.text(0.04, 0.95, rf"$u_0={u0:g}$", transform=ax.transAxes, ha="left", va="top",
            color="white", fontsize=FS_ANNOT, zorder=30)
    stem = f"D_xiE_ptE_u0_{u0:g}".replace(".", "p")
    if interacting:
        from matplotlib.lines import Line2D
        stem += "_interacting"
        tE = FAMILY_TE[0]
        p_line = np.logspace(np.log10(pte[0]), np.log10(pte[-1]), 400)
        handles = []
        for label, m2, col, ls in GIANT_FAMILIES:
            mtot, qM = GIANT_M1 + m2, m2 / GIANT_M1
            ax.plot(xi_family(p_line, tE, mtot=mtot, qM=qM), p_line, color=col,
                    lw=LW_MAIN, ls=ls, zorder=17)
            rl = roche_fraction(GIANT_M1 / m2)          # donor = giant
            for R in GIANT_RADII:
                a = R * RSUN_AU / rl
                P = YEAR_D * np.sqrt(a ** 3 / mtot)
                pt = P / tE
                if not (pte[0] <= pt <= pte[-1]):
                    continue
                x = xi_family(pt, tE, mtot=mtot, qM=qM)
                finite = R * RSUN_AU / FAMILY_REHAT >= 0.5 * u0
                ax.plot(x, pt, "D", ms=4.0, mfc=("white" if finite else col), mec=col,
                        mew=1.0, zorder=18)
            handles.append(Line2D([], [], color=col, lw=LW_MAIN, ls=ls, marker="D",
                                  ms=3.5, mfc=col, mec=col))
        for R, dx in zip(GIANT_RADII, (1.35, 1.35, 1.35)):
            # label each radius once, next to the neutron-star family
            m2 = GIANT_FAMILIES[1][1]
            mtot, qM = GIANT_M1 + m2, m2 / GIANT_M1
            a = R * RSUN_AU / roche_fraction(GIANT_M1 / m2)
            P = YEAR_D * np.sqrt(a ** 3 / mtot)
            ax.text(xi_family(P / tE, tE, mtot=mtot, qM=qM) * dx, P / tE,
                    rf"${R:.0f}\,R_\odot$", ha="left", va="center", color="white",
                    fontsize=FS_ANNOT - 1.5, zorder=30, path_effects=halo(1.5, "black"))
        leg = ax.legend(handles, [f[0] for f in GIANT_FAMILIES], loc="upper left",
                        bbox_to_anchor=(0.0, 0.86), fontsize=FS_ANNOT - 2.5,
                        labelcolor="white", handlelength=1.6, borderaxespad=0.3)
        leg.set_zorder(30)
    top_colorbar(fig, cax, pcm, D_LABEL)
    out = save_figure(fig, os.path.join(outdir, stem))
    plt.close(fig)
    return out


def velocity_amplitude(xi, pte, factor=1.0):
    """A = 2 pi factor xi tE/P on the (xi, P/tE) grid (factor = |B - beta| for xi_rel)."""
    return 2.0 * np.pi * factor * np.asarray(xi)[:, None] / np.asarray(pte)[None, :]


def projected_unit_velocity(geometry):
    """
    Projected orbital velocity of the luminous star at t_xi = t0, in units of
    v_orb, along (v_par) and across (v_perp) the lens-source motion, from
    Equations 8-9 of the paper: s = (cos Omega, sin i sin Omega),
    s_proj = R(-alpha) s, Omega = phi at t0. Rows of geometry: (alpha, phi, i).
    Checked against the fitted offsets by analysis/check_bias_orientations.py.
    """
    geometry = np.asarray(geometry, float)
    alpha, phi, inc = geometry[:, 0], geometry[:, 1], geometry[:, 2]
    wx, wy = -np.sin(phi), np.sin(inc) * np.cos(phi)     # d s / d Omega
    ca, sa = np.cos(alpha), np.sin(alpha)               # R(-alpha) = [[ca, sa], [-sa, ca]]
    return ca * wx + sa * wy, -sa * wx + ca * wy


def reference_lines(xi, pte, u0, geometry):
    """
    Exact PSPL parameters of two straight trajectories of the luminous star (one
    luminous source, Eqs. 8-10 with t_xi = t0), as fractional offsets from the input
    (t0, u0, tE); arrays (xi, orientation, P/tE). Rows of geometry: (alpha, phi, i).
      barycentre: u_B(tau) = (tau, u0) - xi_E R(-alpha) s(t0); Delta tE = 0,
                  Delta t0/tE = c_x, u0' = |u0 - c_y|, with c = xi_E R(-alpha) s(t0).
      tangent:    u(tau) = (0, u0) + w tau, w = (1, 0) + v_orb (v_par, v_perp), the
                  velocity of the star at t0 in units of theta_E/tE; tE' = tE/|w|,
                  Delta t0/tE = -u0 w_y/|w|^2, u0' = u0 |w_x|/|w|.
    """
    geometry = np.asarray(geometry, float)
    alpha, phi, inc = geometry[:, 0], geometry[:, 1], geometry[:, 2]
    ca, sa = np.cos(alpha), np.sin(alpha)               # R(-alpha) = [[ca, sa], [-sa, ca]]
    sx, sy = np.cos(phi), np.sin(inc) * np.sin(phi)     # s(t0), Omega = phi
    cx, cy = ca * sx + sa * sy, -sa * sx + ca * sy
    v_par, v_perp = projected_unit_velocity(geometry)
    x = np.asarray(xi, float)[:, None, None]
    vorb = 2.0 * np.pi * x / np.asarray(pte, float)[None, None, :]
    wx = 1.0 + vorb * v_par[None, :, None]
    wy = vorb * v_perp[None, :, None]
    w = np.hypot(wx, wy)
    shape = w.shape
    return dict(
        dtE_bar=np.zeros(shape),
        dt0_bar=np.broadcast_to(x * cx[None, :, None], shape),
        du0_bar=np.broadcast_to((np.abs(u0 - x * cy[None, :, None]) - u0) / u0, shape),
        dtE_tan=1.0 / w - 1.0,
        dt0_tan=-u0 * wy / w ** 2,
        du0_tan=np.abs(wx) / w - 1.0,
        vorb=np.broadcast_to(vorb, shape))


def bias_cells(S, xi, pte, factor=1.0, d_max=BIAS_D_MAX, a_max=BIAS_A_MAX,
               pte_min=BIAS_PTE_MIN):
    """
    Offsets over the random orientations (geometry 0, the reference one, is
    excluded), as arrays (u0, xi, orientation, P/tE): r_tE = Delta tE/(tE A),
    r_t0 = Delta t0/(tE u0 A), |Delta u0/u0|, A, and the mask of first-order
    cells (finite offsets, D < d_max, 0 < A <= a_max, P/tE >= pte_min).
    """
    u0 = S["u0"]
    A = velocity_amplitude(xi, pte, factor)[None, :, None, :]
    D = S["D_all"][:, :, 1:, :]
    dte = S["dtE_over_tE_all"][:, :, 1:, :]
    dt0 = S["dt0_over_tE_all"][:, :, 1:, :]
    du0 = S["du0_over_u0_all"][:, :, 1:, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        r_tE = dte / A
        r_t0 = dt0 / (u0[:, None, None, None] * A)
    ok = (np.isfinite(dte) & np.isfinite(dt0) & np.isfinite(du0) & (D < d_max)
          & (A > 0) & (A <= a_max) & (np.asarray(pte)[None, None, None, :] >= pte_min))
    return dict(r_tE=r_tE, r_t0=r_t0, du0=np.abs(du0),
                A=np.broadcast_to(A, dte.shape), ok=ok)


def orientation_medians(r, ok):
    """Per orientation: median and 16-84 percentiles of r over the valid cells, and their number."""
    n_geo = r.shape[2]
    med, lo, hi, n = (np.full(n_geo, np.nan) for _ in range(4))
    for g in range(n_geo):
        v = r[:, :, g, :][ok[:, :, g, :]]
        if v.size:
            lo[g], med[g], hi[g] = np.percentile(v, [16, 50, 84])
            n[g] = v.size
    return med, lo, hi, n


def bias_figure(S, outdir, roman=None, roman_f146=21.0, roman_g=0.0):
    from matplotlib.colors import LogNorm
    xi, pte, u0s = S["xi_E"], S["P_over_tE"], S["u0"]
    B = bias_cells(S, xi, pte)
    n_geo = B["r_tE"].shape[2]
    fig = plt.figure(figsize=(fig_width(1.0), 2.9))
    ax_a = fig.add_axes([0.10, 0.15, 0.36, 0.62])
    cax = fig.add_axes([0.10, 0.845, 0.36, 0.028])
    ax_b = fig.add_axes([0.62, 0.15, 0.355, 0.70])
    fig_c = plt.figure(figsize=(fig_width(0.5), fig_width(0.5)))
    ax_c = fig_c.add_axes([0.24, 0.20, 0.72, 0.74])

    # (a) median |Delta tE/tE| at one u0 over the whole plane (no cut in D); the D
    # contours of Figure 2 show where a given offset coexists with a given mismatch
    k = int(np.argmin(np.abs(np.log(u0s / U0_BIAS_MAP))))
    dte = np.abs(S["dtE_over_tE_all"][k, :, 1:, :])
    import warnings
    with warnings.catch_warnings():                       # all-NaN cells stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(dte, axis=1)                  # fraction, (xi, P/tE)
    Dmed = S["D_p16_p50_p84"][1, k]                    # median at u0 index k
    ax_a.set_facecolor("white")
    pcm = heatmap(ax_a, log_edges(xi), log_edges(pte), np.ma.masked_invalid(med).T,
                  norm=LogNorm(1e-5, 1.0), cmap=BIAS_CMAP)
    draw_D_contours(ax_a, xi, pte, Dmed, label=False, color="#00c853")  # contrast on magma
    draw_unreachable(ax_a, xi, pte)
    if roman:                       # Roman detection contour of Fig. 3, same helpers
        import plot_xiE_ptE_maps_physical as phys
        print(f"Roman contour on panel (a): F146 = {roman_f146:g}, g = {roman_g:g}, u0 = {u0s[k]:g}")
        phys.draw_roman(ax_a, float(u0s[k]),
                        phys.read_roman_contours(roman, [roman_f146], roman_g), [roman_f146],
                        label=False)
    x_line = np.logspace(np.log10(xi[0]), np.log10(xi[-1]), 50)
    for a_val in A_LINES:
        y_line = 2.0 * np.pi * x_line / a_val
        ax_a.plot(x_line, y_line, color="white", lw=LW_THIN, ls="--", zorder=11)
    ax_a.set_xscale("log"); ax_a.set_yscale("log")
    ax_a.set_xlim(log_edges(xi)[0], log_edges(xi)[-1])
    ax_a.set_ylim(log_edges(pte)[0], log_edges(pte)[-1])
    for a_val in A_LINES:          # after the log scales: label_on_curve measures the angle
        y_line = 2.0 * np.pi * x_line / a_val          # in display coordinates
        x_at = a_val * VORB_LABEL_PTE / (2.0 * np.pi)
        label_on_curve(ax_a, x_line, y_line, x_at, rf"$v_{{\rm orb}}={a_val:g}$", "white",
                       above=True, dark=True, fontsize=FS_ANNOT - 2)
    ax_a.set_xlabel(r"$\xi_E$"); ax_a.set_ylabel(r"$P/t_E$")
    ax_a.text(0.96, 0.05, rf"$u_0={u0s[k]:g}$", transform=ax_a.transAxes, ha="right",
              va="bottom", color="white", fontsize=FS_ANNOT, zorder=30,
              path_effects=halo(1.5, "black"))
    panel_label(ax_a, "a", color="white")
    cbar = fig.colorbar(pcm, cax=cax, orientation="horizontal", extend="max")  # >= 1
    cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(which="both", direction="in", pad=1.5)
    cbar.set_label(r"median $|\Delta t_E|/t_E$", labelpad=3)

    # (b) fraction of the way from the barycentre line (f = 0) to the line tangent to
    # the path of the star at t0 (f = 1), for the fitted tE and t0, against P/tE
    geo = np.asarray(S["geometries"], float)[1:]
    assert geo.shape[0] == n_geo, (geo.shape, n_geo)
    colours = (C_BLACK, C_BLUE, C_VERMILION)
    ax_b.axhline(0.0, color="0.5", lw=LW_THIN, ls=":", zorder=1)
    ax_b.axhline(1.0, color="0.5", lw=LW_THIN, ls=":", zorder=1)
    ax_b.text(pte[-1] / 1.3, 1.08, "tangent at $t_0$", fontsize=FS_ANNOT - 2, color="0.35",
              ha="right", va="bottom")
    ax_b.text(pte[-1] / 1.3, 0.03, "barycenter", fontsize=FS_ANNOT - 2, color="0.35",
              ha="right", va="bottom")
    tan_x, tan_y, tan_c, report = [], [], [], {}
    for iu, u0 in enumerate(u0s):
        R = reference_lines(xi, pte, float(u0), geo)
        D = S["D_all"][iu, :, 1:, :]
        good = np.isfinite(D) & (D < BIAS_D_MAX)
        curves = {}
        for key, meas in (("tE", S["dtE_over_tE_all"][iu, :, 1:, :]),
                          ("t0", S["dt0_over_tE_all"][iu, :, 1:, :])):
            den = R[f"d{key}_tan"] - R[f"d{key}_bar"]
            ok = good & np.isfinite(meas) & (np.abs(den) >= OFFSET_FLOOR)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = (meas - R[f"d{key}_bar"]) / den
            med, lo, hi = (np.full(len(pte), np.nan) for _ in range(3))
            for j in range(len(pte)):
                v = f[:, :, j][ok[:, :, j]]
                if v.size >= 20:
                    lo[j], med[j], hi[j] = np.percentile(v, [16, 50, 84])
            curves[key] = (med, lo, hi)
        col = colours[iu % 3]
        med, lo, hi = curves["tE"]
        ax_b.fill_between(pte, lo, hi, color=col, alpha=0.15, lw=0)
        ax_b.plot(pte, med, color=col, lw=LW_MAIN, label=rf"$u_0={u0:g}$")
        ax_b.plot(pte, curves["t0"][0], color=col, lw=LW_THIN, ls="--")
        report[float(u0)] = curves
        # (c) material: fitted against tangent-line tE at long periods
        sel = good & np.isfinite(S["dtE_over_tE_all"][iu, :, 1:, :]) & \
            (np.asarray(pte)[None, None, :] >= OFFSET_PTE_TANGENT)
        tan_x.append(R["dtE_tan"][sel])
        tan_y.append(S["dtE_over_tE_all"][iu, :, 1:, :][sel])
        tan_c.append(np.full(int(sel.sum()), iu))
        vmax = float(R["vorb"][sel].max()) if sel.any() else np.nan
        print(f"offsets u0={u0:g}: cells with P/tE >= {OFFSET_PTE_TANGENT:g} and "
              f"D < {BIAS_D_MAX:g}: {int(sel.sum())}, largest v_orb {vmax:.3g}")
    ax_b.set_xscale("log")
    ax_b.set_xlim(pte[0], pte[-1]); ax_b.set_ylim(-0.25, 1.25)
    ax_b.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax_b.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.tick_params(which="both", direction="in", top=True, right=True)
    ax_b.set_xlabel(r"$P/t_E$")
    ax_b.set_ylabel(r"fraction $f$")
    h, l = ax_b.get_legend_handles_labels()
    h += [plt.Line2D([], [], color="0.3", lw=LW_MAIN), plt.Line2D([], [], color="0.3", lw=LW_THIN,
                                                          ls="--")]
    l += [r"$t_E$", r"$t_0$"]
    ax_b.legend(h, l, loc="center right", fontsize=FS_ANNOT - 2, handlelength=1.4)
    panel_label(ax_b, "b", x=0.06, y=0.12)

    # (c) fitted Delta tE/tE against the exact tangent-line value, P/tE >= OFFSET_PTE_TANGENT
    tx, ty, tc = (np.concatenate(a) for a in (tan_x, tan_y, tan_c))
    rng = np.random.default_rng(1)
    for iu in range(len(u0s)):
        idx = np.flatnonzero(tc == iu)
        if len(idx) > 3000:
            idx = rng.choice(idx, 3000, replace=False)
        ax_c.plot(tx[idx], ty[idx], ".", ms=1.5, color=colours[iu % 3], alpha=0.5,
                  rasterized=True)
    lim = 1.0
    ax_c.plot([-lim, lim], [-lim, lim], color="0.5", lw=LW_THIN, ls="--", zorder=0)
    ax_c.set_xscale("symlog", linthresh=1e-3); ax_c.set_yscale("symlog", linthresh=1e-3)
    ax_c.set_xlim(-lim, lim); ax_c.set_ylim(-lim, lim)
    ticks = [-1e-1, -1e-3, 0.0, 1e-3, 1e-1]
    labels = [r"$-10^{-1}$", r"$-10^{-3}$", r"$0$", r"$10^{-3}$", r"$10^{-1}$"]
    for axis in (ax_c.xaxis, ax_c.yaxis):
        axis.set_major_locator(plt.FixedLocator(ticks))
        axis.set_major_formatter(plt.FixedFormatter(labels))
        axis.set_minor_locator(plt.NullLocator())
    ax_c.tick_params(direction="in", top=True, right=True)
    ax_c.set_xlabel(r"tangent line: $1/|\mathbf{w}|-1$")
    ax_c.set_ylabel(r"fitted $\Delta t_E/t_E$")
    for iu, u0 in enumerate(u0s):
        ax_c.plot([], [], ".", ms=4, color=colours[iu % 3], label=rf"$u_0={u0:g}$")
    ax_c.legend(loc="upper left", fontsize=FS_ANNOT - 2, handletextpad=0.2)

    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(ty - tx) / np.abs(tx)
    big = np.abs(tx) >= 1e-3
    print(f"offsets (c): {len(tx)} cells; |fit - tangent|/|tangent| for |tangent| >= 1e-3: "
          f"median {np.nanmedian(rel[big]):.3g}, 84th {np.nanpercentile(rel[big], 84):.3g}, "
          f"fraction within 5% {np.mean(rel[big] < 0.05):.3f}")
    for u0, curves in report.items():
        for key in ("tE", "t0"):
            med = curves[key][0]
            vals = " ".join(f"P/tE={pt:g}: {np.interp(np.log(pt), np.log(pte), med):.2f}"
                            for pt in OFFSET_PTE_REPORT)
            ok = np.isfinite(med)
            half = np.nan
            if ok.sum() > 1:
                j = np.flatnonzero(ok & (med >= 0.5))
                half = pte[j[0]] if len(j) else np.nan
            print(f"  f_{key} u0={u0:g} median: {vals} | first P/tE with f >= 0.5: {half:.3g}")
    out = save_figure(fig, os.path.join(outdir, "PSPL_biases_one_luminous"))
    plt.close(fig)
    out_c = save_figure(fig_c, os.path.join(outdir, "PSPL_offsets_tangent_check"))
    plt.close(fig_c)
    return [*out, *out_c]


if __name__ == "__main__":
    main()

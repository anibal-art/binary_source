#!/usr/bin/env python3
"""
Intrinsic BSPL--PSPL mismatch for TWO luminous sources in (xi_rel, P/tE):
one row per (q_M, q_f), one column per u0, with the maps drawn exactly as in
plot_xiE_ptE_maps.draw_map (median D over the random orientations, crimson
contours D = 1e-3 dashed and 1e-2 solid, grey unreachable region).

Comparison with one luminous source (royal-blue contours, same levels and line styles): to
first order in the orbital displacement the two-source magnification equals
that of ONE luminous source moving with the photocentre amplitude

    xi_ph = |B - eta| xi_rel,   B = q_M/(1+q_M),  eta = q_f/(1+q_f),

so the prediction is D_one(xi_E = xi_ph, P/tE), interpolated in log xi_E from
the one-luminous summary (same u0 and P/tE grid). On q_f = q_M the prediction
is zero and no blue contour is drawn. The console prints, per panel, the
median |log10 D - log10 D_pred| over the cells where both are >= 1e-4.

Inputs : summaries of scan_xiE_ptE.py --qM --qf (one per row, in row order)
         and the one-luminous summary with the same --u0 and --refine.
Optional: --frontier, summaries of scan_xiE_ptE.py --static-pair (matched to the rows
         by q_M, q_f): the transition period P* where D_orb = D_static
         (plot_xiE_ptE_maps.static_pair_pstar), median over the orientations (black,
         faint for xi_rel > u0) with the 16-84% spread among orientations (dashed);
         triangles on the lower edge: P* below the shortest period of the grid.
Options: --u0 (columns), --style full|light|minimal, --name (output stem).
         light: P* cut at xi_rel <= u0, no markers or triangles, 16-84% dashed;
         minimal: as light without percentiles, one-luminous reference at D = 1e-2
         only, inline contour labels in every panel.
Usage:
    python binary_source/plot_codes/plot_xirel_ptE_two_luminous.py \
        --summaries S1.npz S2.npz S3.npz --one-luminous S0.npz
Output (--out): <name>.{pdf,png}, default D_xirel_ptE_two_luminous
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import (apply_paper_style, fig_width, panel_label, save_figure,  # noqa: E402
                         D_LABEL, FS_ANNOT, LW_THIN, C_VERMILION)
import plot_xiE_ptE_maps as base  # noqa: E402

D_FLOOR = 1e-4          # cells used in the printed comparison


def photocentre_factor(qm, qf):
    return abs(qm / (1.0 + qm) - qf / (1.0 + qf))


def predicted_from_one(D1, xiE1, xi_rel, factor):
    """D_one(xi_E = factor * xi_rel, P/tE); NaN outside the one-luminous grid."""
    out = np.full((len(xi_rel), D1.shape[1]), np.nan)
    if factor == 0.0:
        return out
    x = np.log10(factor * np.asarray(xi_rel))
    lx1 = np.log10(xiE1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lD1 = np.log10(D1)
    for j in range(D1.shape[1]):
        ok = np.isfinite(lD1[:, j])
        if ok.sum() >= 2:
            out[:, j] = 10 ** np.interp(x, lx1[ok], lD1[ok, j], left=np.nan, right=np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True,
                    help="two-luminous summaries, one per row")
    ap.add_argument("--one-luminous", required=True,
                    help="one-luminous summary (same u0 and P/tE grid)")
    ap.add_argument("--out", default=os.path.join(os.path.expanduser("~"),
                                                  "binary_source", "figures", "current"))
    ap.add_argument("--frontier", nargs="*", default=[],
                    help="--static-pair summaries; P* = D_orb = D_static drawn per row")
    ap.add_argument("--u0", type=float, nargs="+", default=None,
                    help="columns to draw (values present in the summaries); default all")
    ap.add_argument("--style", choices=("full", "light", "minimal"), default="full",
                    help="full: current drawing; light: P* cut at xi_rel <= u0, no markers "
                         "or triangles; minimal: light without percentiles, one reference "
                         "level, contour labels in every panel")
    ap.add_argument("--name", default="D_xirel_ptE_two_luminous", help="output stem")
    ap.add_argument("--no-usetex", action="store_true")
    args = ap.parse_args()
    apply_paper_style(usetex=not args.no_usetex)

    S1 = np.load(args.one_luminous, allow_pickle=False)
    u0s, xiE1, pte = S1["u0"], S1["xi_E"], S1["P_over_tE"]
    # D_p16_p50_p84 is (percentile, u0, xi, P/tE): np.nanpercentile puts the percentile axis first
    D1 = S1["D_p16_p50_p84"][1]
    print("one luminous:", args.one_luminous, "| commit", S1["code_commit"],
          "dirty", bool(S1["code_dirty"]), "| u0", u0s)

    rows = []
    for path in args.summaries:
        S = np.load(path, allow_pickle=False)
        assert np.allclose(S["u0"], u0s), f"{path}: u0 differs from the one-luminous summary"
        assert np.allclose(S["P_over_tE"], pte), f"{path}: P/tE grid differs"
        qm, qf = float(S["q_mass_used"]), float(S["q_flux_used"])
        rows.append((qm, qf, S["xi_rel"], S["D_p16_p50_p84"][1]))
        n_nan = int(np.isnan(S["D_all"]).sum())
        print(f"q_M={qm:g} q_f={qf:g}:", path, "| commit", S["code_commit"],
              "dirty", bool(S["code_dirty"]), f"| failed fits (NaN) {n_nan}")

    frontier = {}
    for path in args.frontier:
        F = np.load(path, allow_pickle=False)
        assert "D_orb_all" in F.files, f"{path}: no static-pair results"
        assert np.allclose(F["u0"], u0s), f"{path}: u0 differs from the maps"
        key = (round(float(F["q_mass_used"]), 6), round(float(F["q_flux_used"]), 6))
        frontier[key] = F
        print(f"frontier q_M={key[0]:g} q_f={key[1]:g}:", path, "| commit",
              F["code_commit"], "dirty", bool(F["code_dirty"]),
              "| orientations", F["D_orb_all"].shape[2] - 1)

    if args.u0 is None:
        cols = list(range(len(u0s)))
    else:
        cols = [int(np.argmin(np.abs(np.log(u0s / u)))) for u in args.u0]
        for u, k in zip(args.u0, cols):
            assert abs(u0s[k] / u - 1) < 1e-6, f"u0={u:g} not in the summaries ({u0s})"
    full, minimal = args.style == "full", args.style == "minimal"
    ref_levels = base.D_LEVELS[-1:] if minimal else base.D_LEVELS

    nr, nc = len(rows), len(cols)
    # same panel size as the 3-column figure: margins 0.71 + 0.09 in, gaps 0.135 in
    # vertical colour bar on the right (0.62 in), legend without frame on top
    cb_space = 0.62
    width = 0.80 + nc * (fig_width(1.0) - 1.07) / 3 + (nc - 1) * 0.135 + cb_space
    height = 0.6 + 2.15 * nr
    fig = plt.figure(figsize=(width, height))
    left, right, gap = 0.71 / width, 1.0 - (0.09 + cb_space) / width, 0.135 / width
    bottom = 0.5 / height
    top = 1.0 - 0.5 / height
    w = (right - left - (nc - 1) * gap) / nc
    h = (top - bottom - (nr - 1) * gap) / nr
    cax = fig.add_axes([right + 0.12 / width, bottom, 0.11 / width, top - bottom])
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for r, (qm, qf, xi_rel, Dmed) in enumerate(rows):
        fac = photocentre_factor(qm, qf)
        for c, k in enumerate(cols):
            u0 = u0s[k]
            ax = fig.add_axes([left + c * (w + gap), top - (r + 1) * h - r * gap, w, h])
            pcm, cs = base.draw_map(ax, xi_rel, pte, Dmed[k], label_contours=False,
                                    period_labels=None, label_unreachable=False,
                                    show_families=False, return_contours=True)
            Dp = predicted_from_one(D1[k], xiE1, xi_rel, fac)
            avoid = []
            if np.isfinite(Dp).any():
                X, Y = np.meshgrid(xi_rel, pte, indexing="ij")
                cd = ax.contour(X, Y, np.log10(Dp), levels=np.log10(ref_levels),
                                colors="royalblue", linewidths=LW_THIN + 0.6,
                                linestyles=["-" if lev == base.D_LEVELS[-1] else "--"
                                            for lev in ref_levels],
                                zorder=11)
                avoid = [seg for lev in cd.allsegs for seg in lev if len(seg) > 1]
                good = (Dmed[k] >= D_FLOOR) & (Dp >= D_FLOOR)
                dev = np.nanmedian(np.abs(np.log10(Dmed[k][good]) - np.log10(Dp[good])))
                print(f"  q_M={qm:g} q_f={qf:g} u0={u0:g}: |B-eta|={fac:.3f}, "
                      f"median |dlog10 D| = {dev:.3f} over {int(good.sum())} cells")
            else:
                print(f"  q_M={qm:g} q_f={qf:g} u0={u0:g}: |B-eta|={fac:.3f}, "
                      "no first-order prediction")
            F = frontier.get((round(qm, 6), round(qf, 6)))
            if F is not None:
                xs, pst, Do, Ds = base.static_pair_pstar(F, k)
                rand = pst[:, 1:]                      # geometry 0 is the reference one
                p_min = float(np.asarray(F["P_over_tE"], float)[0])
                with np.errstate(divide="ignore", invalid="ignore"):
                    r0 = np.nanmedian(Do[:, 1:, 0] / Ds[:, 1:, 0], axis=1)
                ok = np.isfinite(rand).sum(axis=1) > rand.shape[1] // 2
                below = ~ok & (r0 < 1.0)
                med = np.full(len(xs), np.nan)
                p16, p84 = med.copy(), med.copy()
                if ok.any():
                    med[ok] = np.nanmedian(rand[ok], axis=1)
                    p16[ok], p84[ok] = np.nanpercentile(rand[ok], [16, 84], axis=1)
                inner = xs <= u0 * (1 + 1e-9)
                last = np.flatnonzero(inner)
                outer = ~inner
                if len(last):                          # join the faint part to the solid one
                    outer[last[-1]] = True
                halo = [pe.withStroke(linewidth=3.2, foreground="white")]
                parts = ((inner, 1.0), (outer, 0.35)) if full else ((inner, 1.0),)
                for part, alpha in parts:
                    for y in (() if minimal else (p16, p84)):
                        ax.plot(xs, np.where(part, y, np.nan), color="k", lw=0.7,
                                ls=(0, (3, 2)), alpha=alpha, zorder=13)
                    ax.plot(xs, np.where(part, med, np.nan), color="k", lw=1.5,
                            marker="o" if full else None, ms=2.6, alpha=alpha, zorder=14,
                            path_effects=halo if alpha == 1.0 else None)
                pin = inner & np.isfinite(med)
                if pin.sum() > 1:
                    avoid.append(np.column_stack([xs[pin], med[pin]]))
                if below.any() and full:
                    ax.plot(xs[below], np.full(int(below.sum()), p_min), ls="none",
                            marker="v", ms=4.5, color="k", mec="white", mew=0.6,
                            clip_on=False, zorder=15)
                print(f"  q_M={qm:g} q_f={qf:g} u0={u0:g}: P*/tE median "
                      + " ".join(f"{v:.3g}" for v in med)
                      + f" | below the grid at xi_rel = "
                      + (" ".join(f"{v:.3g}" for v in xs[below]) if below.any() else "none"))
            if minimal or (r == 0 and c == 0):
                base.label_contours_avoiding(ax, cs, avoid_lines=avoid)
            if r == nr - 1:
                ax.set_xlabel(r"$\xi_{\rm rel}$")
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(rf"$(q_M,q_f)=({qm:g},{qf:g})$" + "\n" + r"$P/t_E$")
            else:
                ax.set_yticklabels([])
            panel_label(ax, next(letters), color="white")
            ax.text(0.19, 0.95, rf"$u_0={u0:g}$", transform=ax.transAxes, ha="left",
                    va="top", color="white", fontsize=FS_ANNOT, zorder=30)
    base.right_colorbar(fig, cax, pcm, D_LABEL)
    handles = [Line2D([], [], color="crimson", lw=1.2),
               Line2D([], [], color="royalblue", lw=1.2)]
    labels = ["two luminous sources",
              r"one luminous source at $\xi_E=|B-\eta|\,\xi_{\rm rel}$"]
    if frontier:
        handles.append(Line2D([], [], color="k", lw=1.5, marker="o" if full else None,
                              ms=2.6,
                              path_effects=[pe.withStroke(linewidth=3.2, foreground="white")]))
        labels.append(r"$P_*$: $\mathcal{D}_{\rm orb}=\mathcal{D}_{\rm static}$")
        if not minimal:
            handles.append(Line2D([], [], color="k", lw=0.7, ls=(0, (3, 2))))
            labels.append(r"$P_*$, 16th and 84th percentiles")
        if full:
            handles.append(Line2D([], [], ls="none", marker="v", ms=4.5, color="k",
                                  mec="white"))
            labels.append(r"$P_*$ below the grid")
    leg = fig.legend(handles, labels,
                     loc="lower center", ncol=min(len(handles), 3 if nc >= 3 else 2),
                     fontsize=FS_ANNOT - 1,
                     frameon=False,
                     bbox_to_anchor=((left + right) / 2, top + 0.02 / height))
    leg.set_zorder(40)
    out = save_figure(fig, os.path.join(args.out, args.name))
    plt.close(fig)
    print("saved:", *out)


if __name__ == "__main__":
    main()

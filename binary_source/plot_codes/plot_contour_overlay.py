#!/usr/bin/env python3
"""
Contours of the median D map (D = 1e-3 dashed, 1e-2 solid) from several summaries
of the one-luminous-source (xi_E, P/tE) maps, overlaid without the D colour map, one
panel per u0. Used to compare orbital-configuration samplings (24 random orientations
against the grids of scan_xiE_ptE.geometries(method="grid")); see
docs/orientation_sampling_log.md.

The median is taken over the configurations of each summary, row 0 (reference) left
out, as in plot_xiE_ptE_maps.py. The summaries must share the xi_E and P/tE grids.

With --by-u0, every u0 of the summaries (one run, or several runs with other u0
values but the same grids) is drawn in a single panel, coloured from small to large u0:

    python binary_source/plot_codes/plot_contour_overlay.py --no-usetex --by-u0 \\
        --summaries results/final_0d879c5ee128/xiE_ptE_maps_u0_0p01_0p3_1_refine2_g64_sobol/summary_xiE_ptE.npz \\
        --out results/validation_orientation/contours_by_u0

Usage (repository root):
    python binary_source/plot_codes/plot_contour_overlay.py --no-usetex \\
        --summaries results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2/summary_xiE_ptE.npz \\
                    results/final_e3e9037085bd/xiE_ptE_maps_u0_0p01_0p3_1_refine2_grid2x4x4/summary_xiE_ptE.npz \\
        --labels "24 random" "grid 2x4x4" \\
        --out results/validation_orientation/contour_overlay_random24_grid2x4x4
"""
import argparse
import os
import sys
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_hex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_xiE_ptE_maps as base                                    # noqa: E402
from paper_style import (apply_paper_style, fig_width, save_figure,   # noqa: E402
                         FS_ANNOT, LW_MAIN, C_BLACK, C_VERMILION, C_BLUE, C_GREEN)

COLOURS = (C_BLACK, C_VERMILION, C_BLUE, C_GREEN)


def median_map(S, k):
    with warnings.catch_warnings():                    # all-NaN cells stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.asarray(S["D_all"][k], float)[:, 1:, :], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", default="results/validation_orientation/contour_overlay")
    ap.add_argument("--no-usetex", action="store_true")
    ap.add_argument("--by-u0", action="store_true",
                    help="all u0 of the summaries in one panel, one colour per u0")
    args = ap.parse_args()
    if args.by_u0:
        return by_u0(args)
    labels = args.labels or [os.path.basename(os.path.dirname(p)) for p in args.summaries]
    if len(labels) != len(args.summaries) or len(labels) > len(COLOURS):
        raise SystemExit(f"give one label per summary (at most {len(COLOURS)})")
    apply_paper_style(usetex=not args.no_usetex)

    data = [np.load(p, allow_pickle=False) for p in args.summaries]
    xi, pte = data[0]["xi_E"], data[0]["P_over_tE"]
    for p, S in zip(args.summaries[1:], data[1:]):
        if not (np.allclose(S["xi_E"], xi) and np.allclose(S["P_over_tE"], pte)):
            raise SystemExit(f"{p}: xi_E or P/tE grid differs from {args.summaries[0]}")
    u0s = [u for u in data[0]["u0"] if all(np.any(np.isclose(S["u0"], u)) for S in data)]

    fig, axes = plt.subplots(1, len(u0s), figsize=(fig_width(1.0), 2.6), sharey=True,
                             squeeze=False)
    for ax, u0 in zip(axes[0], u0s):
        for S, col in zip(data, COLOURS):
            k = int(np.argmin(np.abs(S["u0"] - u0)))
            base.draw_D_contours(ax, xi, pte, median_map(S, k), label=False, color=col)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(xi[0], xi[-1]); ax.set_ylim(pte[0], pte[-1])
        ax.set_xlabel(r"$\xi_{E,1}$")
        ax.text(0.96, 0.05, rf"$u_0={u0:g}$", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=FS_ANNOT)
    axes[0][0].set_ylabel(r"$P/t_E$")
    handles = [Line2D([], [], color=c, lw=LW_MAIN) for c in COLOURS[:len(labels)]]
    handles += [Line2D([], [], color="0.4", lw=LW_MAIN, ls=ls) for ls in ("--", "-")]
    names = list(labels) + [rf"$\mathcal{{D}}={lev:g}$" for lev in base.D_LEVELS]
    fig.legend(handles, names, loc="upper center", ncol=min(len(names), 4), frameon=False,
               fontsize=FS_ANNOT, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17,
                        top=0.86 if len(names) <= 4 else 0.80, wspace=0.12)
    for out in save_figure(fig, args.out):
        print(out)


def by_u0(args):
    """All u0 of one or more summaries in one panel (same xi_E and P/tE grids)."""
    apply_paper_style(usetex=not args.no_usetex)
    data = [np.load(p, allow_pickle=False) for p in args.summaries]
    xi, pte = data[0]["xi_E"], data[0]["P_over_tE"]
    for p, S in zip(args.summaries[1:], data[1:]):
        if not (np.allclose(S["xi_E"], xi) and np.allclose(S["P_over_tE"], pte)):
            raise SystemExit(f"{p}: xi_E or P/tE grid differs from {args.summaries[0]}")
    maps = sorted(((float(u), S, k) for S in data for k, u in enumerate(S["u0"])),
                  key=lambda m: m[0])
    cols = [to_hex(c) for c in plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(maps)))]  # ordinal: u0
    fig, ax = plt.subplots(figsize=(fig_width(0.5), 3.0))
    for (u0, S, k), col in zip(maps, cols):
        base.draw_D_contours(ax, xi, pte, median_map(S, k), label=False, color=col)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(xi[0], xi[-1]); ax.set_ylim(pte[0], pte[-1])
    ax.set_xlabel(r"$\xi_{E,1}$"); ax.set_ylabel(r"$P/t_E$")
    handles = [Line2D([], [], color=c, lw=LW_MAIN) for c in cols]
    handles += [Line2D([], [], color="0.4", lw=LW_MAIN, ls=ls) for ls in ("--", "-")]
    names = [rf"$u_0={u0:g}$" for u0, _, _ in maps]
    names += [rf"$\mathcal{{D}}={lev:g}$" for lev in base.D_LEVELS]
    ax.legend(handles, names, loc="upper left", frameon=False, fontsize=FS_ANNOT)
    fig.tight_layout()
    for out in save_figure(fig, args.out):
        print(out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Section 6: validation of the noncentral chi2 power model with noisy H1
realizations (sec6_h1_validation_v1).

Inputs (written by binary_source/analysis/roman_sec6_power.py):
    <cells>.json         --select-validation (lambda, c_alpha, k_local per cell)
    <cells>_result.csv   --validate (measured fractions T > c per cell, and the
                         thresholds and k_local used)
    <cells>_k_h1.json    --validate (maximum-likelihood k_H1 and 68% interval)

Output: <out>.{pdf,png}, two panels
    (a) power against lambda.  Points: measured fraction of the 100
        realizations of each cell with T > c (alpha = 5%, filled; 3 sigma,
        one-sided p = 1.35e-3, open), Wilson 68% intervals.  Curves:
        P(chi2_k(lambda) > c) for the
        median c of the cells, with k = k_H1 (solid; band: 68% interval of
        k_H1) and k = median H0 k_local (dashed).
    (b) measured against predicted power, cell by cell (each with its own c),
        for k = k_H1 (filled) and k = H0 k_local (open); diagonal = agreement.

With --h0-dir DIRECTORY --power POWER.npz --summary SUMMARY.npz: three panels for the
calibration appendix, (a) pooled false-positive test of the H0 thresholds over all nodes
(Gross-Vitells k_local, k_N, Wilks chi2_5), (b) the panel (a) above, (c) orientation-mean 3-sigma efficiency of the
(xi_E, P/tE) power grid against the intrinsic median D (--u0, --g), one colour per F146,
with D_det at efficiency 0.5.

Usage:
    python binary_source/plot_codes/plot_sec6_validation.py \
        --cells results/roman_lrt/sec6_h1_validation_v1/cells.json \
        --out figures/current/sec6_validation [--no-usetex]
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_style import apply_paper_style, fig_width, panel_label, save_figure, C_BLUE, C_VERMILION  # noqa: E402
from binary_source.analysis.lrt_gross_vitells import wilson, gv_sf  # noqa: E402
from paper_style import C_GREEN  # noqa: E402

D_BINS = np.logspace(-6, 0, 37)


def panel_h0(ax, directory):
    """Pooled false-positive test of the H0 thresholds over all nodes of `directory`."""
    from binary_source.validation.check_h0_thresholds import load_nodes, pooled_fractions
    nodes = load_nodes(directory)
    alphas = np.array([0.1, 0.05, 0.02, 0.01, 5e-3, 2e-3, 1.35e-3, 1e-3])
    pooled = pooled_fractions(nodes, alphas)
    n_all = int(pooled["Wilks"][0, 2])
    style = {"GV k_local": (C_VERMILION, "o", "Gross-Vitells, $k_{\\rm local}$"),
             "GV k_N": (C_GREEN, "s", "Gross-Vitells, $k_N$"),
             "Wilks": (C_BLUE, "^", r"Wilks $\chi^2_5$")}
    for j, (m, (col, mk, lab)) in enumerate(style.items()):
        a, k, n, f, lo, hi = pooled[m].T
        x = a * (1.0 + 0.06 * (j - 1))                    # small offsets, no overlap
        up = f > 0
        ax.errorbar(x[up], f[up], yerr=[f[up] - lo[up], hi[up] - f[up]], fmt=mk, ms=3.5,
                    color=col, mfc=col, lw=0.8, capsize=0, label=lab)
        if (~up).any():                                   # none above: 68% upper limit
            ax.errorbar(x[~up], hi[~up], yerr=0.3 * hi[~up], uplims=True, fmt="none",
                        color=col, lw=0.8)
    lim = np.array([5e-4, 0.2])
    ax.plot(lim, lim, color="0.5", lw=0.7, ls=":")
    ax.axvline(1.35e-3, color="0.7", lw=0.6, ls="--")
    ax.text(1.45e-3, 0.12, r"$3\sigma$", fontsize="small", color="0.4")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel(r"nominal false-positive probability")
    ax.set_ylabel(r"fraction of H0 realizations above")
    ax.legend(frameon=False, loc="lower right", fontsize="x-small", handletextpad=0.3)
    for m in style:
        row = pooled[m][np.argmin(np.abs(pooled[m][:, 0] - 1.35e-3))]
        row5 = pooled[m][np.argmin(np.abs(pooled[m][:, 0] - 0.05))]
        print(f"H0 pooled ({len(nodes)} nodes, {n_all} realizations) {m}: 5% -> {row5[3]:.4f}, "
              f"3 sigma -> {int(row[1])} above = {row[3]:.4f} [{row[4]:.4f}, {row[5]:.4f}] "
              f"(expected {1.35e-3 * n_all:.1f})")


def panel_ddet(ax, power_path, summary_path, u0, g):
    """Orientation-mean 3-sigma efficiency against the intrinsic median D (same nodes)."""
    d, S = np.load(power_path), np.load(summary_path, allow_pickle=False)
    xi, pte = np.asarray(d["xiE_grid"], float), np.asarray(d["PtE_grid"], float)
    xs, ps = np.asarray(S["xi_E"], float), np.asarray(S["P_over_tE"], float)
    iu = int(np.argmin(np.abs(np.log(np.asarray(d["u0_grid"], float) / u0))))
    js = int(np.argmin(np.abs(np.log(np.asarray(S["u0"], float) / u0))))
    assert np.isclose(d["u0_grid"][iu], S["u0"][js], rtol=1e-6), "u0 differs"
    ib = int(np.argmin(np.abs(np.asarray(d["blend_ratio"], float) - g)))
    ix = [int(np.flatnonzero(np.isclose(xs, v, rtol=1e-9))[0]) for v in xi]
    jp = [int(np.flatnonzero(np.isclose(ps, v, rtol=1e-9))[0]) for v in pte]
    Dm = np.asarray(S["D_p16_p50_p84"][1][js], float)[np.ix_(ix, jp)]      # (xi, P)
    pw = d["POWER_3SIGMA"]
    cols = (C_BLUE, C_GREEN, C_VERMILION)
    mid = np.sqrt(D_BINS[1:] * D_BINS[:-1])
    for im, (mag, col) in enumerate(zip(d["F146"], cols)):
        eff = np.nanmean(pw[1:, ib, im, iu], axis=0)                       # (xi, P)
        ok = np.isfinite(eff) & np.isfinite(Dm) & (Dm > 0)
        x, y = Dm[ok], eff[ok]
        med, lo, hi = (np.full(len(mid), np.nan) for _ in range(3))
        for j in range(len(mid)):
            sel = (x >= D_BINS[j]) & (x < D_BINS[j + 1])
            if sel.sum() >= 5:
                lo[j], med[j], hi[j] = np.percentile(y[sel], [16, 50, 84])
        ax.fill_between(mid, lo, hi, color=col, alpha=0.2, lw=0)
        ax.plot(mid, med, color=col, lw=1.2, label=rf"F146 $={mag:g}$")
        good = np.isfinite(med)
        up = np.flatnonzero(good & (med >= 0.5))
        if len(up) and up[0] > 0 and good[up[0] - 1]:
            j = up[0]
            dd = 10 ** np.interp(0.5, [med[j - 1], med[j]], np.log10([mid[j - 1], mid[j]]))
            ax.axvline(dd, color=col, lw=0.7, ls=":")
            print(f"  efficiency 0.5 (binned median) u0={d['u0_grid'][iu]:g} g={g:g} "
                  f"F146={mag:g}: D = {dd:.3g}")
    ax.axhline(0.5, color="0.6", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"intrinsic $D_{\rm BSPL-PSPL}$")
    ax.set_ylabel(r"$3\sigma$ detection efficiency")
    ax.legend(frameon=False, loc="center right", fontsize="x-small")
    ax.text(0.97, 0.05, rf"$u_0={d['u0_grid'][iu]:g}$, $g={g:g}$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize="small")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-usetex", action="store_true")
    ap.add_argument("--h0-dir", default=None, help="directory of the H0 node JSON files")
    ap.add_argument("--power", default=None, help="roman_sec6_power.py (xi_E, P/tE) power npz")
    ap.add_argument("--summary", default=None, help="intrinsic summary_xiE_ptE.npz")
    ap.add_argument("--u0", type=float, default=0.3)
    ap.add_argument("--g", type=float, default=0.0)
    args = ap.parse_args()
    calib = args.h0_dir is not None
    if calib and not (args.power and args.summary):
        ap.error("--h0-dir needs --power and --summary")
    apply_paper_style(usetex=not args.no_usetex)

    spec = json.loads(args.cells.read_text())
    cells = {c["config_id"]: c for c in spec["cells"]}
    with open(args.cells.with_name(args.cells.stem + "_result.csv")) as f:
        res = {r["config_id"]: r for r in csv.DictReader(f)}
    kfit = json.loads(args.cells.with_name(args.cells.stem + "_k_h1.json").read_text())
    k1, (k1_lo, k1_hi) = float(kfit["k_h1"]), kfit["k_h1_68"]

    ids = [cid for cid in cells if cid in res]
    lam = np.array([cells[c]["lambda"] for c in ids])
    # thresholds and k_local used by --validate (refreshed there with --gv-summary)
    c05 = np.array([float(res[c]["c_alpha05"]) for c in ids])
    c3s = np.array([float(res[c]["c_3sigma"]) for c in ids])
    k0 = np.array([float(res[c]["k_local"]) for c in ids])
    n = np.array([int(res[c]["n"]) for c in ids])
    m05 = np.array([float(res[c]["power05_meas"]) for c in ids])
    m3s = np.array([float(res[c]["power3s_meas"]) for c in ids])
    ci05 = np.array([wilson(int(round(m * k)), k) for m, k in zip(m05, n)])
    ci3s = np.array([wilson(int(round(m * k)), k) for m, k in zip(m3s, n)])
    # Wilson limits equal to the measured value up to rounding at power 0 or 1
    ci05 = np.column_stack([np.minimum(ci05[:, 0], m05), np.maximum(ci05[:, 1], m05)])
    ci3s = np.column_stack([np.minimum(ci3s[:, 0], m3s), np.maximum(ci3s[:, 1], m3s)])

    if calib:
        fig, (hx, ax, dx) = plt.subplots(1, 3, figsize=(fig_width(1.0), fig_width(0.36)),
                                         constrained_layout=True)
        panel_h0(hx, args.h0_dir)
        panel_label(hx, "a")
        panel_ddet(dx, args.power, args.summary, args.u0, args.g)
        panel_label(dx, "c")
        bx = None
    else:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(fig_width(1.0), fig_width(0.42)),
                                     constrained_layout=True)
    lg = np.linspace(0.0, 1.1 * lam.max(), 300)
    for cc, mm, ci, col, mk, lab in ((np.median(c05), m05, ci05, C_BLUE, "o", r"$5\%$"),
                                     (np.median(c3s), m3s, ci3s, C_VERMILION, "s", r"$3\sigma$")):
        ax.fill_between(lg, stats.ncx2.sf(cc, k1_lo, lg), stats.ncx2.sf(cc, k1_hi, lg),
                        color=col, alpha=0.2, lw=0)
        ax.plot(lg, stats.ncx2.sf(cc, k1, lg), color=col, lw=1.2)
        ax.plot(lg, stats.ncx2.sf(cc, np.median(k0), lg), color=col, lw=1.0, ls="--")
        ax.errorbar(lam, mm, yerr=[mm - ci[:, 0], ci[:, 1] - mm], fmt=mk, ms=3.5, color=col,
                    mfc=col if mk == "o" else "white", lw=0.8, capsize=0, label=lab)
    ax.plot([], [], color="0.3", lw=1.2, label=rf"$k = {k1:.1f}$")
    ax.plot([], [], color="0.3", lw=1.0, ls="--",
            label=rf"$k = {np.median(k0):.1f}$" + ("" if calib else " (PSPL curves)"))
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("Detection efficiency")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, lg[-1])
    if calib:
        ax.legend(frameon=False, loc="lower right", fontsize="x-small", handlelength=1.5)
    else:
        ax.legend(frameon=False, loc="lower right")
    panel_label(ax, "b" if calib else "a")

    for k_use, mfc, lab in (() if calib else ((k1, None, rf"$k = {k1:.1f}$"), (k0, "white", r"$k$ (PSPL curves)"))):
        p05 = stats.ncx2.sf(c05, k_use, lam)
        p3s = stats.ncx2.sf(c3s, k_use, lam)
        bx.errorbar(p05, m05, yerr=[m05 - ci05[:, 0], ci05[:, 1] - m05], fmt="o", ms=3.5,
                    color=C_BLUE, mfc=mfc or C_BLUE, lw=0.8, capsize=0,
                    label=r"$5\%$, " + lab)
        bx.errorbar(p3s, m3s, yerr=[m3s - ci3s[:, 0], ci3s[:, 1] - m3s], fmt="s", ms=3.5,
                    color=C_VERMILION, mfc=mfc or C_VERMILION, lw=0.8, capsize=0,
                    label=r"$3\sigma$, " + lab)
    if bx is not None:
        bx.plot([0, 1], [0, 1], color="0.5", lw=0.7, ls=":")
        bx.set_xlabel("Predicted efficiency")
        bx.set_ylabel("Measured efficiency")
        bx.set_xlim(-0.02, 1.02)
        bx.set_ylim(-0.02, 1.02)
        bx.legend(frameon=False, loc="lower right", fontsize="small")
        panel_label(bx, "b")
    print(f"k_H1 = {k1:.2f} [{k1_lo:.2f}, {k1_hi:.2f}];  Pearson chi2 k_H1 "
          f"{kfit['pearson_chi2_k_h1']:.1f}/{kfit['pearson_dof_k_h1']}, k_local "
          f"{kfit['pearson_chi2_k_local']:.1f}/{kfit['pearson_dof_k_local']}")
    for f in save_figure(fig, args.out):
        print("saved", f)


if __name__ == "__main__":
    main()

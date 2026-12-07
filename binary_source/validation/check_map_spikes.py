#!/usr/bin/env python3
"""
Narrow features of the median D contour on the two-luminous maps.

Reads one summary_xiE_ptE.npz of scan_xiE_ptE.py: D_all has axes (u0, xi, geometry,
P/tE), NaN where the fit failed; geometry 0 is the reference orientation and is left
out, as in summarize().

Part A, whole map, per u0: failed fits and isolated upward outliers along P for a
fixed orientation, D[j] > F sqrt(D[j-1] D[j+1]) (default F = 1.5). For a fixed
orientation D changes smoothly with P, so an isolated upward jump means the
minimiser stopped in a worse minimum. Prints the nodes with most outliers.

Part B, window (--u0, --xi, --pte): per node, the median D, the median without the
outliers, the failed fits, the orientations above --level and the outliers; then the
sorted log10 D of the 32 orientations at the node where the median departs most from
the mean of its two P neighbours.
Reading: if the feature disappears without the outliers, it comes from fits;
if it stays and about half of the orientations are above the level, it is the median
of a spread sitting on the contour level.

Usage (repository root):
    python binary_source/validation/check_map_spikes.py SUMMARY --u0 0.3 \
        --xi 0.3 1.5 --pte 5 60
"""
import argparse

import numpy as np


def isolated_outliers(Dk, factor):
    """Boolean (xi, geometry, P): D above factor x geometric mean of its P neighbours."""
    out = np.zeros(Dk.shape, bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        lD = np.log10(Dk)
        mid = lD[..., 1:-1] - 0.5 * (lD[..., :-2] + lD[..., 2:])
    out[..., 1:-1] = np.nan_to_num(mid, nan=-np.inf) > np.log10(factor)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--u0", type=float, required=True)
    ap.add_argument("--xi", type=float, nargs=2, required=True, metavar=("LO", "HI"))
    ap.add_argument("--pte", type=float, nargs=2, required=True, metavar=("LO", "HI"))
    ap.add_argument("--level", type=float, default=1e-2)
    ap.add_argument("--factor", type=float, default=1.5)
    args = ap.parse_args()

    S = np.load(args.summary, allow_pickle=False)
    xs = S["xi_rel"] if "xi_rel" in S.files else S["xi_E"]
    pte, u0s = S["P_over_tE"], S["u0"]
    D = S["D_all"][:, :, 1:, :]
    print(args.summary, "| commit", S["code_commit"], "| q_M", float(S["q_mass_used"]),
          "q_f", float(S["q_flux_used"]), "| orientations", D.shape[2])

    print("\nA. whole map")
    for k, u0 in enumerate(u0s):
        Dk = D[k]
        out = isolated_outliers(Dk, args.factor)
        n_out = out.sum(axis=1)                      # (xi, P)
        order = np.argsort(n_out, axis=None)[::-1][:5]
        top = ", ".join(f"xi={xs[i]:.3g} P/tE={pte[j]:.3g}: {n_out[i, j]}"
                        for i, j in zip(*np.unravel_index(order, n_out.shape)))
        print(f"  u0={u0:g}: failed {int(np.isnan(Dk).sum())}/{Dk.size}, "
              f"isolated outliers {int(out.sum())}/{Dk.size} | most: {top}")

    k = int(np.argmin(np.abs(np.log(u0s / args.u0))))
    ix = np.flatnonzero((xs >= args.xi[0]) & (xs <= args.xi[1]))
    jp = np.flatnonzero((pte >= args.pte[0]) & (pte <= args.pte[1]))
    assert len(ix) and len(jp), "empty window"
    Dk = D[k]
    out = isolated_outliers(Dk, args.factor)
    with np.errstate(all="ignore"):
        med = np.nanmedian(Dk, axis=1)                                  # (xi, P)
        med_clean = np.nanmedian(np.where(out, np.nan, Dk), axis=1)
    print(f"\nB. u0={u0s[k]:g}, xi_rel {args.xi}, P/tE {args.pte}, level {args.level:g}")
    print("   xi_rel    P/tE    median   no-outl.  failed  above  outl.")
    worst, worst_dev = None, -1.0
    for i in ix:
        for j in jp:
            print(f"  {xs[i]:7.3g} {pte[j]:7.3g}  {med[i, j]:9.3g} {med_clean[i, j]:9.3g}"
                  f"  {int(np.isnan(Dk[i, :, j]).sum()):6d} "
                  f"{int((Dk[i, :, j] > args.level).sum()):6d} {int(out[i, :, j].sum()):6d}")
            if 0 < j < len(pte) - 1:
                dev = abs(np.log10(med[i, j]) - 0.5 * np.log10(med[i, j - 1] * med[i, j + 1]))
                if np.isfinite(dev) and dev > worst_dev:
                    worst, worst_dev = (i, j), dev
        print()
    if worst is not None:
        i, j = worst
        print(f"node with the largest departure of the median from its P neighbours: "
              f"xi={xs[i]:.3g} P/tE={pte[j]:.3g} (|dlog10| = {worst_dev:.3f})")
        for jj in (j - 1, j, j + 1):
            v = np.sort(np.log10(Dk[i, :, jj]))
            print(f"  P/tE={pte[jj]:7.3g} log10 D sorted:", " ".join(f"{x:.2f}" for x in v))


if __name__ == "__main__":
    main()

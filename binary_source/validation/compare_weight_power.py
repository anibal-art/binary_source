#!/usr/bin/env python3
"""
Internal check: how much the intrinsic D depends on the weights of
Equation 11 (uniform, the paper's D) versus w = A**(-p) with p = 1 (photon
noise of the source) and p = 2 (constant magnitude errors).

The weighted maps are produced by the production scan with --weight-power,
on the Asimov xi_E nodes (XI_E_GRID[::2] = refine-2 grid every 4th node):

    python binary_source/scan_codes/scan_xiE_ptE.py --u0 0.01 0.3 1 --refine 2 \
        --xi-step 4 --weight-power 1        (then the same with --summarize)

This script only reads summaries and prints:

A. log10(D_p / D_0) over grid cells and orientations (cells with D_0 >= 1e-4).
B. xi_E of the median D = 1e-2 contour at a few P/tE, for D_0 and D_p.
C. median |dtE/tE| of the best fit, D_p versus D_0 (the fitted parameters
   also change with the weights).
D. With --asimov: r = sqrt(lambda) / (D * SNR_event) at the Asimov nodes
   (Roman, one F146 and blend ratio), for D_0 and each D_p. Equation 14 gives
   r = 1 when the survey weights equal those of D; the closer r is to 1 and
   the narrower its spread, the better the intrinsic D predicts the Roman
   Delta chi2. D is interpolated linearly in log P/tE at the Asimov periods
   (the xi_E nodes coincide), orientation by orientation.
E. A and D split by xi_E/u0.  How close the luminous star gets to the lens,
   and so the range of magnification that the weights act on, depends on the
   orbit relative to u0: for xi_E << u0 the minimum separation is ~u0, for
   xi_E >~ u0 it can be much smaller (or larger) than u0.

Usage (repository root):
    python binary_source/validation/compare_weight_power.py --base BASE.npz \
        --weighted P1.npz P2.npz [--asimov ASIMOV.npz --F146 21 --g 0]
"""
import argparse
import re
from pathlib import Path

import numpy as np

D_FLOOR = 1e-4
LEVEL = 1e-2
PTE_REPORT = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
XI_U0_BINS = ((0.0, 0.1), (0.1, 1.0), (1.0, np.inf))


def load(path):
    """Summary of scan_xiE_ptE.py; the weight power is read from the directory tag _p<k>."""
    z = np.load(path, allow_pickle=False)
    tag = re.search(r"_p(\d+(?:p\d+)?)(?:_|$)", Path(path).parent.name)
    p = float(tag.group(1).replace("p", ".")) if tag else 0.0
    return {k: z[k] for k in ("u0", "xi_E", "P_over_tE", "geometries", "D_all",
                               "dtE_over_tE_all")} | {"p": p, "path": str(path)}


def match(base, w):
    """Indices of the weighted u0 / xi_E nodes in the base summary."""
    if not np.allclose(base["P_over_tE"], w["P_over_tE"]):
        raise SystemExit("P/tE grids differ")
    if not np.allclose(base["geometries"], w["geometries"]):
        raise SystemExit("orientations differ")
    iu = [int(np.flatnonzero(np.isclose(base["u0"], u))[0]) for u in w["u0"]]
    ix = [int(np.flatnonzero(np.isclose(base["xi_E"], x, rtol=1e-9))[0]) for x in w["xi_E"]]
    return iu, ix


def pct(a):
    a = a[np.isfinite(a)]
    return np.percentile(a, [16, 50, 84]) if a.size else np.full(3, np.nan)


def contour_xi(xi, Dmed, level=LEVEL):
    """Smallest xi at which the median D reaches level (log interpolation)."""
    above = np.flatnonzero(np.isfinite(Dmed) & (Dmed >= level))
    if above.size == 0:
        return np.nan
    k = above[0]
    if k == 0:
        return xi[0]
    x0, x1 = np.log10(xi[k - 1]), np.log10(xi[k])
    y0, y1 = np.log10(Dmed[k - 1]), np.log10(Dmed[k])
    return 10 ** (x0 + (np.log10(level) - y0) * (x1 - x0) / (y1 - y0))


def interp_logP(pte_grid, values, pte_new):
    """values[..., P] interpolated linearly in log P/tE (and log D)."""
    lp, ln = np.log10(pte_grid), np.log10(pte_new)
    lv = np.log10(np.where(values > 0, values, np.nan))
    out = np.empty(values.shape[:-1] + (len(pte_new),))
    for idx in np.ndindex(values.shape[:-1]):
        y = lv[idx]
        ok = np.isfinite(y)
        out[idx] = 10 ** np.interp(ln, lp[ok], y[ok]) if ok.sum() > 1 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="uniform-weight summary (paper)")
    ap.add_argument("--weighted", type=Path, nargs="+", required=True)
    ap.add_argument("--asimov", type=Path, default=None)
    ap.add_argument("--F146", type=float, default=21.0)
    ap.add_argument("--g", type=float, default=0.0, help="blend ratio")
    args = ap.parse_args()

    base = load(args.base)
    W = [load(p) for p in args.weighted]
    iu, ix = match(base, W[0])
    for w in W[1:]:
        if match(base, w) != (iu, ix):
            raise SystemExit("weighted summaries have different nodes")
    rnd = slice(1, None)                                   # random orientations
    D0 = base["D_all"][np.ix_(iu, ix)][:, :, rnd]          # (u0, xi, geo, P)
    T0 = base["dtE_over_tE_all"][np.ix_(iu, ix)][:, :, rnd]
    u0, xi, pte = W[0]["u0"], W[0]["xi_E"], base["P_over_tE"]
    print(f"base     : {base['path']}")
    for w in W:
        print(f"weighted : {w['path']}  (weight_power {w['p']})")
    print(f"nodes    : u0 {list(u0)}, {len(xi)} xi_E, {len(pte)} P/tE, "
          f"{D0.shape[2]} orientations")

    print("\nA. log10(D_p / D_0), cells and orientations with D_0 >= 1e-4: p16 p50 p84")
    for w in W:
        Dp = w["D_all"][:, :, rnd]
        for k, u in enumerate(u0):
            m = D0[k] >= D_FLOOR
            q = pct(np.log10(Dp[k][m] / D0[k][m]))
            print(f"  p={w['p']:g} u0={u:<5g}: {q[0]:+.2f} {q[1]:+.2f} {q[2]:+.2f}  "
                  f"({m.sum()} cells)")

    print("\nB. xi_E of the median D = 1e-2 contour")
    cols = [int(np.argmin(np.abs(np.log10(pte / v)))) for v in PTE_REPORT]
    print("  " + " " * 14 + "".join(f"P/tE={pte[c]:<8.3g}" for c in cols))
    for k, u in enumerate(u0):
        for lab, D in [("p=0", D0)] + [(f"p={w['p']:g}", w["D_all"][:, :, rnd]) for w in W]:
            med = np.nanmedian(D[k], axis=1)                    # (xi, P)
            row = "".join(f"{contour_xi(xi, med[:, c]):<13.3g}" for c in cols)
            print(f"  u0={u:<5g} {lab:<5s} {row}")

    print("\nC. median |dtE/tE| over cells and orientations with D_0 >= 1e-4")
    for k, u in enumerate(u0):
        m = D0[k] >= D_FLOOR
        line = f"  u0={u:<5g} p=0 {np.nanmedian(np.abs(T0[k][m])):.3g}"
        for w in W:
            Tp = w["dtE_over_tE_all"][:, :, rnd][k]
            line += f" | p={w['p']:g} {np.nanmedian(np.abs(Tp[m])):.3g}"
        print(line)

    print("\nE. split by xi_E/u0: log10(D_p/D_0) p50 [p16, p84] (cells with D_0 >= 1e-4)")
    for k, u in enumerate(u0):
        for lo, hi in XI_U0_BINS:
            sel = (xi / u >= lo) & (xi / u < hi)
            if not sel.any():
                continue
            line = f"  u0={u:<5g} xi_E/u0 in [{lo:g}, {hi:g}):"
            m = D0[k][sel] >= D_FLOOR
            for w in W:
                Dp = w["D_all"][:, :, rnd][k][sel]
                q = pct(np.log10(Dp[m] / D0[k][sel][m]))
                line += f"  p={w['p']:g} {q[1]:+.2f} [{q[0]:+.2f}, {q[2]:+.2f}]"
            print(line + f"  ({m.sum()} cells)")

    if args.asimov is None:
        return
    A = np.load(args.asimov, allow_pickle=False)
    ib = int(np.flatnonzero(np.isclose(A["blend_ratio"], args.g))[0])
    im = int(np.flatnonzero(np.isclose(A["F146"], args.F146))[0])
    if not np.allclose(A["xiE_grid"], xi, rtol=1e-9):
        raise SystemExit("Asimov xi_E nodes differ from the weighted maps")
    ptA = np.asarray(A["PtE_grid"], float)
    lam = np.asarray(A["DELTA_CHI2_PSPL"], float)[:, ib, im]     # (geo, u0, xi, P)
    snr = np.asarray(A["SNR_EVENT"], float)[:, ib, im]
    print(f"\nD. r = sqrt(lambda) / (D SNR_event), F146 = {args.F146:g}, g = {args.g:g}, "
          f"Asimov {args.asimov}")
    print("   cells with lambda > 0 and D >= 1e-4: p16 p50 p84  [min, max]")
    for k, u in enumerate(u0):
        iuA = np.flatnonzero(np.isclose(A["u0_grid"], u))
        if iuA.size == 0:
            continue
        L = lam[1:, iuA[0]]                                       # (geo, xi, P)
        S = snr[1:, iuA[0]]
        for lab, D in [("p=0", D0)] + [(f"p={w['p']:g}", w["D_all"][:, :, rnd]) for w in W]:
            Di = interp_logP(pte, np.moveaxis(D[k], 1, 0), ptA)     # (geo, xi, P_A)
            r = np.sqrt(L) / (Di * S)
            m = (L > 0) & (Di >= D_FLOOR) & np.isfinite(r)
            q = pct(np.log10(r[m]))
            print(f"  u0={u:<5g} {lab:<5s} {10**q[0]:.2f} {10**q[1]:.2f} {10**q[2]:.2f}  "
                  f"[{r[m].min():.2f}, {r[m].max():.2f}]  ({m.sum()} cells)")
            for lo, hi in XI_U0_BINS:
                sel = np.zeros_like(m)
                sel[:, (xi / u >= lo) & (xi / u < hi), :] = True
                mm = m & sel
                if mm.sum() == 0:
                    continue
                q = pct(np.log10(r[mm]))
                print(f"      xi_E/u0 in [{lo:g}, {hi:g}): {10**q[0]:.2f} {10**q[1]:.2f} "
                      f"{10**q[2]:.2f}  [{r[mm].min():.2f}, {r[mm].max():.2f}]  ({mm.sum()} cells)")


if __name__ == "__main__":
    main()

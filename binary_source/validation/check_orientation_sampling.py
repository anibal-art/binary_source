#!/usr/bin/env python3
"""
How well the orientations of a D map sample the orbits, and how the D contours
depend on the orientation. Reads only a summary_xiE_ptE.npz; no simulation, no fit.

1. Coverage. The orientations (rows 1.. of `geometries`; row 0 is the reference) are
   folded into the reduced domain with the two symmetries of the model
   (validation/check_orientation_symmetry.py):
       (alpha + pi, phi + pi, i)  -> same curve
       (-alpha, pi - phi, i)      -> same curve reversed in time
   so alpha in [0, pi/2), phi in [0, 2 pi), sin i in [-1, 1], where an isotropic
   orbital axis is uniform. Reported: the centred L2 discrepancy of the folded set
   (scipy.stats.qmc.discrepancy) and its percentile among random isotropic sets of
   the same size, a Kolmogorov-Smirnov p-value for each coordinate, and the number
   of orientations in each half of each coordinate.

2. Contours. For each u0, P/tE and level (1e-2, 1e-3), the xi at which D first
   reaches the level, interpolated in log xi: for every orientation, for the median
   map, and for 2000 bootstrap resamplings of the orientations. Reported, as the
   median over P/tE of widths in dex: the 16-84 band of the contour among
   orientations, and the 16-84 band of the median-map contour among resamplings.

Usage (repository root):
    python binary_source/validation/check_orientation_sampling.py \
        --summary results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2/summary_xiE_ptE.npz
"""
import argparse

import numpy as np
from scipy import stats
from scipy.stats import qmc

TWO_PI = 2.0 * np.pi
LEVELS = (1e-2, 1e-3)

ap = argparse.ArgumentParser()
ap.add_argument("--summary", required=True)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--n-random-sets", type=int, default=2000)
args = ap.parse_args()

S = np.load(args.summary, allow_pickle=False)
geo = np.asarray(S["geometries"], dtype=float)[1:]          # (n, 3): theta, phi, i
xi = np.asarray(S["xi_E"] if "xi_E" in S.files else S["xi_rel"], dtype=float)
pte = np.asarray(S["P_over_tE"], dtype=float)
u0s = np.asarray(S["u0"], dtype=float)
D = np.asarray(S["D_all"], dtype=float)[:, :, 1:, :]         # (u0, xi, geo, P)


def fold(rows):
    """Map (theta, phi, i) to the reduced domain; returns unit-cube coordinates."""
    t, p, i = (np.mod(rows[:, 0], TWO_PI), np.mod(rows[:, 1], TWO_PI), rows[:, 2])
    hi = t >= np.pi                                          # (t + pi, p + pi) redundancy
    t, p = np.where(hi, t - np.pi, t), np.where(hi, p - np.pi, p)
    mir = t >= 0.5 * np.pi                                   # mirror: (pi - t, -p)
    t, p = np.where(mir, np.pi - t, t), np.where(mir, -p, p)
    return np.c_[t / (0.5 * np.pi), np.mod(p, TWO_PI) / TWO_PI, (np.sin(i) + 1.0) / 2.0]


def random_isotropic(n, rng):
    return np.c_[rng.uniform(0, TWO_PI, n), rng.uniform(0, TWO_PI, n),
                 np.arcsin(rng.uniform(-1, 1, n))]


# ---- 1. coverage ------------------------------------------------------------
U = np.clip(fold(geo), 0.0, np.nextafter(1.0, 0.0))
n = len(U)
cd = qmc.discrepancy(U, method="CD")
rng = np.random.default_rng(1)
cd_rand = np.array([qmc.discrepancy(np.clip(fold(random_isotropic(n, rng)), 0,
                                            np.nextafter(1.0, 0.0)), method="CD")
                    for _ in range(args.n_random_sets)])
print(f"{n} orientations, folded into theta in [0, pi/2), phi in [0, 2pi), sin i in [-1, 1]")
print(f"centred L2 discrepancy {cd:.4f}; random isotropic sets of {n}: median "
      f"{np.median(cd_rand):.4f}, 16-84% {np.percentile(cd_rand, 16):.4f}-"
      f"{np.percentile(cd_rand, 84):.4f}; this set is at percentile "
      f"{100.0 * np.mean(cd_rand < cd):.0f} (low = more even)")
for k, name in enumerate(("theta/(pi/2)", "phi/(2pi)", "(sin i+1)/2")):
    p = stats.kstest(U[:, k], "uniform").pvalue
    lo = int(np.sum(U[:, k] < 0.5))
    print(f"  {name:13s} KS p = {p:.2f}   lower half {lo}, upper half {n - lo}")


# ---- 2. contours ------------------------------------------------------------
def crossing(logD, level):
    """log10 xi where logD (along xi) first reaches log10(level); NaN if never."""
    lx, ll = np.log10(xi), np.log10(level)
    ok = np.isfinite(logD)
    above = np.where(ok & (logD >= ll))[0]
    if above.size == 0 or above[0] == 0:
        return np.nan
    j = above[0]
    if not ok[j - 1]:
        return np.nan
    f = (ll - logD[j - 1]) / (logD[j] - logD[j - 1])
    return lx[j - 1] + f * (lx[j] - lx[j - 1])


def width(a):
    a = a[np.isfinite(a)]
    return np.percentile(a, 84) - np.percentile(a, 16) if a.size > 2 else np.nan


rng = np.random.default_rng(2)
boot_idx = rng.integers(0, D.shape[2], size=(args.n_boot, D.shape[2]))
print("\ncontour of D in log10 xi, median over P/tE of the 16-84 widths (dex):")
for a, u0 in enumerate(u0s):
    for level in LEVELS:
        w_geo, w_boot, n_p = [], [], 0
        for j in range(len(pte)):
            Dj = D[a, :, :, j]                                # (xi, geo)
            c_geo = np.array([crossing(np.log10(Dj[:, g]), level)
                              for g in range(Dj.shape[1])])
            c_boot = np.array([crossing(np.log10(np.nanmedian(Dj[:, b], axis=1)), level)
                               for b in boot_idx])
            if np.isfinite(crossing(np.log10(np.nanmedian(Dj, axis=1)), level)):
                n_p += 1
                w_geo.append(width(c_geo))
                w_boot.append(width(c_boot))
        print(f"  u0={u0:g} D={level:g}: {n_p}/{len(pte)} P/tE with a contour; "
              f"among orientations {np.nanmedian(w_geo):.3f} dex "
              f"(max {np.nanmax(w_geo):.3f}); median map, bootstrap "
              f"{np.nanmedian(w_boot):.3f} dex (max {np.nanmax(w_boot):.3f})")

#!/usr/bin/env python3
"""
Robustness of the D map of two luminous sources at small u0 (the valley of D at
P/tE ~ 4-10 for xi_rel ~ 0.06-0.3 in (q_M, q_f) = (0.5, 0.05), u0 = 0.01).

A. Stored summaries (fast):
     --map  summary of the full D map (scan_xiE_ptE.py --qM --qf)
     --sp   optional summary with --static-pair (D_orb, D_static)
   For each xi in [--xi-min, --xi-max]: failed fits inside / outside the valley
   window of P, fraction of random orientations with min_{P in window} D <
   D(longest P) / 2, and median D / D_static in the window.

B. Recomputation with the production path (--recompute; slower):
   for each xi in --xi, orientation in --geo and P/tE in --pte, runs
   run_grid_and_save_npz_kepler with scan_xiE_ptE.grid_kwargs (static pair on, curves
   stored) on the production time grid and on a grid 4 times denser, and refits the
   PSPL from several starting points on the stored true light curve.

Usage (repository root):
    python binary_source/validation/check_small_u0_valley.py --map MAP.npz --sp SP.npz
    python binary_source/validation/check_small_u0_valley.py --map MAP.npz --recompute
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.optimize as so

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "binary_source", ROOT / "binary_source" / "scan_codes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from degeneracy_fit import (compute_D_metric, intrinsic_magnification_objective,  # noqa: E402
                            pspl_magnification, run_grid_and_save_npz_kepler)
from scan_xiE_ptE import T0, TE, WINDOW_TE, grid_kwargs, time_grid  # noqa: E402
from final_config import FINAL_N_TIME  # noqa: E402

NM_OPTS = dict(maxiter=20000, xatol=1e-10, fatol=1e-12)    # as in the production fit

ap = argparse.ArgumentParser()
ap.add_argument("--map", required=True)
ap.add_argument("--sp", default=None)
ap.add_argument("--u0", type=float, default=0.01)
ap.add_argument("--xi-min", type=float, default=0.03)
ap.add_argument("--xi-max", type=float, default=0.5)
ap.add_argument("--window", type=float, nargs=2, default=(2.0, 20.0),
                help="P/tE window of the valley")
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--xi", type=float, nargs="+", default=(0.06, 0.14, 0.3))
ap.add_argument("--pte", type=float, nargs="+", default=(1.0, 6.0, 300.0))
ap.add_argument("--geo", type=int, nargs="+", default=(0, 1, 2))
ap.add_argument("--dense", type=int, default=4)
args = ap.parse_args()

S = np.load(args.map, allow_pickle=False)
k = int(np.argmin(np.abs(np.log(S["u0"] / args.u0))))
xis, pte, geo = S["xi_rel"], S["P_over_tE"], S["geometries"]
q_pair = (float(S["q_mass_used"]), float(S["q_flux_used"]))
D = S["D_all"][k]                                           # (xi, geo, P)
print(f"map {args.map} | commit {S['code_commit']} | u0={S['u0'][k]:g} "
      f"(q_M, q_f)={q_pair} | {D.shape[1] - 1} random orientations")

# ---------------------------------------------------------------- A
win = (pte >= args.window[0]) & (pte <= args.window[1])
print(f"\nA. valley window P/tE in [{args.window[0]:g}, {args.window[1]:g}]")
print(" xi_rel   NaN in/out   valley in   median D(win)   median D(P_max)")
for i in np.where((xis >= args.xi_min) & (xis <= args.xi_max))[0]:
    Di = D[i, 1:]                                           # random orientations
    n_in, n_out = int(np.isnan(Di[:, win]).sum()), int(np.isnan(Di[:, ~win]).sum())
    dmin = np.nanmin(Di[:, win], axis=1)
    has = np.mean(dmin < 0.5 * Di[:, -1])
    print(f" {xis[i]:7.3g}   {n_in:4d}/{n_out:<4d}    {has:6.0%}      "
          f"{np.nanmedian(Di[:, win]):.3e}       {np.nanmedian(Di[:, -1]):.3e}")

if args.sp:
    F = np.load(args.sp, allow_pickle=False)
    kf = int(np.argmin(np.abs(np.log(F["u0"] / args.u0))))
    xf, pf = F["xi_rel"], F["P_over_tE"]
    wf = (pf >= args.window[0]) & (pf <= args.window[1])
    print(f"\n   static pair ({args.sp}, {F['D_all'].shape[2] - 1} orientations)")
    print(" xi_rel   median D/D_static (win)   median D/D_static (P_max)   "
          "median D_orb/D_static (win)")
    for i in np.where((xf >= args.xi_min) & (xf <= args.xi_max))[0]:
        Dd, Ds, Do = (F[key][kf, i, 1:] for key in ("D_all", "D_static_pair_all",
                                                     "D_orb_all"))
        print(f" {xf[i]:7.3g}   {np.nanmedian((Dd / Ds)[:, wf]):10.3g}"
              f"               {np.nanmedian((Dd / Ds)[:, -1]):10.3g}"
              f"                 {np.nanmedian((Do / Ds)[:, wf]):10.3g}")

# ---------------------------------------------------------------- B
if not args.recompute:
    sys.exit(0)

print(f"\nB. recomputation, production grid N={FINAL_N_TIME} and {args.dense}N")
t_base = time_grid()
t_dense = np.linspace(T0 - WINDOW_TE * TE, T0 + WINDOW_TE * TE,
                      args.dense * (FINAL_N_TIME - 1) + 1)
STARTS = [(0.0, 1.0, 1.0), (0.05, 1.0, 1.0), (-0.05, 1.0, 1.0), (0.0, 0.3, 1.0),
          (0.0, 3.0, 1.0), (0.0, 1.0, 0.7), (0.0, 1.0, 1.4)]   # (dt0/tE, u0 x, tE x)

with tempfile.TemporaryDirectory() as tmp:
    for xi in args.xi:
        for g in args.geo:
            res = {}
            for label, t in (("N", t_base), (f"{args.dense}N", t_dense)):
                out = Path(tmp) / f"x{xi:g}_g{g}_{label}.npz"
                run_grid_and_save_npz_kepler(
                    out_npz_path=str(out),
                    **grid_kwargs(args.u0, xi, tuple(geo[g]), np.asarray(args.pte),
                                  q_pair, static_pair=True, t=t, store_curves=True))
                res[label] = (t, np.load(out, allow_pickle=False))
            print(f"\n xi_rel={xi:g} orientation {g}")
            print("   P/tE       D(N)      D(4N)   D_multistart(N)  "
                  "D_orb(N)  D_orb(4N)  D_st(N)  D_st(4N)")
            t, z = res["N"]
            _, zd = res[f"{args.dense}N"]
            for j, pt in enumerate(args.pte):
                A = np.asarray(z["A_truth_grid"][j], dtype=float)
                best = np.inf
                for dt0, fu, ft in STARTS:
                    x0 = np.array([T0 + dt0 * TE, args.u0 * fu, TE * ft])
                    r = so.minimize(intrinsic_magnification_objective, x0=x0,
                                    args=(t, A, None), method="Nelder-Mead",
                                    options=NM_OPTS)
                    Af = pspl_magnification(t, *r.x)
                    if Af is not None:
                        best = min(best, compute_D_metric(t=t, A_truth=A, A_fit=Af))
                print(f" {pt:7.3g}  {z['D'][j]:.3e}  {zd['D'][j]:.3e}   {best:.3e}"
                      f"     {z['D_ORB'][j]:.2e}  {zd['D_ORB'][j]:.2e}"
                      f"  {z['D_STATIC_PAIR'][j]:.2e} {zd['D_STATIC_PAIR'][j]:.2e}"
                      + ("" if bool(z["SUCCESS"][j]) else "   (production fit failed)"))

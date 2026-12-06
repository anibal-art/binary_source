#!/usr/bin/env python3
"""
Recompute points of a stored scan file (scan_xiE_ptE, two luminous sources, with
--static-pair) with the current production path, scan_xiE_ptE.worker, and compare
D, D_ORB and D_STATIC_PAIR. Used to check that replacing the hand-written point-lens
models by pyLIMA leaves the stored results unchanged.

Usage (repository root):
    python binary_source/validation/check_pylima_models.py FILE.npz [--n-p 3]
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "binary_source", ROOT / "binary_source" / "scan_codes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scan_xiE_ptE import WINDOW_TE, build_tasks, worker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--n-p", type=int, default=3, help="number of periods to recompute")
args = ap.parse_args()

z = np.load(args.npz, allow_pickle=False)
assert bool(z["static_pair_fit"]), "file without the static-pair fit"
truth = z["truth"]
u0, tE, phi, inc, qf, theta = (float(truth[k]) for k in (1, 2, 3, 4, 8, 9))
q_m = float(z["q_mass_true"])
xi = float(z["xiE_of_P"][0])
pte_all = z["P_grid"] / tE
j = np.unique(np.linspace(0, pte_all.size - 1, args.n_p).round().astype(int))
print(f"u0={u0:g} xi_rel={xi:.4g} (q_M, q_f)=({q_m:g}, {qf:g}) "
      f"geometry=({theta:.3f}, {phi:.3f}, {inc:.3f}) commit={z['code_commit']}")

with tempfile.TemporaryDirectory() as tmp:
    task = build_tasks([u0], [xi], pte_all[j], [(theta, phi, inc)], tmp,
                       q_pair=(q_m, qf), window_te=WINDOW_TE, static_pair=True)[0]
    assert worker(task) == "done"
    new = np.load(next(Path(tmp).rglob("*.npz")), allow_pickle=False)

worst = 0.0
for k, jj in enumerate(j):
    print(f"P/tE = {pte_all[jj]:9.4g}")
    for key in ("D", "D_ORB", "D_STATIC_PAIR"):
        a, b = float(z[key][jj]), float(new[key][k])
        rel = abs(a - b) / max(abs(a), 1e-300)
        worst = max(worst, rel)
        print(f"   {key:14s} stored {a:.8e}   pyLIMA {b:.8e}   rel. diff {rel:.1e}")
print(f"largest relative difference: {worst:.1e}")

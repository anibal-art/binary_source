#!/usr/bin/env python3
"""
Equivalent orientations of the circular xallarap (pyLIMA): for each case, the
true BSPL magnification curve of the production grid runner
(scan_xiE_ptE.grid_kwargs, store_curves on) is computed for an orientation
(alpha, i, phi) and for

  redundancy : (alpha + pi, i, phi + pi)   same orbit on the sky
  symmetry   : (-alpha, i, pi - phi)       mirror image, time reversed

With tau = (t - t0)/tE and M = diag(-1, 1), the model of Section 2 gives
u'(tau) = u(tau) for the redundancy and u'(tau) = M u(-tau) for the symmetry, so

  redundancy : A'(t) = A(t)
  symmetry   : A'(t0 + tau) = A(t0 - tau)

The time grid is symmetric about t0, so the time reversal is the reversed array.
Only the true curves are compared; the PSPL fits that the runner also performs
are not used (equal D would not show that the curves are equal).

Usage (repository root):
    python binary_source/validation/check_orientation_symmetry.py [--geo 1 5] [--pte 1 6 100]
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

from degeneracy_fit import run_grid_and_save_npz_kepler  # noqa: E402
from scan_xiE_ptE import geometries, grid_kwargs  # noqa: E402

CASES = [  # (u0, xi_rel, (q_M, q_f))
    (0.3, 0.06, (0.5, 0.05)),
    (0.01, 0.14, (0.8, 0.3)),
    (1.0, 0.3, (1.0, 1.0)),
    (0.3, 0.3, (0.5, 0.0)),   # one luminous source: no static-pair fit
]
ap = argparse.ArgumentParser()
ap.add_argument("--geo", type=int, nargs="+", default=(1, 5),
                help="rows of scan_xiE_ptE.geometries(24)")
ap.add_argument("--pte", type=float, nargs="+", default=(1.0, 6.0, 100.0))
args = ap.parse_args()
pte = np.asarray(args.pte)
G = geometries(24)
TWO_PI = 2.0 * np.pi


def partners(theta, phi, inc):
    return {"original": (theta, phi, inc),
            "redundancy": ((theta + np.pi) % TWO_PI, (phi + np.pi) % TWO_PI, inc),
            "symmetry": ((-theta) % TWO_PI, (np.pi - phi) % TWO_PI, inc)}


def run(tmp, tag, u0, xi, q_pair, geom):
    """True magnification curves (one row per P/tE) and the time grid."""
    out = Path(tmp) / f"{tag}.npz"
    kw = grid_kwargs(u0, xi, geom, pte, q_pair, static_pair=False, store_curves=True)
    run_grid_and_save_npz_kepler(out_npz_path=str(out), **kw)
    with np.load(out, allow_pickle=False) as z:
        return np.asarray(z["A_truth_grid"], dtype=float), np.asarray(kw["t"], dtype=float)


worst = {"redundancy": 0.0, "symmetry": 0.0}
with tempfile.TemporaryDirectory() as tmp:
    for u0, xi, q_pair in CASES:
        for g in args.geo:
            th, ph, inc = G[g]
            curves = {name: run(tmp, f"u{u0:g}_x{xi:g}_g{g}_{name}", u0, xi, q_pair, geom)
                      for name, geom in partners(th, ph, inc).items()}
            A, t = curves["original"]
            assert np.allclose(t - t.mean(), -(t[::-1] - t.mean()), rtol=0, atol=1e-9)
            print(f"\nu0={u0:g} xi_rel={xi:g} (q_M, q_f)={q_pair} orientation {g}: "
                  f"(alpha, phi, i)=({th:.3f}, {ph:.3f}, {inc:.3f})")
            for j, pt in enumerate(pte):
                dev = np.max(np.abs(A[j] - 1.0))          # size of the event
                diff = {"redundancy": np.max(np.abs(curves["redundancy"][0][j] - A[j])),
                        "symmetry": np.max(np.abs(curves["symmetry"][0][j][::-1] - A[j]))}
                for name, d in diff.items():
                    worst[name] = max(worst[name], d / dev)
                print(f"  P/tE={pt:<6g} max|A-1|={dev:.3e}   "
                      f"redundancy max|A'(t)-A(t)|={diff['redundancy']:.1e}   "
                      f"symmetry max|A'(t0+tau)-A(t0-tau)|={diff['symmetry']:.1e}")

print(f"\nlargest difference relative to max|A-1|: redundancy {worst['redundancy']:.1e}, "
      f"symmetry {worst['symmetry']:.1e}")

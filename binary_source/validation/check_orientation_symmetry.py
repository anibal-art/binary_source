#!/usr/bin/env python3
"""
Equivalent orientations of the circular xallarap (pyLIMA): for each case, the
production grid runner (scan_xiE_ptE.grid_kwargs, static pair on) is run for an
orientation (alpha, i, phi) and for

  redundancy : (alpha + pi, i, phi + pi)   same orbit on the sky
  symmetry   : (-alpha, i, pi - phi)       mirror image, time reversed

Expected: D, D_ORB, D_STATIC_PAIR, DTE, DU0 equal in the three runs; DT0 equal for
the redundancy and of opposite sign for the symmetry (up to the fit tolerance).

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
KEYS = ("D", "D_ORB", "D_STATIC_PAIR", "DTE", "DU0", "DT0")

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
    out = Path(tmp) / f"{tag}.npz"
    run_grid_and_save_npz_kepler(out_npz_path=str(out),
                                 **grid_kwargs(u0, xi, geom, pte, q_pair,
                                               static_pair=q_pair[1] > 0.0))
    with np.load(out, allow_pickle=False) as z:
        return {k: np.asarray(z[k], dtype=float) for k in keys_for(q_pair) + ("SUCCESS",)}


def keys_for(q_pair):
    return KEYS if q_pair[1] > 0.0 else tuple(k for k in KEYS
                                              if k not in ("D_ORB", "D_STATIC_PAIR"))


worst = {"redundancy": 0.0, "symmetry": 0.0}
with tempfile.TemporaryDirectory() as tmp:
    for u0, xi, q_pair in CASES:
        for g in args.geo:
            th, ph, inc = G[g]
            res = {name: run(tmp, f"u{u0:g}_x{xi:g}_g{g}_{name}", u0, xi, q_pair, geom)
                   for name, geom in partners(th, ph, inc).items()}
            print(f"\nu0={u0:g} xi_rel={xi:g} (q_M, q_f)={q_pair} orientation {g}: "
                  f"(alpha, phi, i)=({th:.3f}, {ph:.3f}, {inc:.3f})")
            ok = np.all([res[n]["SUCCESS"] for n in res], axis=0).astype(bool)
            for j, pt in enumerate(pte):
                if not ok[j]:
                    print(f"  P/tE={pt:g}: a fit failed, skipped")
                    continue
                line = [f"  P/tE={pt:<6g}"]
                for k in keys_for(q_pair):
                    a = res["original"][k][j]
                    for name, sign in (("redundancy", 1.0), ("symmetry",
                                                             -1.0 if k == "DT0" else 1.0)):
                        b = sign * res[name][k][j]
                        rel = abs(a - b) / max(abs(a), 1e-12)
                        worst[name] = max(worst[name], rel)
                    line.append(f"{k}={a:.4e}")
                print(" ".join(line))
                for name in ("redundancy", "symmetry"):
                    diffs = []
                    for k in keys_for(q_pair):
                        a = res["original"][k][j]
                        b = (-1.0 if (name == "symmetry" and k == "DT0") else 1.0) \
                            * res[name][k][j]
                        diffs.append(f"{k} {abs(a - b) / max(abs(a), 1e-12):.1e}")
                    print(f"      {name:10s}: " + "  ".join(diffs))

print(f"\nlargest relative difference: redundancy {worst['redundancy']:.1e}, "
      f"symmetry {worst['symmetry']:.1e}")

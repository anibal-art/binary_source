#!/usr/bin/env python3
"""
Thresholds of the test statistic T under H0, compared with the H0 realizations.

Reads the per-node JSON files written by binary_source/analysis/lrt_gross_vitells.py
(one node per u0, F146, blend ratio; each with the realizations T and the Gross-Vitells
parameters k_local, N(c0), k_N, N0_fit, c0). For every node it prints the 5% critical
value from the realizations, from Gross-Vitells with k_local and with k_N, and from Wilks
chi2_5, the fraction of realizations above the Wilks value, and the 3-sigma critical
values of the two Gross-Vitells versions.

Pooled test: for alpha = 5%, 1% and 3 sigma (1.35e-3), the fraction of all realizations,
over all nodes, above each node's critical value, for each method, with its 68% Wilson
interval. A method that gives the right false-positive probability gives alpha.

Usage (repository root):
    python binary_source/validation/check_h0_thresholds.py results/roman_lrt/gv_sec6_h0_final
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from binary_source.analysis.lrt_gross_vitells import gv_quantile, wilson  # noqa: E402

ALPHAS = (0.05, 0.01, 1.35e-3)
K_WILKS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--pattern", default="gross_vitells_h0_*.json")
    args = ap.parse_args()
    files = sorted(args.directory.glob(args.pattern))
    assert files, f"no {args.pattern} in {args.directory}"

    rows = []
    print(f"{'node':32s} {'n':>3s} {'k_loc':>5s} {'k_N':>5s} | 5%: {'emp':>5s} {'GVloc':>5s} "
          f"{'GV_kN':>5s} {'Wilks':>5s} | P(T>W) | 3s: {'GVloc':>5s} {'GV_kN':>5s}")
    for f in files:
        o = json.loads(f.read_text())
        if "T" not in o:
            continue
        T = np.asarray(o["T"], float)
        c0 = float(o.get("c0", 1.0))
        crit = {}
        for a in ALPHAS:
            crit[a] = {"GV k_local": gv_quantile(a, o["N_c0"], o["k_local"], c0),
                       "GV k_N": gv_quantile(a, o["N0_fit"], o["k_N"], c0),
                       "Wilks": float(stats.chi2.isf(a, K_WILKS))}
        emp05 = float(np.quantile(T, 0.95))
        w05 = crit[0.05]["Wilks"]
        print(f"{str(o.get('config_id', f.stem)):32s} {len(T):3d} {o['k_local']:5.2f} "
              f"{o['k_N']:5.2f} | {emp05:9.2f} {crit[0.05]['GV k_local']:5.2f} "
              f"{crit[0.05]['GV k_N']:5.2f} {w05:5.2f} | {np.mean(T > w05):6.3f} | "
              f"{crit[1.35e-3]['GV k_local']:9.2f} {crit[1.35e-3]['GV k_N']:5.2f}")
        rows.append((T, crit))

    n_all = sum(len(T) for T, _ in rows)
    print(f"\npooled over {len(rows)} nodes, {n_all} realizations: fraction above each "
          f"node's critical value [68% Wilson]")
    for a in ALPHAS:
        line = f"  alpha = {a:g} (expected {a * n_all:.1f} above):"
        for m in ("GV k_local", "GV k_N", "Wilks"):
            k = int(sum(np.sum(T > c[a][m]) for T, c in rows))
            lo, hi = wilson(k, n_all)
            line += f"  {m}: {k} = {k / n_all:.4f} [{lo:.4f}, {hi:.4f}]"
        print(line)


if __name__ == "__main__":
    main()

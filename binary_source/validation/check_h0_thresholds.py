#!/usr/bin/env python3
"""
Thresholds of the test statistic T under H0, compared with the H0 realizations.

Reads the per-node JSON files written by binary_source/analysis/lrt_gross_vitells.py
(one node per u0, F146, blend ratio; each with the realizations T and the Gross-Vitells
parameters k_local, N(c0), k_N, N0_fit, c0). For every node it prints the 5% critical
value from the realizations, from Gross-Vitells with k_local and with k_N, and from Wilks
chi2_5, the fraction of realizations above the Wilks value, and the 3-sigma critical
values of the two Gross-Vitells versions.

Pooled test: for each nominal alpha, the fraction of all realizations, over all nodes,
above each node's critical value, for each method, with its 68% Wilson interval. A
method that gives the right false-positive probability gives alpha.
load_nodes and pooled_fractions are also used by plot_codes/plot_sec6_validation.py.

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
METHODS = ("GV k_local", "GV k_N", "Wilks")


def load_nodes(directory, pattern="gross_vitells_h0_*.json"):
    """List of the node dicts (with T as an array) of lrt_gross_vitells.py."""
    files = sorted(Path(directory).glob(pattern))
    assert files, f"no {pattern} in {directory}"
    nodes = []
    for f in files:
        o = json.loads(f.read_text())
        if "T" in o:
            o["T"] = np.asarray(o["T"], float)
            o.setdefault("config_id", f.stem)
            nodes.append(o)
    return nodes


def critical_values(o, alpha):
    """Critical value of T at false-positive probability alpha, for each method."""
    c0 = float(o.get("c0", 1.0))
    return {"GV k_local": gv_quantile(alpha, o["N_c0"], o["k_local"], c0),
            "GV k_N": gv_quantile(alpha, o["N0_fit"], o["k_N"], c0),
            "Wilks": float(stats.chi2.isf(alpha, K_WILKS))}


def pooled_fractions(nodes, alphas):
    """{method: array (alpha, n_above, n_total, fraction, wilson_lo, wilson_hi)}."""
    n_all = sum(len(o["T"]) for o in nodes)
    out = {m: [] for m in METHODS}
    crit = [[critical_values(o, a) for a in alphas] for o in nodes]
    for ia, a in enumerate(alphas):
        for m in METHODS:
            k = int(sum(np.sum(o["T"] > crit[io][ia][m]) for io, o in enumerate(nodes)))
            lo, hi = wilson(k, n_all)
            out[m].append((a, k, n_all, k / n_all, lo, hi))
    return {m: np.array(v) for m, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--pattern", default="gross_vitells_h0_*.json")
    args = ap.parse_args()
    nodes = load_nodes(args.directory, args.pattern)

    print(f"{'node':32s} {'n':>3s} {'k_loc':>5s} {'k_N':>5s} | 5%: {'emp':>5s} {'GVloc':>5s} "
          f"{'GV_kN':>5s} {'Wilks':>5s} | P(T>W) | 3s: {'GVloc':>5s} {'GV_kN':>5s}")
    for o in nodes:
        T = o["T"]
        c05, c3s = critical_values(o, 0.05), critical_values(o, 1.35e-3)
        print(f"{str(o['config_id']):32s} {len(T):3d} {o['k_local']:5.2f} {o['k_N']:5.2f} | "
              f"{np.quantile(T, 0.95):9.2f} {c05['GV k_local']:5.2f} {c05['GV k_N']:5.2f} "
              f"{c05['Wilks']:5.2f} | {np.mean(T > c05['Wilks']):6.3f} | "
              f"{c3s['GV k_local']:9.2f} {c3s['GV k_N']:5.2f}")

    pooled = pooled_fractions(nodes, ALPHAS)
    n_all = int(pooled[METHODS[0]][0, 2])
    print(f"\npooled over {len(nodes)} nodes, {n_all} realizations: fraction above each "
          f"node's critical value [68% Wilson]")
    for ia, a in enumerate(ALPHAS):
        line = f"  alpha = {a:g} (expected {a * n_all:.1f} above):"
        for m in METHODS:
            _, k, _, frac, lo, hi = pooled[m][ia]
            line += f"  {m}: {int(k)} = {frac:.4f} [{lo:.4f}, {hi:.4f}]"
        print(line)


if __name__ == "__main__":
    main()

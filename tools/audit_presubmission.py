"""
Read-only audit of the production products behind the manuscript, before
submission.  It reads existing files and writes nothing except its printed
report (redirect it to docs/evidence/).  Run from the repository root on che.

A. Period range of the Roman results against the period search of the test
   (10 - 1e4 d): Asimov grid, D_det nodes (one source and pairs), noisy H1
   validation cells.
B. D_det per (source, g, F146, u0): median and 16-84 percentiles over periods,
   unrounded (Tables 4 and 5).
C. Leave-one-out of k_H1: signed mean, mean absolute and largest error of the
   predicted 3-sigma efficiency, all cells and cells with prediction 0.2-0.8.
D. Bootstrap 16-84 widths of the Gross-Vitells critical values per H0 node.
E. D_static of the best static pair against the period (frontier summaries).
F. Noisy H1 validations available for the pairs.
"""

import csv
import glob
import json
from pathlib import Path

import numpy as np

P_SEARCH = (10.0, 1e4)
TE = 30.0
TWO = "results/final_9d0d874ecdb9/xiE_ptE_maps_u0_0p01_0p3_1_refine2"


def section(title):
    print(f"\n### {title}")


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def period_check(label, P_days):
    P_days = np.asarray(P_days, float)
    out = (P_days < P_SEARCH[0] * (1 - 1e-9)) | (P_days > P_SEARCH[1] * (1 + 1e-9))
    print(f"  {label}: {P_days.size} values, P = {P_days.min():.4g}-{P_days.max():.4g} d, "
          f"outside 10-1e4 d: {int(out.sum())}")


section("A. period range against the search range 10-1e4 d")
A = np.load("results/roman_sec6_asimov_xi_v2/roman_sec6_asimov_xi_paper.npz", allow_pickle=False)
period_check("Asimov grid, one source (P_days)", A["P_days"])
for path in ("results/roman_sec6_final/ddet_dark.csv", "results/roman_sec6_final/ddet_dark_blend.csv",
             "results/roman_sec6_2lum/ddet_lum.csv"):
    rows = read_csv(path)
    period_check(f"D_det nodes, {path}", [float(r["P_over_tE"]) * TE for r in rows])
for path in ["results/roman_sec6_final/validation/cells.json"] + \
        sorted(glob.glob("results/roman_sec6_2lum/validation_cells_q1_f1*.json")):
    if path.endswith("_k_h1.json"):
        continue
    spec = json.loads(Path(path).read_text())
    cells = spec["cells"] if isinstance(spec, dict) and "cells" in spec else spec
    keys = sorted(cells[0].keys())
    pkey = [k for k in keys if k.lower() in ("p_days", "period_days", "p", "period")]
    print(f"  {path}: {len(cells)} cells; keys {keys}")
    if pkey:
        period_check(f"validation cells ({pkey[0]})", [c[pkey[0]] for c in cells])

section("B. D_det over periods, unrounded (median [p16, p84], n periods)")
for path in ("results/roman_sec6_final/ddet_dark.csv", "results/roman_sec6_final/ddet_dark_blend.csv",
             "results/roman_sec6_2lum/ddet_lum.csv"):
    rows = read_csv(path)
    groups = {}
    for r in rows:
        groups.setdefault((r["source"], r["g"], r["F146"], r["u0"]), []).append(
            (float(r["P_over_tE"]), float(r["D_det"])))
    print(f"  {path}")
    for key, v in sorted(groups.items()):
        v = np.array(sorted(v))
        p16, p50, p84 = np.percentile(v[:, 1], [16, 50, 84])
        print(f"    {key[0]:>14} g={key[1]:>3} F146={key[2]} u0={key[3]:<5} | "
              f"{p50:.4e} [{p16:.4e}, {p84:.4e}] n={len(v)} | "
              f"P/tE {v[0, 0]:.3g}-{v[-1, 0]:.3g} | min {v[:, 1].min():.4e} max {v[:, 1].max():.4e}")

section("C. leave-one-out of k_H1")
cands = sorted(set(glob.glob("results/roman_sec6_final/validation/*k_h1*.json")
                   + glob.glob("results/roman_sec6_final/validation/*loo*")
                   + glob.glob("results/roman_sec6_2lum/*k_h1*.json")))
for path in cands:
    r = json.loads(Path(path).read_text()) if path.endswith(".json") else {}
    keys = sorted(r.keys()) if isinstance(r, dict) else type(r).__name__
    print(f"  {path}: keys {keys}")
    if not isinstance(r, dict) or "loo" not in r:
        continue
    loo = r["loo"]
    print(f"  {path}: k_H1 {r['k_h1']:.2f} {r['k_h1_68']}, n_cells {r['n_cells']}, Pearson "
          f"{r['pearson_chi2_k_h1']:.1f}/{r['pearson_dof_k_h1']} (k_H1), "
          f"{r['pearson_chi2_k_local']:.1f}/{r['pearson_dof_k_local']} (k_local), "
          f"3 sigma in-sample {r['pearson_3s']}")
    for tag in ("05", "3s"):
        for name, sel in (("all", loo), ("pred 0.2-0.8", [x for x in loo if 0.2 <= x[f"pred{tag}"] <= 0.8])):
            if not sel:
                continue
            e = np.array([x[f"meas{tag}"] - x[f"pred{tag}"] for x in sel])
            print(f"    {tag:>2} {name:>12}: n={len(e)} signed {e.mean():+.3f} "
                  f"abs {np.abs(e).mean():.3f} max|e| {np.abs(e).max():.3f}")
    for x in loo:
        print(f"      {x['config_id']:>24} lam {x['lambda']:6.2f} k_loo {x['k_loo']:.2f} | "
              f"3s pred {x['pred3s']:.3f} meas {x['meas3s']:.3f}")

section("D. bootstrap 16-84 of the Gross-Vitells critical values per H0 node")
files = sorted(glob.glob("results/roman_lrt/gv_sec6_h0_final/gross_vitells_h0_*.json"))
print(f"  {len(files)} node files; keys of the first: "
      f"{sorted(json.loads(Path(files[0]).read_text()).keys()) if files else None}")
for f in files:
    d = json.loads(Path(f).read_text())
    b = d.get("bootstrap_16_84", {})
    parts = []
    for key in sorted(b):
        v = b[key]
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            parts.append(f"{key} [{v[0]:.2f}, {v[1]:.2f}]")
        else:
            parts.append(f"{key} {json.dumps(v)[:160]}")
    c3 = d.get("c_crit_extra", {}).get("0.00135", {}).get("gv_klocal")
    print(f"  {Path(f).stem}: k_local {d.get('k_local', float('nan')):.2f} N_c0 "
          f"{d.get('N_c0', float('nan')):.2f} c05 {d.get('c_crit_gv_klocal', float('nan')):.2f} "
          f"c3s {c3 if c3 is None else round(c3, 2)} | " + "; ".join(parts))

section("E. D_static of the best static pair against the period")
for path in sorted(glob.glob(f"{TWO}_qM*_xs4_g32_sobol_sp/summary_xiE_ptE.npz")):
    F = np.load(path, allow_pickle=False)
    if "D_static_pair_all" not in F.files:
        print(f"  {path}: no D_static_pair_all")
        continue
    xs, pte, u0s = F["xi_rel"], F["P_over_tE"], F["u0"]
    print(f"  {path}: q_M {float(F['q_mass_used']):g} q_f {float(F['q_flux_used']):g}")
    for k, u0 in enumerate(u0s):
        Ds = F["D_static_pair_all"][k][:, 1:, :]                  # (xi, geo, P), row 0 = reference
        med = np.nanmedian(Ds, axis=1)                             # (xi, P)
        short, long_ = pte <= 1.0, pte >= 30.0
        for i, x in enumerate(xs):
            if x > u0 * (1 + 1e-9) or not np.isfinite(med[i]).any():
                continue
            m = med[i]
            print(f"    u0={u0:g} xi_rel={x:.3g}: median D_static P/tE<=1 {np.nanmedian(m[short]):.3e}, "
                  f">=30 {np.nanmedian(m[long_]):.3e}, max/min over P {np.nanmax(m) / np.nanmin(m):.2f}")

section("F. noisy H1 validations available")
for pat in ("results/roman_lrt/sec6_h1_validation*", "results/roman_sec6_2lum/validation_cells*"):
    for p in sorted(glob.glob(pat)):
        print(f"  {p}")

# Roman results: index

Where each Roman result lives, what produced it, and whether the paper uses it.
Paths are relative to the repository root on che
(`/share/storage3/rubin/microlensing/romanrubin/binary_source`). Do not run `find`
over `results/`: the map directories hold hundreds of thousands of files; use
`ls -f` on the directories listed here.

## Used by the paper (one luminous source: Section 4, Appendix D, Figure 3)

| Quantity | Path | Produced by |
|---|---|---|
| H0 calibration of the test statistic T (Gross-Vitells), per node (u0, F146, g) | `results/roman_lrt/gv_sec6_h0_final/` (one JSON per node `gross_vitells_h0_tE30_te30_m<F146>_u0<i>_pi0.json` with T, N_c0, k_local, c0 and the critical values; `gross_vitells_validation.json`) | `binary_source/analysis/lrt_gross_vitells.py --group-by-config --extra-alphas 0.00135 ...` on the H0 omega profiles |
| Asimov noncentrality lambda on the (xi_E, P/tE) grid, u0 = 0.01, 0.1, 0.3, 1, F146 = 19, 21, 23, g = 0, 1, 4, 24 random orientations | `results/roman_sec6_asimov_xi_v2/roman_sec6_asimov_xi_paper.npz` | `binary_source/analysis/roman_sec6_asimov_cells.py --grid xiPpaper --summarize` |
| Noisy H1 validation of the noncentral chi2 power; k_H1 = 6.21 | `results/roman_sec6_final/validation/` (`cells.json`, `cells_result.csv` with `c_3sigma`, `cells_k_h1.json`); the profiles are in `results/roman_lrt/sec6_h1_validation_v1/`, whose `cells_result.csv` is an earlier version without `c_3sigma` (do not use it for the figures) | `roman_sec6_power.py --select-validation`, then `--validate` (README, Section 6) |
| Detection efficiency (3 sigma, 5%) on the (xi_E, P/tE) grid | `results/roman_sec6_final/sec6_power_xi_kh1.npz`, `sec6_power_xi_kh1_boundary.csv` | `roman_sec6_power.py --k-h1 6.21` with the two inputs above |
| D_det (intrinsic D on the efficiency-0.5 contour), g = 0 and blended | `results/roman_sec6_final/ddet_dark.csv`, `ddet_dark_blend.csv` | `roman_sec6_power.py --ddet` (with the intrinsic summary `results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2/summary_xiE_ptE.npz`) |
| Validation figure | `results/roman_sec6_final/figures/sec6_validation.{pdf,png}` | `binary_source/plot_codes/plot_sec6_validation.py --cells results/roman_sec6_final/validation/cells.json` |
| Calibration figure (Appendix D) | `figures/release/roman_calibration.{pdf,png}` | `plot_sec6_validation.py --cells results/roman_sec6_final/validation/cells.json --h0-json results/roman_lrt/gv_sec6_h0_final/gross_vitells_h0_tE30_te30_m21_u04_pi0.json --power results/roman_sec6_final/sec6_power_xi_kh1.npz --summary <intrinsic summary>` |

Numbers quoted in the manuscript from these files: docs/two_luminous_frontier_log.md,
section 6.

## Not used by the paper

| Path | What it is |
|---|---|
| `results/roman_sec6_final/sec6_power_kh1*.npz`, `_nodes.csv`, `_table.csv` (also `_v2`) | power on the (u0, P) grid, not the (xi_E, P/tE) maps |
| `results/roman_sec6_asimov_xi_v1`, `results/roman_sec6_asimov_v1` | earlier Asimov grids (README: do not use `xi_v1` for the paper) |
| `results/roman_lrt/gv_sec6_h0_v1`, `gv_sec6_h0_u6_v1`, `gv_sec6_h0_v1_validation` | H0 runs whose events feed `gv_sec6_h0_final` and its validation (to confirm) |
| `results/roman_lrt/gv_axes_*`, `gv_pilot_*`, `test_a_pilot_v1` | pilots |
| `results/roman_sec6_asimov_tE` | test of the dependence on tE (to confirm) |
| `results/roman_lrt/gv_sec6_h0_lum_v1`, `_v2`, `sec6_h1_validation_lum_v1`, `_v2`, `results/roman_sec6_2lum`, `results/roman_sec6_asimov_2lum_v1` | two luminous sources (README, "Section 6, two luminous sources"); not in the paper |

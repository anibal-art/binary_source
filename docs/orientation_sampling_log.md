# Orientation sampling of the D maps: checks and convergence

Record of the checks made in December 2026 on how the D maps sample the orbital
angles, and of the runs that replace the random orientations by a grid. Repository
paths are relative to the repository root; on che the root is
`/share/storage3/rubin/microlensing/romanrubin/binary_source` (also mounted as
`/export/storage3/...`). `results/` is not tracked by git: the result directories
below exist only on che.

## 1. The three angles

The projected circular orbit of the luminous star is
s(t) = (cos Ω, sin i sin Ω), Ω = 2π(t − t0)/P + φ, rotated by R(−α).

- i: shape of the projected ellipse (|sin i| = 1 face-on, sin i = 0 edge-on); the sign
  of sin i is the sense of rotation. In this convention sin i plays the role of
  cos i of the standard inclination.
- α: angle between the major axis of the projected ellipse and the lens-source
  relative motion.
- φ: orbital phase at t0 (not an orientation).

Assumption behind the spacing: orbital axes oriented at random, t0 unrelated to the
orbit, and the lens-source motion unrelated to the pair. Then intervals of equal size
in α, in φ and in sin i (not in i) contain the same number of orbits.

## 2. Symmetries at fixed u0

- (α + π, φ + π, i): identical light curve.
- (−α, π − φ, i): light curve reversed in time, A′(t0 + τ) = A(t0 − τ); D, ΔtE, Δu0
  are unchanged, Δt0 changes sign.
- i and π − i: identical (i enters only through sin i).
- i → −i is not a symmetry: it is equivalent to u0 → −u0.
- Face-on (|sin i| = 1): only φ ∓ α matters (analytic; not yet checked in pyLIMA).

Checked on the true light curves (no fits) with
`binary_source/validation/check_orientation_symmetry.py`, commit `d47e401`: both
differences exactly 0 (float32 curves) for 4 cases × geometries 1 and 5 ×
P/tE = 1, 6, 100, including q_f = 0 and a case with q_f > 0. The same transformations
apply to both sources, so the symmetries hold with two luminous sources.

Reduced domain: α ∈ [0, π/2), φ ∈ [0, 2π), sin i ∈ [−1, 1]. Signed Δt0 must not be
summarised over the reduced domain (the mirror pairs give ±Δt0); |Δt0| or per-
orientation comparisons are safe. The bias figure (`plot_xiE_ptE_maps.py --biases`)
uses |ΔtE| and |Δu0| and compares signed Δt0 orientation by orientation, so it is
unaffected.

## 3. Orientations used before this check

| Product | Orientations | Result directory |
|---|---|---|
| One luminous source maps (Figs. 3, 4) | 24 random, full domain, seed 20261030, plus the reference | `results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2` |
| Two luminous sources, background maps (Figs. 5, 8) | 32 scrambled Sobol, reduced domain | `results/final_9d0d874ecdb9/xiE_ptE_maps_u0_0p01_0p3_1_refine2_qM*_g32_sobol` |
| Two luminous sources, frontier (Figs. 5, 6, 8) | 32 Sobol, static pair | `results/final_9d0d874ecdb9/..._qM*_xs4_g32_sobol_sp` |
| (q_M, q_f) plane (Fig. 7) | 24 random (`BINARY_SOURCE_QMQF_NGEO=24`) | `results/final_822fc3b6ad03/qmass_qflux_tE30_n60_geo24` |
| q_M, q_f scans, default | only the reference orientation (`N_QMQF_GEO = 0`) | `run_final_scans.py` |
| Roman catalog (not in the paper now) | own Latin hypercube, `marginalized_geometries` | `catalogs/roman_bspl_lrt_v1/build_h1_bspl_catalog.py` |

The reference orientation (row 0 of `geometries`) is (α, φ, i) = (0, 0, π/2), face-on.

## 4. Checks of the 24 random orientations (one luminous source)

Script: `binary_source/validation/check_orientation_sampling.py` (read-only; reads a
`summary_xiE_ptE.npz`). Summary:
`results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2/summary_xiE_ptE.npz`.

Coverage (part 1), after folding into the reduced domain:
- centred L2 discrepancy 0.0180; random isotropic sets of 24: median 0.0263,
  16–84% 0.0171–0.0400; percentile 18.
- KS p: α 0.76, φ 0.79, sin i 0.15. Halves: α 14/10, φ 13/11, sin i 7/17.

Contours (part 2), median over P/tE of 16–84% widths, dex of ξ:

| u0 | D | P/tE with contour | among orientations (max) | median map, bootstrap (max) |
|---|---|---|---|---|
| 0.01 | 1e-2 | 31/79 | 0.304 (0.922) | 0.081 (0.291) |
| 0.01 | 1e-3 | 37/79 | 0.406 (0.769) | 0.100 (0.174) |
| 0.3 | 1e-2 | 42/79 | 0.343 (0.645) | 0.103 (0.175) |
| 0.3 | 1e-3 | 37/79 | 0.460 (0.670) | 0.134 (0.208) |
| 1 | 1e-2 | 44/79 | 0.365 (0.706) | 0.065 (0.182) |
| 1 | 1e-3 | 40/79 | 0.467 (0.644) | 0.106 (0.206) |

Sign of sin i (part 3): median contour from sin i > 0 (17) minus sin i < 0 (7),
against 500 random splits of the same sizes:

| u0 | D | P/tE | difference median (16–84%) | max | random splits median | P/tE with p < 0.05 |
|---|---|---|---|---|---|---|
| 0.01 | 1e-2 | 29 | −0.006 (−0.046, +0.000) | 0.121 | 0.054 | 0 |
| 0.01 | 1e-3 | 36 | +0.055 (−0.021, +0.137) | 0.156 | 0.075 | 0 |
| 0.3 | 1e-2 | 42 | −0.020 (−0.224, +0.026) | 0.366 | 0.069 | 11 |
| 0.3 | 1e-3 | 36 | +0.116 (−0.165, +0.182) | 0.263 | 0.111 | 5 |
| 1 | 1e-2 | 44 | −0.022 (−0.230, +0.026) | 0.489 | 0.057 | 10 |
| 1 | 1e-3 | 38 | +0.075 (−0.269, +0.175) | 0.466 | 0.091 | 13 |

These part 3 numbers were produced by the working-tree version of the script of
2026-12-26 (md5 c90e0124f82f3ffc200a99fa0a4fb234), in which part 3 continued the random
generator of part 2. The committed version (`e3e9037`) gives part 3 its own seed, so a
rerun gives slightly different p-values; parts 1 and 2 are unchanged.

Conclusions: the 24 orientations are not clustered, and the median contour is known to
~0.1 dex; but the sense of rotation (sign of sin i) changes the contour for u0 ≳ 0.3 by
up to ~0.5 dex in some P/tE ranges, and the sample has 17 against 7. A one-angle-at-a-
time regression of log D (an intermediate part 4) was discarded: with 24 points the
three angles vary together and the attribution is not reliable.

Literature on the orientation: Miyazaki et al. 2021 fix the inclination at 45° (results
"hardly dependent" on θ); Poindexter et al. 2005 search phase and inclination in 5°
steps when fitting events; Hu et al. 2024 fit Thiele–Innes elements and, in their
detectability simulation, state only that the orientation and positions "are
randomized". None studies how distinguishability depends on the orientation.

## 5. Decision

All figures of the paper except the light-curve examples are to be remade with one set
of orbital configurations: a cell-centred grid in the reduced domain
(`scan_xiE_ptE.geometries(method="grid")`, `--orientations grid --grid Nα Nφ Nsini`),
nodes evenly spaced in α, φ and sin i, an even number of sin i nodes (balanced sense of rotation), no node on
the domain boundary. Its size is set by convergence between successive grids.

## 6. Convergence runs (one luminous source)

Commit `e3e9037085bd` (clean tree), from `binary_source/scan_codes`:

    sbatch -c 128 scan_xiE_ptE.slurm --u0 0.01 0.3 1 --refine 2 --orientations grid --grid NA NP NS --workers 128

| Grid | Configurations | Job | Result directory (`results/final_e3e9037085bd/`) | Status |
|---|---|---|---|---|
| 2 × 4 × 4 | 32 | 119937 | `xiE_ptE_maps_u0_0p01_0p3_1_refine2_grid2x4x4` | done |
| 3 × 6 × 6 | 108 | 119938 | `xiE_ptE_maps_u0_0p01_0p3_1_refine2_grid3x6x6` | done |
| 4 × 8 × 8 | 256 | 119946 | `xiE_ptE_maps_u0_0p01_0p3_1_refine2_grid4x8x8` | submitted 2026-12-28 |

Logs: `binary_source/scan_codes/xiE_ptE_<job>.log`. Cost estimate (job 119933,
`--estimate`, dirty tree, output in
`results/final_26ea45acf789_dirty/..._grid2x4x4_estimate`, disposable): 38.4 s per task
of 79 fits; 83.4 CPU-h, 0.7 h with 128 workers for 2 × 4 × 4. The 2 × 4 × 4 and
3 × 6 × 6 runs finished within ~3.5 h of submission. Earlier estimate for 4 × 8 × 8
(dirty tree): 57.5 s per task, 972 CPU-h, 7.6 h with 128 workers.

Comparison (part 4 of `check_orientation_sampling.py`, `--compare`): for each u0, level
and percentile map (16, 50, 84), the contour in log10 ξ from both summaries; grid step
in ξ 0.045 dex (`--refine 2`).

    F=$(ls -d results/final_e3e9037*/ | head -1)
    python binary_source/validation/check_orientation_sampling.py --parts 1 \
        --summary ${F}xiE_ptE_maps_u0_0p01_0p3_1_refine2_grid2x4x4/summary_xiE_ptE.npz \
        --compare ${F}xiE_ptE_maps_u0_0p01_0p3_1_refine2_grid3x6x6/summary_xiE_ptE.npz

Coverage of 2 × 4 × 4: 16/16 in each half of each coordinate; discrepancy percentile 94
and KS p = 0.03 for α reflect the two-valued α marginal, not clustering.

2 × 4 × 4 against 3 × 6 × 6, |difference| in dex of ξ:

| u0 | percentile | D | P/tE | median | max (at P/tE) | > 1 step |
|---|---|---|---|---|---|---|
| 0.01 | 50 | 1e-2 | 30 | 0.021 | 0.142 (8.19) | 5 |
| 0.01 | 50 | 1e-3 | 35 | 0.038 | 0.077 (4.54) | 15 |
| 0.01 | 16 | 1e-2 | 24 | 0.092 | 0.251 (4.03) | 21 |
| 0.01 | 16 | 1e-3 | 30 | 0.052 | 0.418 (18.7) | 17 |
| 0.01 | 84 | 1e-2 | 39 | 0.015 | 0.027 (1.57) | 0 |
| 0.01 | 84 | 1e-3 | 38 | 0.028 | 0.041 (4.54) | 0 |
| 0.3 | 50 | 1e-2 | 41 | 0.023 | 0.072 (33.8) | 1 |
| 0.3 | 50 | 1e-3 | 39 | 0.026 | 0.056 (5.74) | 3 |
| 0.3 | 16 | 1e-2 | 31 | 0.037 | 0.189 (10.4) | 10 |
| 0.3 | 16 | 1e-3 | 37 | 0.054 | 0.104 (21.1) | 20 |
| 0.3 | 84 | 1e-2 | 44 | 0.013 | 0.042 (10.4) | 0 |
| 0.3 | 84 | 1e-3 | 37 | 0.025 | 0.041 (30) | 0 |
| 1 | 50 | 1e-2 | 44 | 0.014 | 0.060 (7.27) | 6 |
| 1 | 50 | 1e-3 | 40 | 0.019 | 0.069 (8.19) | 7 |
| 1 | 16 | 1e-2 | 36 | 0.042 | 0.370 (18.7) | 17 |
| 1 | 16 | 1e-3 | 48 | 0.054 | 0.164 (33.8) | 30 |
| 1 | 84 | 1e-2 | 46 | 0.010 | 0.055 (23.7) | 4 |
| 1 | 84 | 1e-3 | 38 | 0.024 | 0.041 (77.2) | 0 |

Reading: median and 84th percentile nearly converged at 2 × 4 × 4; the 16th percentile
(the configurations closest to a PSPL) is not. The comparison mostly measures the error
of the coarser grid.

Next: compare 3 × 6 × 6 with 4 × 8 × 8 (`--parts "" --summary ..._grid3x6x6/... --compare
..._grid4x8x8/...`). If the 50th and 16th percentile contours agree within one ξ step in
nearly all P/tE, use 3 × 6 × 6 for every section (median and 16–84% band); otherwise use
4 × 8 × 8.

## 7. Pending

- Result of 3 × 6 × 6 against 4 × 8 × 8; choice of grid.
- `--band` option in `plot_xiE_ptE_maps_physical.py` (16–84% band of each contour), to
  judge whether the figure stays readable.
- One single source of orientations for all scans (`run_final_scans.py` for the
  (q_M, q_f) plane included); named limiting configurations (face-on in each sense,
  edge-on along and across the motion), each averaged over φ.
- Convergence check on one two-luminous pair before running the four pairs and the
  frontier.
- Regenerate Figs. 3–8 with `reproduce_paper.sh` pointed at the new summaries and check
  the numbers quoted in the text.
- Rewrite the orientation paragraph of Sec. 3.

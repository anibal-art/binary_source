# Two luminous sources: transition period P* and related changes (Dec 2026)

Record of the code changes, checks, runs and decisions behind the restructured
Section 5 (two luminous sources) and the Roman calibration of D. Paths are relative
to the repository root on CHE (`/share/storage3/rubin/microlensing/romanrubin/binary_source`).

## 1. Method

- For each BSPL light curve (two luminous sources), the best **static configuration
  of the true pair** is fitted: the two sources with the true flux ratio q_f and the
  true projected separation at t0, frozen during the event; t0, u0, tE and the
  orientation of the separation are free (pyLIMA `double_source = "Static"`,
  `degeneracy_fit.fit_static_pair`).
- `D_orb = D(BSPL, best static pair)` (orbital motion);
  `D_static = D(best static pair, its best PSPL)` (presence of two sources).
- **Transition period P\***: first downward crossing of D_orb/D_static = 1 in P/tE,
  log-log interpolation (`plot_xiE_ptE_maps.static_pair_pstar`).
- Results that depended on the Han & Gould expansion (D ∝ ξ, D ∝ ξ², the long-period
  floor C(u0) η(1−η) ξ², the two-term formula, the asymptote-crossing P\*) are no
  longer used; the expansion is kept only as a motivation in the text.

## 2. Code changes

| Commit | Change |
|---|---|
| eeefece | grid runner fits the static pair (`--static-pair`): D_ORB, D_STATIC_PAIR |
| be7dca7 | frontier figures (`--frontier-figure`, `--frontier-diagnostic`); cases figure with the static pair |
| f29bac0 | **point-lens models from pyLIMA**: `pspl_magnification` and `static_pair_magnification` call pyLIMA (`pylima_model`, `pylima_vector`, `pylima_magnification`); hand-written copies removed from `intrinsic_fit_tools`, `plot_lightcurve_examples`, `validate_intrinsic_multistart_time_resolution`; new `validation/check_pylima_models.py` |
| 4687659 | `plot_xirel_ptE_two_luminous.py --frontier`: P\* over the two-luminous D maps |
| b336b53 | `scan_xiE_ptE.grid_kwargs()` (arguments of one task, used by `worker`); new `validation/check_small_u0_valley.py` |
| dbb06bf | new `validation/check_orientation_symmetry.py` |
| 9d0d874 | `scan_xiE_ptE --orientations sobol` (reduced domain) and `--shard K N` |

Pending patches (not yet applied when this note was written): P\* style on the maps
(black, dashed 16–84%, faint beyond ξ_rel = u0, triangles below the grid);
`summarize()` with a thread pool and progress; parallel version of
`check_orientation_symmetry.py`.

## 3. Checks

| Check | Script | Result |
|---|---|---|
| pyLIMA vs former hand-written models | `validation/check_pylima_models.py` on `final_eeefece80bc1/..._qM0p8_qf0p3_xs8_g8_sp/u0_01/xi_005_geo_000.npz` | largest relative difference in D, D_ORB, D_STATIC_PAIR: 5.8e-9; stored results unchanged |
| D map at u0 = 0.01, (0.5, 0.05) | `validation/check_small_u0_valley.py` | no valley: median D in P/tE = 2–20 within 5% of the long-period value; no failed fits there; D, D_orb, D_static unchanged with 4× epochs and with 7 starting points; the irregular D = 1e-2 contour comes from the median of a nearly flat surface (each orientation varies by up to a factor 2 with P, in different directions) |
| Orientation equivalences | `validation/check_orientation_symmetry.py` | (α+π, φ+π, i) ≡ (α, φ, i): differences ≤ 1.3e-7. (−α, π−φ, i): D exact (1e-15), DTE, DU0 ~1e-8, DT0 changes sign; D_orb, D_static differ ≤ 3.8e-3 (fit tolerance, largest where one is ≪ the other). The orientation domain is reduced to 0 ≤ α < π/2 |

## 4. Runs

| Run | Command (from `binary_source/scan_codes`) | Output (`results/`) |
|---|---|---|
| Frontier, 8 random orientations (superseded) | `scan_xiE_ptE.slurm --u0 0.01 0.3 1 --refine 2 --xi-step 8 --n-geo 8 --static-pair --qM .. --qf ..` | `final_eeefece80bc1/..._xs8_g8_sp` |
| **Frontier, 32 Sobol** | `... --refine 2 --xi-step 4 --static-pair --n-geo 32 --orientations sobol --qM .. --qf .. --shard K 3` (12 jobs) | `final_9d0d874ecdb9/xiE_ptE_maps_u0_0p01_0p3_1_refine2_qM*_xs4_g32_sobol_sp` |
| **Background D maps, 32 Sobol** | `sbatch -c 128 scan_xiE_ptE.slurm --u0 0.01 0.3 1 --refine 2 --n-geo 32 --orientations sobol --qM .. --qf .. --workers 128` | `final_9d0d874ecdb9/xiE_ptE_maps_u0_0p01_0p3_1_refine2_qM*_g32_sobol` |
| Former background maps (24 random) | — | `final_e98901c85f7a/xiE_ptE_maps_u0_0p01_0p3_1_refine2_qM*` |
| One luminous source (24 random) | — | `final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2` |

Pairs (q_M, q_f): (0.5, 0.05), (0.8, 0.3), (0.5, 0.5), (1, 1).

Timing: with the PSPL fit through pyLIMA, a frontier task (79 periods, static pair)
takes ~650 s (~270 s with the former hand-written PSPL); a background-map task was
estimated at 29 s from 4 tasks, but the full runs took 2.5–3 times longer with 128
workers per node (73–110 min per pair). Causes: pyLIMA overhead per evaluation of the
PSPL fit, 33 instead of 25 orientations, and possibly 128 processes on shared cores.
A profile of one task is pending.

## 5. Results (32 Sobol orientations)

- Moving centroid, u0 = 0.3, (0.5, 0.05): P\*/tE = 154, 43, 17, 9.7, 3.8 at
  ξ_rel = 0.001, 0.012, 0.062, 0.14, 0.33 (8 random orientations: 140, 40, 17, 8.6,
  3.5). Slope −0.51; ratio (0.5, 0.05)/(0.8, 0.3) = 2.30; u0 = 1 / u0 = 0.3 ≈ 3.1.
- q_f = q_M: P\*/tE ≈ 1.9 (u0 = 0.3) and ≈ 8 (u0 = 1), independent of ξ_rel for
  ξ_rel ≲ u0; 16–84% among orientations 0.9–5 and 3.5–19. With 8 random orientations
  the medians were 2.9 and 11.7 (not determined with so few orientations).
- u0 = 0.01: P\* ≲ 2 tE for ξ_rel ≲ 0.3 and all pairs; P\* < 0.3 tE for q_f = q_M and
  ξ_rel ≲ 0.01.
- D_orb/D_static at P/tE = 3000: ~1e-3 (u0 = 0.3), ~4e-3 (u0 = 1), ~4e-5 (u0 = 0.01).
- Over the maps, P\* passes through the points where the D contours change from
  following the one-luminous-source prediction to vertical (u0 ≥ 0.3), and along the
  diagonal D = 1e-2 contour for u0 = 0.01.

## 6. Roman calibration of D (one luminous source)

Existing results, no new runs:
`results/roman_sec6_asimov_xi_v2/roman_sec6_asimov_xi_paper.npz` (Asimov Δχ², u0 =
0.01, 0.1, 0.3, 1; F146 = 19, 21, 23; g = 0, 1, 4; 24 random orientations),
`results/roman_sec6_final/sec6_power_xi_kh1.npz` (power, k_H1 = 6.21),
`results/roman_lrt/gv_sec6_h0_final` (H0 thresholds),
`results/roman_sec6_final/ddet_dark.csv`, `ddet_dark_blend.csv`
(`roman_sec6_power.py --ddet`).

D_det = intrinsic median D on the Roman contour (efficiency 0.5 at 3σ). Median over
P/tE, g = 0:

| u0 | F146 = 19 | 21 | 23 |
|---|---|---|---|
| 0.01 | 2.8e-5 | 5.8e-5 | 1.8e-4 |
| 0.3 | 2.3e-4 | 6.1e-4 | 1.9e-3 |
| 1 | 1.8e-3 | 4.8e-3 | 1.7e-2 |

Range over P/tE within ±20% for u0 ≤ 0.3, factor 2–3 for u0 = 1. g = 4 raises D_det by
1.5–4. r = √λ / (D_det · SNR) goes from 7.8 (u0 = 0.01, F146 = 19) to 0.35 (u0 = 1):
the relation √Δχ² = D·SNR does not hold for Roman (weights, free fluxes).

Statistics: under H0, T = max over the period of the PSPL/BSPL likelihood ratio is
calibrated by Monte Carlo (50 realizations per node) with a Gross–Vitells tail; Wilks
χ²₅ underestimates the threshold (P(T > 11.07) ≈ 0.15 empirically). Under H1 the
power uses a noncentral χ²_k(λ) with k = k_H1 fitted to noisy H1 realizations. With 50
H0 realizations the 3σ threshold comes from the Gross–Vitells extrapolation;
k_local vs k_N differ by ~15% in c95 (~10% in D_det).

## 7. Manuscript decisions

- Remove expansion-dependent results (Appendix B, C.1, C.3, D_floor, figures
  `photocenter_scaling` and `two_luminous_static_floor`); keep Han & Gould as
  motivation only.
- Section 5: static-pair method, P\* over the maps, cases figure, P\* values above.
- Roman enters Section 4 as a calibration of D (paragraph, table of D_det, D_det
  contour on Figure 3); the statistics (test, H0 calibration, H1 validation, r) go to
  an appendix.
- Pending: tE offsets explained with exact reference lines (barycenter and tangent at
  t0) instead of the first-order formula; one-luminous maps with Sobol orientations;
  robustness to weights A^-1, A^-2 for P\*; cases figure with u0 of star 1.

## 8. Notes on running

- The output directory is `results/final_<commit>/...`. After a new commit,
  `--summarize` must be given the directory of the run with `--directory`;
  otherwise it reads an empty directory of the new commit (all files missing).
  On 2026-12-07 this produced empty summaries in `results/final_f8242a45a2a4/`
  (removed); the background maps are in `results/final_9d0d874ecdb9/`.
- `summarize()` reads the files with 32 threads and prints progress every 500 files
  (commit f8242a4).

## 9. P* drawing on the two-luminous maps

- `plot_xirel_ptE_two_luminous.py --frontier`: P* in black with a white edge; the
  16-84% spread over orientations as two thin dashed lines; solid for xi_rel <= u0,
  faint beyond; a triangle on the lower edge where the median D_orb/D_static < 1 at
  the shortest period (P* below the grid); the median is drawn only where more than
  half of the orientations cross inside the grid. Legend in 3 columns.
- Commit 936df77 says "P* style" in its message but did not contain it (the patch
  was not in /tmp); the style enters in the following commit.
- Summaries of the background maps, 32 Sobol orientations, all with 0 missing files
  (2026-12-07): `results/final_9d0d874ecdb9/xiE_ptE_maps_u0_0p01_0p3_1_refine2_`
  {`qM0p5_qf0p05`, `qM0p8_qf0p3`, `qM0p5_qf0p5`, `qM1_qf1`}`_g32_sobol/summary_xiE_ptE.npz`.

## 10. Split of the two-luminous figure (2026-12-07)

The 4x3 figure with every layer was too loaded for the main text. Decision:
- Main text, 2x2: pairs (0.5, 0.05) and (1, 1), u0 = 0.3 and 1, `--style minimal`
  (map, two contours with inline labels, one-luminous reference at D = 1e-2, P* as a
  black line cut at xi_rel <= u0). Output `D_xirel_ptE_two_luminous_main`.
- Main text, one row: P*/tE against xi_rel for the four pairs, u0 = 0.3 and 1, with the
  16-84% band (`plot_xiE_ptE_maps.py --frontier-figure --frontier-clean`, the existing
  `frontier_figure`). Output `frontier_pstar_xirel_clean`.
- Appendix: the full 4x3 with `--style light` (no markers or triangles; P* below the
  grid stated in the caption from the console output).
- u0 = 0.01 leaves the main figure: P* lies below the period grid for most xi_rel
  (one sentence in the text).
- Pending: the narrow features of the D = 1e-2 contour at xi_rel > u0 in panels
  (a)-(c) of the 4x3 (diagnostic of the per-orientation fits at those nodes).

## 11. P* figure style and diagnostic of the contour features (2026-12-07)

- `frontier_figure(clean=True)`: Okabe-Ito colours; dashed for the B = eta pairs, which
  share one grey band (envelope of their 16-84%), since their P* coincide; one band per
  pair for B != eta; legend above the panels (it covered the (0.5, 0.05) curve).
- New `validation/check_map_spikes.py` (reads the summary only): failed fits and
  isolated upward outliers along P per orientation, D[j] > 1.5 sqrt(D[j-1] D[j+1]),
  over the whole map; median with and without outliers in a window. Windows checked,
  pair (0.5, 0.05), `final_9d0d874ecdb9`: u0 = 0.3, xi_rel 0.3-1.5, P/tE 5-60 (main
  figure, panel a); u0 = 1, xi_rel 1-3.5, P/tE 100-3000 (panel b); u0 = 0.01,
  xi_rel 0.05-0.5, P/tE 2-15 (appendix, panel a). Results (2026-12-07):
  - Whole map: failed fits 52/199712 at u0 = 0.01, none at 0.3 and 1; isolated outliers
    0.1-0.5%, concentrated at xi_rel > 1.5 and P/tE < 1 (next to the unreachable corner).
  - In the three windows the median without outliers equals the median (changes < 10%,
    and only at D ~ 0.03-0.08, away from the contour). The features do not come from fits.
  - In the three windows the median is ~1e-2 over a broad plateau and not monotonic in
    xi_rel (u0 = 1, P/tE > 100: 0.0053, 0.0088, 0.0125, 0.0131, 0.0093, 0.0106, 0.0120,
    0.0099, 0.0069 for xi_rel = 1.0-3.2), with 14-18 of 32 orientations above 1e-2. The
    spread is 1-2 dex; at u0 = 1 it is bimodal (9 orientations at log10 D ~ -0.7, the rest
    at -3.2 to -1.3): which star passes nearer the lens depends on the orientation.
  - Conclusion: the narrow features are the D = 1e-2 contour of a median that sits on that
    level for xi_rel > u0; they are real but the median is a poor summary there.
- The u0 = 0.01 map of (0.5, 0.05) moved a factor ~3 in xi_rel between the earlier
  random orientations and the 32 Sobol ones (D = 1e-3 contour at xi ~ 0.006 -> 0.002):
  the median there depends strongly on the orientation set.

## 12. Where the figures go

- Figures for the manuscript are committed in `figures/release/` (as before). Since
  2026-12-06 the previews were written to `/tmp/preview` to avoid overwriting committed
  figures while testing; the selected ones are now copied to `figures/release/`:
  `D_xirel_ptE_two_luminous_main`, `D_xirel_ptE_two_luminous_appendix`,
  `frontier_pstar_xirel_clean` (pdf and png, from commit 0273303). The older
  `figures/release/D_xirel_ptE_two_luminous.*` (24 random orientations) is superseded.

## 13. PSPL offsets without expansions (2026-12-07)

- The first-order relations (Delta tE/tE ~ -v_par, Delta t0/tE ~ -u0 v_perp, Delta u0 at
  second order) are replaced in the manuscript by two exact straight trajectories:
  the barycentre line (Delta tE = 0) and the line tangent to the path of the luminous
  star at t0 (orbital velocity at t0 added to the lens-source motion, as the observer
  velocity in the geocentric frame of Gould 2004; same convention as Hu et al. 2024 for
  xallarap): tE'/tE = 1/|w|, Delta t0/tE = -u0 w_y/|w|^2, u0'/u0 = |w_x|/|w|,
  w = (1 + v_orb v_par, v_orb v_perp). Exact for a straight trajectory.
- `plot_xiE_ptE_maps.reference_lines`; `bias_figure` (--biases, same output name):
  panel (b) fraction f from the barycentre line (0) to the tangent line (1) of the
  fitted tE and t0 against P/tE, cells with D < 1e-2; panel (c) fitted Delta tE/tE
  against 1/|w| - 1 for P/tE >= 30, all v_orb. Results (commit 9cb59e4, one-luminous
  summary final_52468b04987a, 24 random orientations, cells with D < 1e-2):
  - median f_tE = 0.5 at P/tE ~ 2.0 (u0 = 0.3) and 4.0 (u0 = 1); for u0 = 0.01 already
    0.80 at P/tE = 0.3 (the dominant part of the light curve is the peak, ~u0 tE).
    f_t0 = 0.5 at P/tE ~ 1.2 and 3.2. f ~ 1 (within 5%) for P/tE >= 10 at all u0.
  - P/tE >= 30 (221 000 cells, v_orb up to 0.59): |fit - tangent|/|tangent| median 0.2%,
    84th percentile 2.6%, 91% within 5%.
  - Figure: figures/release/PSPL_biases_one_luminous.{pdf,png} (replaces the first-order
    version).
- Fix: Line2D was not imported at module level in bias_figure (NameError); now plt.Line2D.

## 14. Offsets figure layout (2026-12-07)

- `PSPL_biases_one_luminous`: two panels, (a) median |Delta tE|/tE map and (b) fraction f
  between the barycentre and tangent lines (the message of the section). The check that
  the fitted tE equals the tangent-line value for P/tE >= 30 (old panel c) is the
  separate figure `PSPL_offsets_tangent_check`, for the appendix; its numbers (median
  0.2%, 91% within 5%, v_orb up to 0.59) are quoted in the text.

## 15. Roman in the manuscript (2026-12-07)

- Figure 3 (`plot_xiE_ptE_maps_physical.py --roman results/roman_sec6_final/ddet_dark.csv`):
  the Roman detection contour xi_50(P/tE) (orientation-mean efficiency 0.5 of the 3-sigma
  test, g = 0, tE = 30 d) for F146 = 21 on the panels u0 = 0.01, 0.3, 1 (no Roman run at
  u0 = 3). Contour drawn from the CSV, not as a constant-D line, because D_det varies with
  P/tE (factor 2-3 for u0 = 1).
- Text: one paragraph in Section 4 and Table of D_det (section 6 of this log, g = 0 and
  g = 4); statistics in a new Appendix D (test statistic, Gross-Vitells H0 calibration,
  noncentral chi2 power with k_H1 = 6.21, definition of D_det, r = sqrt(lambda)/(D SNR)).

## 16. Roman calibration figure (Appendix D)

- `plot_sec6_validation.py --h0-json ... --power ... --summary ...` (three panels):
  (a) H0 survival P(T > c) of one node with the Gross-Vitells tail and Wilks chi2_5;
  (b) measured efficiency of the noisy H1 cells against lambda with the noncentral chi2
  (k_H1 = 6.21 and H0 k_local); (c) 3-sigma efficiency against the intrinsic median D at
  u0 = 0.3, g = 0, per F146, with D_det at efficiency 0.5. Inputs:
  docs/roman_results_index.md. Output: figures/release/roman_calibration.{pdf,png}.

## 17. Roman figures: legends and the brown-dwarf crossing (2026-12-07)

- Calibration figure: in panel (b) the legend ran out of the axes and its markers for
  "5%" and "3 sigma" were drawn at lambda ~ 0 (they are not cells: the validation has no
  cell with lambda < 3). Legends moved inside free areas in (a), (b), (c).
- Figure 3: the Roman contour is labelled on the curve. The console prints, for each
  companion line, the longest period at which it lies on the detectable side of the
  Roman contour (F146 = 21, g = 0); these are the numbers for the text (the earlier
  "brown dwarf detectable up to 130-240 d" came from the D = 1e-3 contour, not from Roman).
- Crossings with the Roman contour (F146 = 21, g = 0, tE = 30 d; commit a8caa4f): longest
  period at which each companion line is detectable. u0 = 0.01: brown dwarf 338 d, white
  dwarf 1785 d, neutron star 2751 d, 10 and 60 Msun black holes beyond the resolved range
  (P/tE = 176, 5290 d). u0 = 0.3: 193, 1093, 1694, 3535 d, and the 60 Msun hole beyond
  P/tE = 139 (4177 d). u0 = 1: 39, 313, 505, 1078 d, and beyond P/tE = 54 (1624 d).
  For u0 = 0.01 the contour is resolved only for P/tE >= 4.
- Panel (b) legend moved to the lower right; panel (a) legend without the count.
- Panel (b): dashed-curve label shortened to "k = 3.9" (H0 k_local, in the caption) so the legend fits the empty corner.

## 18. H0 thresholds: Gross-Vitells against the realizations (2026-12-07)

- In panel (a) of the calibration figure (node F146 = 21, u0 = 0.27, g = 0) the H0
  realizations lie between Wilks chi2_5 and the Gross-Vitells tail with k_local, closer
  to Wilks: empirical 5% critical value ~13.5, Wilks 11.07 (6% of the realizations
  above), Gross-Vitells k_local 15.55. Gross-Vitells with k_local overestimates the
  tail there by about a factor 2, so the thresholds and D_det are conservative. At the
  node F146 = 19, smallest u0, P(T > 11.07) was ~0.15: the behaviour depends on the node.
- New `validation/check_h0_thresholds.py` (reads the node JSON files only): per node,
  5% critical values from the realizations, GV k_local, GV k_N and Wilks, and 3-sigma
  values of both GV versions; pooled false-positive fraction at 5%, 1% and 3 sigma for
  each method. Results (commit e3386f1, 63 nodes, 3150 realizations), fraction above each
  node's critical value:
  | nominal | expected | GV k_local | GV k_N | Wilks chi2_5 |
  | 5% | 157.5 | 70 (2.2%) | 182 (5.8%) | 415 (13.2%) |
  | 1% | 31.5 | 15 (0.48%) | 43 (1.37%) | 95 (3.0%) |
  | 3 sigma (1.35e-3) | 4.3 | 4 (0.13%) | 10 (0.32%) | 18 (0.57%) |
  Wilks gives 2.6-4 times the nominal false positives. GV k_local is conservative at 5%
  and 1% and nominal at 3 sigma, the level of D_det: D_det and Table tab:Ddet stand.
  GV k_N is close at 5% but 2.4 times nominal at 3 sigma. Single nodes (50 realizations)
  scatter: P(T > 11.07) from 0 to 0.30.
- Panel (a) of the calibration figure now shows this pooled test (observed against
  nominal false-positive probability, 10% to 1e-3) instead of one node.

## 19. Figure labels for the manuscript (2026-12-08)

- Calibration figure, panel (a): axis labels shortened, "nominal $\alpha$" and
  "measured false-positive rate" (the y label was cut in the PDF); 3-sigma tag moved
  to y = 0.03, below the panel label.
- PSPL offsets figure, panel (b): "barycenter" (American spelling, as in the text).
- Both regenerated in figures/release.
- paper_style.save_figure: on che there is no dvipng, which matplotlib needs for usetex
  text in PNG output; the PNG preview is now the saved PDF rasterized with pdftoppm at
  300 dpi (skipped with a warning if pdftoppm is missing). The system TeX Live also
  lacks type1cm: installed in ~/texmf/tex/latex/type1cm from CTAN (latex type1cm.ins).
  Run the figure scripts with LD_LIBRARY_PATH unset (the anaconda libstdc++ of spack
  breaks the system latex).
- plot_sec6_validation.py takes the output stem in --out:
  --out figures/release/roman_calibration.
- Calibration panel (c): legend in the upper-left corner with (u0, g) as title. Offsets
  panel (b): reference-line labels at the right end. Both figures regenerated with
  --no-usetex, like the other figures of the manuscript (mathtext Computer Modern; the
  usetex run embedded full Type 1 fonts and had no PNG without dvipng).

## 20. Roman calibration with two luminous sources in the manuscript (2026-12-09)

- Status checked on che: gv_sec6_h0_lum_v2 complete (5 nodes, 100 each); k_H1 recomputed
  with the v2 profiles (`roman_sec6_power.py --validate` on a copy of the cells file,
  `validation_cells_q1_f1_v2prof.json`): 9.42 [9.05, 9.78], Pearson 13.3/9 (k_local:
  126/10), identical to the earlier file. Thresholds of the cells and of ddet_lum.csv are
  the v2 node values interpolated in log u0 (c_3sigma = 28.01, 28.39, 31.18).
- H0 split-half (gross_vitells_validation.json): 5% -> 2.0% (in-sample 2.2%); 3 sigma and
  2.7e-3: 0 of 500 above.
- D_det (median over periods of ddet_lum.csv; p16-p84), F146 = 21, g = 0:
  (0.5,0.05): 1.0e-3 (3.8e-4-1.0e-3), 6.1e-4 (6.0-7.2e-4), 3.8e-3 (2.4-5.0e-3) for u0 = 0.01, 0.3, 1;
  (0.5,0.5): 1.2e-3, 7.0e-4, 4.1e-3; (1,1): 1.3e-3, 7.4e-4, 4.0e-3.
  One luminous source: 5.8e-5, 6.1e-4, 4.8e-3. Agreement within 25% for u0 >= 0.3; for
  u0 = 0.01 the pairs need 17-22 times more. For (0.5,0.05), u0 = 0.01: 1.1e-4 at
  P/tE = 1.6, ~1e-3 for P/tE >= 10, consistent with P* <~ 2.4 tE.
- r = sqrt(lambda)/(D SNR): median 0.24-0.30 for the pairs at u0 = 0.01, 0.74-0.85 at
  u0 = 0.3, 0.49-0.54 at u0 = 1.

## 21. Split-half validation of the one-luminous H0 thresholds (2026-12-09)

- Profiles of gv_sec6_h0_final: results/roman_lrt/gv_sec6_h0_v1/omega_profile (2700, 54 nodes)
  and gv_sec6_h0_u6_v1/omega_profile (450, u0 node 6); rerun of lrt_gross_vitells.py
  --group-by-config --validate into results/roman_lrt/gv_sec6_h0_final_validation/
  reproduces k_local and N(c0) of the 63 final node JSONs exactly (0 differences).
- GV k_local, 3150 light curves, in-sample / split-half (fitted on one half, counted on
  the other): 5% -> 70 (2.2%) / 80 (2.5%); 2.7e-3 -> 7 / 8 (8.5 expected);
  3 sigma (1.35e-3) -> 4 / 5 (4.3 expected).
- Homogeneity of the 95% critical value over nodes: chi2 = 221.5 / 62 (p = 9e-20),
  range 11.9-18.5: per-node thresholds are needed (as used).
- Manuscript (Appendix D): one sentence with the split-half numbers.

## 22. Leave-one-out check of k_H1 (2026-12-09)

- roman_sec6_power.fit_k_h1 now also refits k without each validation cell and predicts
  the left-out cell at 5% and 3 sigma ("loo" in *_k_h1.json), plus the in-sample Pearson
  chi2 at 3 sigma ("pearson_3s"). k_h1 and the earlier fields are unchanged.
- Runs on copies of the cells files (*_loo.json) so the files used by the figures stay.
- Results (2026-12-09), results/roman_sec6_final/validation/cells_loo_k_h1.json and
  results/roman_sec6_2lum/validation_cells_q1_f1_loo_k_h1.json:
  - One luminous source: k_H1 = 6.21 reproduced (Pearson 9.9/7). k_loo 5.91-6.63; max |z|
    2.72 at 5% (c06), 2.06 at 3 sigma; 4 cells with predicted 3-sigma efficiency 0.2-0.8,
    mean (meas - pred) = -0.004. In-sample Pearson at 3 sigma: 19.9 for 11 cells. Cells
    c00-c05 tend to be measured above the prediction and c06-c11 below (single k is an
    average over the two groups).
  - Two luminous sources (1,1): k_H1 = 9.42 reproduced. k_loo 9.24-9.70; c09 at 3 sigma
    0.44 measured vs 0.61 predicted (z = -3.4), c02 0.27 vs 0.17 (z = 2.7); mean
    (meas - pred) in the 3 cells with 0.2-0.8: -0.052. In-sample Pearson at 3 sigma:
    22.7 for 12 cells.
  - Impact: an efficiency offset of 0.05 near 0.5 changes D_det by 3% (noncentral chi2,
    k = 6.21, c = 22 and k = 9.42, c = 28.39).

## 23. README and figure manifest (2026-12-09)

- README section 1: the L1 metric and the "D proportional to xi_rel^2" photocenter text are
  replaced by the quadratic D of the manuscript, the centroid / static-pair regimes with P*,
  and the Roman likelihood-ratio calibration.
- tools/paper_figure_manifest.txt lists the ten figures of Draft v41 (paths in the repo).
  Fig. 1 (u0_peak_examples.png) has no generating script in the repository.
- reproduce_paper.sh rewritten (2026-12-09): one block per figure of Draft v41, with the
  commands of the shell history on che (paths of docs/two_luminous_frontier_log.md for the
  Sobol maps). Fig. 1 has no script; Fig. 2 needs GALLERY_IDS (the IDs used on 2026-11-27
  are not recorded) and Fig. 7 needs QMQF. Fig. 10 now uses the Sobol two-luminous
  summaries for the D contours (the figure of 2026-11-27 predates them).

## 24. Roman contour on the PSPL-offset figure (2026-12-10)

- plot_xiE_ptE_maps.py --biases --roman results/roman_sec6_final/ddet_dark.csv draws on
  panel (a) (u0 = 0.3) the Roman detection contour (F146 = 21, g = 0 by default) with
  read_roman_contours / draw_roman of plot_xiE_ptE_maps_physical.py, as in Fig. 3.
  The offsets are intrinsic (noiseless fits); the contour is the simulated survey.
- No inline "Roman" label on panel (a) (it overlapped the v_orb = 0.01 label); the
  caption names the contour. draw_roman(label=False); Fig. 3 unchanged.

## 25. Verification of the two TODO values of Section 5 (2026-12-10)

- Pair (1,1), Sobol maps (final_9d0d874ecdb9 ..._qM1_qf1_g32_sobol), print_crossings of
  plot_xiE_ptE_maps_physical.py, smallest xi_rel with median D >= 1e-2 at fixed P/tE:
  u0 = 0.01: 0.0066-0.0071 at all periods; u0 = 0.3: 0.10 (P/tE <= 0.5), 0.15 (3),
  0.18 (>= 10); u0 = 1: 0.24 (<= 1), 0.42 (10), 0.49-0.53 (>= 30). The text said the
  contours are vertical at all periods with 0.15 and 0.3-0.5: corrected (weak dependence
  on the period; vertical only for u0 = 0.01).
- Physical example, pair (0.5,0.05), 1.5 Msun, tE = 30 d, r_E = 5 AU, u0 = 0.3: median
  P*(xi_rel) from static_pair_frontier (..._qM0p5_qf0p05_xs4_g32_sobol_sp) against the
  Kepler line xi_rel = (M P^2)^(1/3) / r_E; crossing at xi_rel = 0.175, P/tE = 8.12,
  P = 244 d (text: 250 d -> 240 d, xi_rel 0.17 -> 0.18).

## 26. Readings of saved products for the numbers of the manuscript (2026-12-11)

Full output in docs/evidence/evidence_2026-12-11.txt (read-only commands: the appendix
command of plot_xirel_ptE_two_luminous.py, plot_xiE_ptE_maps.py --static-pair-frontier,
and readings of summary_xiE_ptE.npz, ddet_dark.csv, summary_qM_qf.npz,
gv_sec6_h0_final, gv_sec6_h0_lum_v2 and the *_k_h1.json files).
- Pairs against one luminous source at xi_E = xi_ph, median |dlog10 D|: (0.5,0.05) 0.260 /
  0.079 / 0.054 (u0 = 0.01 / 0.3 / 1); (0.8,0.3) 0.878 / 0.148 / 0.075.
- P*: (0.5,0.05) 154 -> 17 tE (xi_rel 1e-3 -> 0.062, u0 = 0.3), 476 tE at 1e-3 (u0 = 1),
  <= 2.38 tE for xi_rel <= 0.094 (u0 = 0.01); (0.8,0.3) 66.9 and 209 tE at 1e-3;
  B = eta 1.88 tE (0.91-5) and 7.95 tE (3.5-19). Below the grid at u0 = 0.01:
  q_f = q_M for xi_rel <= 0.143, (0.8,0.3) for 0.0035-0.094 (log section 5 said 0.01:
  superseded). D_orb/D_static at the longest period ~1e-3 / ~4e-3 / ~4e-5.
- One luminous, xi_E = 0.1, P = 1 yr, tE = 30 d: median D 5.6e-4 / 2.8e-3 / 4.6e-3,
  median |dtE|/tE 0.025 / 0.024 / 0.025 (u0 = 0.01 / 0.3 / 1).
- D_det over P/tE, g = 0 (min/median, max/median): F146 = 21: 0.992-1.025 (u0 = 0.01),
  0.963-1.281 (0.3), 0.389-1.258 (1). p16-p84 over all F146: within 2% (0.01),
  18% (0.3), down to 0.40 (1). (Log section 6 said +-20%: superseded.)
- (q_M, q_f) plane, u0 = 0.1: P/tE = 1, D dark / D(q_f = q_M) = 1.8-3.4 (q_M 0.01-1),
  |dtE|/tE on q_f = q_M <= 0.47%, dark > 1% for q_M >= 0.154; P/tE = 10, q_M = 1 dark
  D = 3.3e-3 and 3.8%, q_f = q_M D = 0.011-0.053 for q_M >= 0.1.
- H0 (63 nodes): k_local median 3.72, range 2.36-4.56; F146 = 21: c(5%) 12.5-17.3,
  c(3 sigma) 20.5-25.7. Luminous alternative (5 nodes): k_local 4.88-6.40.
- Pearson (fit_k_h1, 12 cells): one luminous 9.86/7 (k_H1), 62.7/9 (k_local); pair (1,1)
  13.3/9 and 126/10.
- data/parsec/isochrone_output717432377933.dat is not in the che clone.

## 27. Validation products recovered from the local computer (2026-12-11)

Files that existed only in ~/binary_source on the local computer (data/ and results/ are
ignored), added with git add -f:
- data/parsec/isochrone_output717432377933.dat: CMD 3.9, PARSEC v1.2S, Roman 2024 filters
  (Vegamag), generated 2026-09-04; input of isochrone_phot_cancel.py.
- results/validation_intrinsic_multistart/ (2026-09-03,
  validate_intrinsic_multistart_time_resolution.py; tE = 150 d, M = 3 Msun, rE = 5 AU,
  model before the pyLIMA models of f29bac0): 5 configurations x 23 starts (truth, 10
  structured, 12 random), no lower minimum (largest fractional improvement 8e-14);
  5e3-8e4 uniform epochs change D by < 3e-12 in the ordinary cases; extreme close
  approach (q_M 0.09, q_f 0.01, u0 0.1, P 150 d): uniform sampling gives D = 0.17-0.60,
  local refinement converges to D = 0.5693.
- results/validation_final_window_blending/ (2026-09-05, tE = 30 d): refits over
  t0 +- 2.5, 3.5, 5 tE for 7 configurations.
- results/validation_optimizer_grid_audit/optimizer_crosscheck_5x6.csv (2026-09-05,
  tE = 150 d): Nelder-Mead against bounded TRF on the same objective for 30
  configurations (u0 0.01-1 x P/tE 0.067-667, D 1.5e-5 to 0.25); largest relative
  difference in D 1.4e-13. Producer: legacy_local/pre_final_cleanup/binary_source/
  validate_optimizer_and_grid_audit.py (not in the repository).
- binary_source/plot_codes/plot_u0_peak_examples.py and plot_u0_peak_examples_fits.py:
  scripts of Figure 1 (figures/figures_lightcurves/u0_peak_examples.{png,pdf}, 2026-11-06).
Not found: the finite-source value (D = 0.09 with rho_2 = 1e-4-3e-3) and the close-control
change (< 2e-4) quoted in the manuscript.

## 28. Finite-source check of the extreme close approach (2026-12-11)

- results/finite_source_sanity/ recovered from the local computer
  (binary_source/analysis/sanity_check_finite_source.py); numbers to be quoted in the
  manuscript only after reading finite_source_sanity_metrics.csv.
- Figure 1 comes from plot_u0_peak_examples_fits.py: panel (a) reference orientation
  (0, 0, pi/2), M1 = 2, M2 = 1; panel (b) (0.7222 pi, 1.1667 pi, pi/2), M1 = 1, M2 = 1.4,
  tE = 150 d. D = 0.61 in panel (b) is that orientation (the 0.517 obtained earlier used
  the reference orientation).

## 29. Validation of k_H1 for the pair (0.5, 0.05) (2026-12-11)

- k_H1 = 9.42 was fitted on noisy H1 light curves of the pair (1, 1) only and is used for
  the three pairs of the manuscript. With the one-source value k = 6.21 instead, D_det of
  the pairs would rise by at most 11% (noncentral chi2 with c(3 sigma) = 22-28); the
  manuscript states this bound (Appendix B).
- Direct check: 12 cells x 100 realizations of (0.5, 0.05), selected with the same seed
  and lambda targets as the (1, 1) cells, run with the same pipeline as
  sec6_h1_validation_lum_v2 (runner with the luminous v1 policy, omega profiles with v2).
  Config: configs/lrt_tasks/sec6_h1_validation_lum_q0p5_f0p05_v2.json; cells:
  results/roman_sec6_2lum/validation_cells_q0p5_f0p05.json.
- Result (2026-12-12, docs/evidence/k_h1_validation_q0p5_f0p05.txt): k_H1 fitted on the
  (0.5, 0.05) cells is 8.86 (68%: 8.48-9.24; leave-one-out 8.68-9.00), consistent with
  9.42 (9.05-9.78) from (1, 1). With k = 9.42 the (0.5, 0.05) cells give a 3-sigma
  Pearson chi2 of 9.1 for 12 cells (p = 0.70); in the four cells with predicted 3-sigma
  efficiency 0.2-0.8 the measured efficiency exceeds the prediction by 0.015 on average
  (largest 0.075). k = 8.86 instead of 9.42 changes D_det by 1.4% (c(3 sigma) = 28-31).
  The static-pair cells at u0 = 0.01 (c02, c04, c05) are predicted as well as the
  orbital one (c11). The manuscript (Appendix B) reports this check in place of the 11%
  bound and keeps k = 9.42 for the three pairs.

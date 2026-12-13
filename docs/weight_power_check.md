# Internal check: weights of the intrinsic D

Status: **internal, not reported in the paper** (decision of 2026-12-13).

## Question

The intrinsic D (Equation 11) uses uniform weights in magnification, which
correspond to flux uncertainties that do not depend on the flux (sky or blend
dominated noise).  Two other noise models give other weights:

| weights        | noise model                          | part of the light curve that dominates D |
|----------------|--------------------------------------|------------------------------------------|
| w = 1 (paper)  | sigma_F constant                     | the peak                                 |
| w = A^-1       | photon noise of the source           | the peak, less strongly                  |
| w = A^-2       | constant magnitude errors (floor)    | nearly uniform; (A-1)/A saturates at the peak |

How much do D, the D = 1e-2 contour and the fitted t_E change with p, and
which weights make the intrinsic D the best predictor of the Roman Delta chi2
(r = sqrt(lambda) / (D SNR_event) closest to 1 with the smallest spread)?
With uniform weights r ranges from 0.35 to 7.8 over the Roman configurations
(Appendix B of the paper).

## Runs

The production scan already supports the weights (`--weight-power p`, w =
A_truth^-p in the PSPL objective and in D; `degeneracy_fit.py`).  The weighted
maps use the Asimov xi_E nodes (`--refine 2 --xi-step 4` = `XI_E_GRID[::2]`),
the 79 periods and the 24 random orientations of the paper maps, for
u0 = 0.01, 0.3, 1 and p = 1, 2.

```bash
export PYTHONPATH=$PWD PY=/home/anibalvarela/.conda/envs/pyLIMA_test/bin/python
S=binary_source/scan_codes/scan_xiE_ptE.py
$PY $S --u0 0.01 0.3 1 --refine 2 --xi-step 4 --weight-power 1 --estimate
$PY $S --u0 0.01 0.3 1 --refine 2 --xi-step 4 --weight-power 1 --workers 32
$PY $S --u0 0.01 0.3 1 --refine 2 --xi-step 4 --weight-power 2 --workers 32
```

Comparison (reads summaries only):

```bash
$PY binary_source/validation/compare_weight_power.py \
    --base results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2/summary_xiE_ptE.npz \
    --weighted <dir_p1>/summary_xiE_ptE.npz <dir_p2>/summary_xiE_ptE.npz \
    --asimov results/roman_sec6_asimov_xi_v2/roman_sec6_asimov_xi_paper.npz --F146 21 --g 0
```

Output: `docs/evidence/weight_power_check_<date>.txt`.

## Results (2026-12-13)

Runs: `results/final_8e8aab0cec6e/xiE_ptE_maps_u0_0p01_0p3_1_refine2_xs4_w3p5_p{1,2}/`
(SLURM jobs 118112-118121, 4 shards per p, no failed fits, no missing
files).  Full output: `docs/evidence/weight_power_check_2026-12-13.txt`.

A. log10(D_p/D_0), median (16th-84th), cells with D_0 >= 1e-4:

| u0   | p = 1              | p = 2              |
|------|--------------------|--------------------|
| 0.01 | +0.62 (+0.38/+0.67) | +0.94 (+0.45/+1.08) |
| 0.3  | +0.14 (+0.02/+0.15) | +0.25 (+0.01/+0.29) |
| 1    | +0.03 (0.00/+0.03)  | +0.06 (0.00/+0.07)  |

The weights act through the range of magnification of the light curve. In
the medians this range is set by u0: D grows by a factor 4 (p = 1) to 9
(p = 2) at u0 = 0.01, by 1.4-1.8 at u0 = 0.3, and by less than 15% at
u0 = 1. In individual cells with xi_E >~ u0 the orbit can bring the star
much closer to the lens than u0, and the effect is then larger (the tails
of D below).

B. xi_E of the median D = 1e-2 contour:

| u0, p      | P/tE = 0.3 | 1      | 3.2    | 10.4  | 30   |
|------------|------------|--------|--------|-------|------|
| 0.01, 0    | 0.0027     | 0.015  | 0.11   | -     | -    |
| 0.01, 1    | 0.0015     | 0.0047 | 0.029  | 0.28  | 2.0  |
| 0.01, 2    | 0.0017     | 0.0031 | 0.013  | 0.11  | 0.88 |
| 0.3, 0     | 0.0043     | 0.0078 | 0.027  | 0.24  | 1.8  |
| 0.3, 1     | 0.0046     | 0.0073 | 0.021  | 0.18  | 1.3  |
| 0.3, 2     | 0.0051     | 0.0071 | 0.017  | 0.14  | 1.0  |
| 1, 0       | 0.0083     | 0.0084 | 0.019  | 0.16  | 1.2  |
| 1, 1       | 0.0084     | 0.0084 | 0.018  | 0.15  | 1.1  |
| 1, 2       | 0.0084     | 0.0084 | 0.017  | 0.15  | 1.0  |

C. median |dtE/tE|: u0 = 0.01: 0.064 (p = 0), 0.055 (1), 0.029 (2);
u0 = 0.3: 0.021, 0.018, 0.015; u0 = 1: 0.0098, 0.0093, 0.0091.

D. r = sqrt(lambda)/(D SNR_event), Roman F146 = 21, no blending, median
(16th-84th) [min, max]:

| u0   | p = 0                   | p = 1                  | p = 2                  |
|------|-------------------------|------------------------|------------------------|
| 0.01 | 3.82 (1.94-4.75) [0.05, 102] | 1.02 (0.63-1.17) [0.03, 6.0] | 0.40 (0.31-0.73) [0.01, 2.0] |
| 0.3  | 0.87 (0.60-1.03) [0.02, 48]  | 0.63 (0.45-0.95) [0.02, 4.9] | 0.46 (0.35-0.91) [0.02, 3.1] |
| 1    | 0.41 (0.32-1.00) [0.03, 12]  | 0.38 (0.30-0.99) [0.03, 7.3] | 0.35 (0.28-0.99) [0.03, 6.2] |

E. Split by xi_E/u0 (how far the orbit can move the star relative to u0).
log10(D_p/D_0), median:

| u0   | xi_E/u0      | p = 1 | p = 2 |
|------|--------------|-------|-------|
| 0.01 | 0.1-1        | +0.52 | +0.74 |
| 0.01 | >= 1         | +0.64 | +1.00 |
| 0.3  | < 0.1        | +0.10 | +0.18 |
| 0.3  | 0.1-1        | +0.14 | +0.26 |
| 0.3  | >= 1         | +0.15 | +0.29 |
| 1    | < 0.1        | +0.02 | +0.04 |
| 1    | 0.1-1        | +0.03 | +0.06 |
| 1    | >= 1         | +0.03 | +0.06 |

r for p = 0, median [max]:

| u0   | xi_E/u0 < 0.1 | 0.1-1       | >= 1        |
|------|---------------|-------------|-------------|
| 0.01 | -             | 2.90 [4.9]  | 4.07 [102]  |
| 0.3  | 0.90 [1.19]   | 0.87 [3.27] | 0.86 [48]   |
| 1    | 0.45 [1.03]   | 0.38 [3.83] | 0.39 [12.3] |

(u0 = 0.01 has no cells with xi_E/u0 < 0.1: the smallest xi_E is 1e-3.)

## Interpretation

1. At u0 = 1 the weights hardly change the medians; D, the contours and
   t_E agree within 15%.  r ~ 0.4 there for every p, which comes from the
   free source and blend fluxes and the season gaps, not from the weights.
   The largest r drops from 12 (p = 0) to 7.3 (p = 1), and at u0 = 0.3 from
   48 to 4.9.  Table E shows that these tails lie at xi_E/u0 >= 1: with
   xi_E/u0 < 0.1 the largest r is 1.2 (u0 = 0.3) and 1.0 (u0 = 1), with
   0.1-1 it is 3.3 and 3.8.  There the orbit can bring the luminous star
   close to the lens, and the magnification range is large although u0 is
   not small.  The medians of r and of D_p/D_0 hardly depend on xi_E/u0, and
   these cells do not move the contours.
2. At u0 = 0.01 the weights matter.  With uniform weights the intrinsic D
   underestimates the Roman separation by a factor ~4 (median r = 3.8, up
   to 100); with p = 1 the intrinsic D predicts it with median r = 1.02 and
   a narrow spread.  The Roman noise near a high-magnification peak behaves
   like photon noise of the source.
3. Over all u0, p = 1 reduces the largest mismatch from a factor ~100 to ~7.
4. Weight-dependent statements of the current manuscript (all at
   u0 = 0.01):
   - the reversal of the u0 ordering at long periods (Section 5): it
     survives with p = 1 (xi_E = 0.28, 0.18, 0.15 for u0 = 0.01, 0.3, 1 at
     P/tE = 10) but disappears with p = 2 (0.11, 0.14, 0.15);
   - "for u0 = 0.01 no amplitude in the map reaches D = 1e-3 beyond
     P/tE ~ 30": with p = 1 and 2 the 1e-2 contour exists up to P/tE ~ 30;
   - D_det at u0 = 0.01 (5.8e-5 at F146 = 21) is small partly because the
     uniform D underestimates the Roman separation by ~4; with p = 1 it
     would be ~4 times larger;
   - the factor ~20 between the pairs and one luminous source at u0 = 0.01
     may be partly a weighting effect (not tested here: two luminous sources
     were not rerun).
   The Roman detection efficiencies themselves (lambda, thresholds, which
   binaries are detected) do not depend on the weights of the intrinsic D;
   only their translation into values of D does.
5. Results at u0 = 0.3 and 1 change by less than a factor 1.8 in the median
   D and by at most 30% (p = 1) or 45% (p = 2) in the contour position.
   The split by xi_E/u0 (Table E) confirms that the cells of high
   magnification at u0 = 0.3 and 1 are those with xi_E/u0 >= 1 and that
   they affect only the tails of r, which no statement of the paper uses.
   At u0 = 0.01 the effect is present in every bin (median r = 2.9 already
   for xi_E < u0): u0 itself sets a large magnification range.

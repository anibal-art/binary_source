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

## Results

Pending.

#!/usr/bin/env bash
# =============================================================================
# Binary Sources paper: regenerate the figures of the manuscript (Draft v41)
#
# The numerical products in results/ come from cluster runs documented in
# README.md, docs/roman_results_index.md and docs/two_luminous_frontier_log.md;
# this script reads them and does not rerun them.
#
# Usage (repository root, environment with pyLIMA):
#   ./reproduce_paper.sh            all figures that can be regenerated
#   ./reproduce_paper.sh check      only list the manifest files present / missing
#   PY=/path/to/python QMQF=<summary_qM_qf.npz> GALLERY_IDS="id1 ... id6" ./reproduce_paper.sh
#
# Figs. 1 and 2 read the light curves and PSPL fits stored in
# results/lightcurve_figures/, written once by
#   $PY binary_source/plot_codes/plot_u0_peak_examples_fits.py --compute --case 1 --no-fit --no-usetex
#   $PY binary_source/plot_codes/plot_lightcurve_examples.py --gallery-compute <IDs> --workers 6
#
# Output: figures/release/ (and figures/figures_lightcurves/ for Fig. 2).
# All figures use mathtext fonts (--no-usetex), as in the manuscript.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
PY="${PY:-python}"
OUT=figures/release

ONE=results/final_52468b04987a/xiE_ptE_maps_u0_0p01_0p3_1_refine2/summary_xiE_ptE.npz
TWO=results/final_9d0d874ecdb9/xiE_ptE_maps_u0_0p01_0p3_1_refine2
S=summary_xiE_ptE.npz
QMQF="${QMQF:-results/final_822fc3b6ad03/qmass_qflux_tE30_n60_geo24/summary_qM_qf.npz}"   # Fig. 7
GALLERY_IDS="${GALLERY_IDS:-1057 3637 4193 4595 3835 4715}"   # Fig. 2: two per regime (orbital, static, both)

check() {
    local missing=0
    while IFS= read -r fig; do
        [[ -z "$fig" || "$fig" =~ ^# ]] && continue
        if [[ -f "$fig" ]]; then echo "OK      $fig"; else echo "MISSING $fig"; missing=1; fi
    done < tools/paper_figure_manifest.txt
    return $missing
}

if [[ "${1:-}" == "check" ]]; then check; exit $?; fi

echo "== Fig. 1: one simulated light curve (no PSPL fit)"
$PY binary_source/plot_codes/plot_u0_peak_examples_fits.py --no-fit --no-usetex --case 1
cp figures/figures_lightcurves/u0_peak_example_simulated.{png,pdf} $OUT/

echo "== Fig. 2: BSPL gallery"
if [[ -n "$GALLERY_IDS" ]]; then
    $PY binary_source/plot_codes/plot_lightcurve_examples.py --gallery $GALLERY_IDS --gallery-ncol 2
    cp figures/figures_lightcurves/bspl_gallery.{png,pdf} $OUT/
else
    echo "   skipped: set GALLERY_IDS"
fi

echo "== Sec. 4: Roman light curves (detected, detection limit, not detected; needs ROMAN_RUBIN_REPO)"
$PY binary_source/plot_codes/plot_sec6_lightcurve_examples.py --no-usetex --annotate dchi2 \
    --cells results/roman_sec6_final/validation/cells.json \
    --run results/roman_lrt/sec6_h1_validation_v1 \
    --out $OUT/roman_lightcurve_examples

echo "== Fig. 3: D maps, one luminous source, physical lines and Roman contour"
$PY binary_source/plot_codes/plot_xiE_ptE_maps_physical.py --no-usetex --out $OUT \
    --summary $ONE --roman results/roman_sec6_final/ddet_dark.csv

echo "== Fig. 4: PSPL offsets (also PSPL_offsets_tangent_check and the plain maps)"
$PY binary_source/plot_codes/plot_xiE_ptE_maps.py --no-usetex --out $OUT --biases --summary $ONE \
    --roman results/roman_sec6_final/ddet_dark.csv

echo "== Fig. 5: two luminous sources, main text (pairs (0.5,0.05), (1,1); u0 = 0.3, 1)"
$PY binary_source/plot_codes/plot_xirel_ptE_two_luminous.py --no-usetex --out $OUT \
    --summaries ${TWO}_qM0p5_qf0p05_g32_sobol/$S ${TWO}_qM1_qf1_g32_sobol/$S \
    --one-luminous $ONE \
    --frontier ${TWO}_qM0p5_qf0p05_xs4_g32_sobol_sp/$S ${TWO}_qM1_qf1_xs4_g32_sobol_sp/$S \
    --u0 0.3 1 --style minimal --name D_xirel_ptE_two_luminous_main

echo "== Fig. 6: transition period P*"
$PY binary_source/plot_codes/plot_xiE_ptE_maps.py --no-usetex --out $OUT \
    --frontier-clean --frontier-u0 0.3 1 --frontier-name frontier_pstar_xirel_clean \
    --frontier-figure ${TWO}_qM0p5_qf0p05_xs4_g32_sobol_sp/$S ${TWO}_qM0p8_qf0p3_xs4_g32_sobol_sp/$S \
                      ${TWO}_qM0p5_qf0p5_xs4_g32_sobol_sp/$S ${TWO}_qM1_qf1_xs4_g32_sobol_sp/$S

echo "== Fig. 7: (q_M, q_f) plane"
if [[ -n "$QMQF" ]]; then
    $PY binary_source/plot_codes/plot_qM_qf_orientations.py --no-usetex \
        --summary "$QMQF" --out $OUT/qmass_qflux_orientations
else
    echo "   skipped: set QMQF (results/final_*/qmass_qflux_tE30_n60_geo24/summary_qM_qf.npz)"
fi

echo "== Fig. 8: two luminous sources, appendix (four pairs, three u0)"
$PY binary_source/plot_codes/plot_xirel_ptE_two_luminous.py --no-usetex --out $OUT \
    --summaries ${TWO}_qM0p5_qf0p05_g32_sobol/$S ${TWO}_qM0p8_qf0p3_g32_sobol/$S \
                ${TWO}_qM0p5_qf0p5_g32_sobol/$S ${TWO}_qM1_qf1_g32_sobol/$S \
    --one-luminous $ONE \
    --frontier ${TWO}_qM0p5_qf0p05_xs4_g32_sobol_sp/$S ${TWO}_qM0p8_qf0p3_xs4_g32_sobol_sp/$S \
               ${TWO}_qM0p5_qf0p5_xs4_g32_sobol_sp/$S ${TWO}_qM1_qf1_xs4_g32_sobol_sp/$S \
    --style light --name D_xirel_ptE_two_luminous_appendix

echo "== Fig. 9: Roman calibration"
$PY binary_source/plot_codes/plot_sec6_validation.py --no-usetex \
    --cells results/roman_sec6_final/validation/cells.json \
    --h0-dir results/roman_lrt/gv_sec6_h0_final \
    --power results/roman_sec6_final/sec6_power_xi_kh1.npz \
    --summary $ONE --out $OUT/roman_calibration

echo "== Fig. 10: Roman efficiency, two luminous sources"
P2=results/roman_sec6_2lum
$PY binary_source/plot_codes/plot_sec6_power_xiE_ptE.py --no-usetex --outdir $OUT \
    --pairs-power $P2/power_xiP2lum_q0p5_f0p05.npz $P2/power_xiP2lum_q0p5_f0p5.npz $P2/power_xiP2lum_q1_f1.npz \
    --pairs-summary ${TWO}_qM0p5_qf0p05_g32_sobol/$S ${TWO}_qM0p5_qf0p5_g32_sobol/$S ${TWO}_qM1_qf1_g32_sobol/$S \
    --pairs-background power

echo; check || echo "some manifest files are missing (see above)"

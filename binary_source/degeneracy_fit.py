import numpy as np
import pandas as pd
import os
import sys
import subprocess
from pathlib import Path

from pyLIMA.models import PSPL_model

import scipy.optimize as so


from functions_aux import (
    mag,
    flux_to_mag,
    mag_to_flux,
    sigma_flux_from_sigma_mag,
    sigma_flux_from_flux,
    orbital_period_kepler,
    build_sim_event,
    a_from_P_kepler_days,
)


# ============================================================
# Numerical-method provenance
# ============================================================

FIT_OBJECTIVE = "intrinsic_magnification_trapezoid"

# np.trapezoid exists from numpy 2.0; np.trapz is the same rule in older numpy.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _get_git_state():
    """
    Return repository commit and dirty-state information.

    These values are stored in every final NPZ file so that each
    numerical result can be traced back to the exact code version.
    """

    repo_root = Path(__file__).resolve().parents[1]

    try:

        commit = subprocess.check_output(
            [
                "git",
                "rev-parse",
                "--short=12",
                "HEAD",
            ],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        status = subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
            ],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )

        dirty = bool(
            status.strip()
        )

    except Exception:

        # No git on the compute node: the submitting shell passes the state,
        # BINARY_SOURCE_GIT_COMMIT=$(git rev-parse --short=12 HEAD) and
        # BINARY_SOURCE_GIT_DIRTY=$(git status --porcelain | wc -l).
        commit = os.environ.get("BINARY_SOURCE_GIT_COMMIT", "unknown")
        dirty = (commit == "unknown"
                 or os.environ.get("BINARY_SOURCE_GIT_DIRTY", "1").strip() not in ("0", ""))

    return commit, dirty


CODE_COMMIT, CODE_DIRTY = _get_git_state()


# ============================================================
# pyLIMA models on a fixed time grid
# ============================================================

_PYLIMA_MODELS = {}


def pylima_vector(model, values):
    """
    pyLIMA parameter vector, in the order of model.model_dictionnary, from a dict with
    the model parameters (t0, u0, tE, delta_t0, ...) and q_flux, fsource, ftotal (band
    suffixes are matched by prefix; fsource = ftotal = 1 if absent, since the
    magnification does not depend on the fluxes).
    """
    names = sorted(model.model_dictionnary, key=model.model_dictionnary.get)
    out = []
    for n in names:
        if n in values:
            out.append(values[n])
        elif n.startswith("q_flux"):
            out.append(values["q_flux"])
        elif n.startswith("fsource"):
            out.append(values.get("fsource", 1.0))
        elif n.startswith("ftotal"):
            out.append(values.get("ftotal", 1.0))
        else:
            raise KeyError(f"no value for pyLIMA parameter {n}")
    return np.asarray(out, dtype=float)


def pylima_model(t, double_source="None"):
    """pyLIMA PSPL model (no parallax) on the epochs t; one model per time grid."""
    t = np.asarray(t, dtype=float)
    key = (double_source, t.size, float(t[0]), float(t[-1]))
    hit = _PYLIMA_MODELS.get(key)
    if hit is not None and np.array_equal(hit[0], t):
        return hit[1]
    ev = build_sim_event(t, mag0=19.0, emag=1.0e-9, filt="G")
    model = PSPL_model.PSPLmodel(ev, parallax=["None", 0.0],
                                 double_source=[double_source, float(t[0])])
    model.define_model_parameters()
    _PYLIMA_MODELS[key] = (t.copy(), model)
    return model


def pylima_magnification(model, values):
    """pyLIMA magnification A1 + q A2 of the model (A for a single source)."""
    py = model.compute_pyLIMA_parameters(pylima_vector(model, values))
    A = model.model_magnification(model.event.telescopes[0], py)
    return np.asarray(getattr(A, "value", A), dtype=float)


def pspl_magnification(
    t,
    t0,
    u0,
    tE,
):
    """
    PSPL magnification from pyLIMA (PSPLmodel without parallax or second source).
    Returns None for non-finite parameters, tE <= 0 or u0 < 0.
    """
    if (
        not np.isfinite(t0)
        or not np.isfinite(u0)
        or not np.isfinite(tE)
        or tE <= 0.0
        or u0 < 0.0
    ):
        return None
    return pylima_magnification(pylima_model(t, "None"),
                                dict(t0=t0, u0=u0, tE=tE))


def static_pair_magnification(t, t0, u0, tE, s, a, qflux):
    """
    Static binary source from pyLIMA (double_source "Static"): star 1 at (tau, u0),
    star 2 displaced by s (cos a, sin a) in (tau, beta), i.e. delta_t0 = -tE s cos a
    and delta_u0 = s sin a. Returns (A1 + q A2)/(1 + q), the normalization of the
    true light curves.
    """
    A = pylima_magnification(
        pylima_model(t, "Static"),
        dict(t0=t0, u0=u0, tE=tE, delta_t0=-tE * s * np.cos(a),
             delta_u0=s * np.sin(a), q_flux=qflux))
    return A / (1.0 + qflux)


def static_pair_objective(x, t, A_truth, s, qflux, weight=None):
    """Trapezoid objective of D for the static pair with free (t0, u0, tE, a)."""
    t0, u0, tE, a = np.asarray(x, dtype=float)
    if not (np.isfinite(tE) and tE > 0.0):
        return 1e100
    residual = np.asarray(A_truth, dtype=float) - static_pair_magnification(
        t, t0, u0, tE, s, a, qflux)
    if not np.all(np.isfinite(residual)):
        return 1e100
    if weight is not None:
        residual = residual * np.sqrt(weight)
    return float(_trapezoid(residual**2, x=t))


STATIC_PAIR_N_ANGLES = 8


def frozen_static_pair(t, t0_true, tE_true, s1x, s1y, s2x, s2y):
    """
    Configuration of the pair at t0 from pyLIMA's sources_trajectory: (t0, u0, tE, a)
    of star 1 for static_pair_magnification and the projected separation s.
    pyLIMA returns the sources as minus the lens track, (tau, beta) = -(x, y).
    """
    i0 = int(np.argmin(np.abs(np.asarray(t) - t0_true)))
    t1x, t1y = -s1x[i0], -s1y[i0]
    dx, dy = -s2x[i0] - t1x, -s2y[i0] - t1y
    return (np.array([t0_true - tE_true * t1x, t1y, tE_true, np.arctan2(dy, dx)]),
            float(np.hypot(dx, dy)))


def fit_static_pair(t, A_truth, x_frozen, s, qflux, weight=None,
                    n_angles=STATIC_PAIR_N_ANGLES):
    """
    Best static configuration of the true pair, starting from the configuration at t0
    (x_frozen = t0, u0, tE of star 1 and orientation a) and n_angles rotations of it.
    """
    best = None
    for k in range(n_angles):
        x0 = np.array(x_frozen, dtype=float)
        x0[3] += 2.0 * np.pi * k / n_angles
        r = so.minimize(static_pair_objective, x0=x0,
                        args=(t, A_truth, s, qflux, weight), method="Nelder-Mead",
                        options=dict(maxiter=20000, xatol=1e-10, fatol=1e-12))
        if best is None or r.fun < best.fun:
            best = r
    x = np.asarray(best.x, dtype=float)
    return x, static_pair_magnification(t, *x[:3], s, x[3], qflux)


def roman_noise_weight(A, noise_f146, snr_min=5.0):
    """
    Weights w = sigma_A**-2 of the Roman F146 noise model of roman_rubin
    (Pandeia grid), propagated from flux to magnification at fixed fluxes:

        F = F_S (A + g),  m = m_S - 2.5 log10(A + g),
        sigma_A = sigma_F / F_S = (sigma_F / F)(m) (A + g),

    with noise_f146 = (m_S, g): F146 AB magnitude of the source and blend
    ratio g = F_B / F_S.  Epochs that roman_rubin rejects (invalid or
    saturated, or S/N < snr_min) get w = 0.  The weights depend only on A,
    so D keeps its dependence on (u0, xi_E, P/tE) and the orientation only.

    The weights are divided by their maximum.  D does not depend on their scale,
    but the PSPL objective does: unnormalized (w ~ 1e4-1e5), its rounding error
    reaches the absolute fatol of the Nelder-Mead fit, which then never converges.
    """
    from binary_source.analysis.roman_bspl_roman_rubin import load_roman_rubin
    m_S, g = (float(v) for v in noise_f146)
    A = np.asarray(A, dtype=float)
    res = load_roman_rubin()[3]().evaluate_ab(m_S - 2.5 * np.log10(A + g))
    frac = np.asarray(res["fractional_flux_error"], dtype=float)
    ok = (np.asarray(res["valid"], dtype=bool) & np.isfinite(frac) & (frac > 0.0)
          & (np.asarray(res["snr"], dtype=float) >= snr_min))
    w = np.zeros_like(A)
    w[ok] = 1.0 / (frac[ok] * (A[ok] + g)) ** 2
    return w / w.max() if w.max() > 0.0 else w


def intrinsic_magnification_objective(
    fit_params,
    t,
    A_truth,
    weight=None,
):
    """
    Intrinsic BSPL--PSPL objective.

    Minimizes exactly the squared mismatch in magnification:

        S_A = integral [A_BSPL(t) - A_PSPL(t)]^2 dt

    This is the numerator of D^2, apart from its normalization.
    """

    t0, u0, tE = np.asarray(
        fit_params,
        dtype=float,
    )

    A_fit = pspl_magnification(
        t=t,
        t0=t0,
        u0=u0,
        tE=tE,
    )

    if A_fit is None:
        return 1e100

    residual = (
        np.asarray(
            A_truth,
            dtype=float,
        )
        - A_fit
    )

    if not np.all(
        np.isfinite(residual)
    ):
        return 1e100

    if weight is not None:          # w = A_truth**(-p); p = 0 is the default D
        residual = residual * np.sqrt(weight)

    return float(
        _trapezoid(
            residual**2,
            x=t,
        )
    )




# ============================================================
# Helper function:
# t_dev = FWHM de la feature dominante de |residual|
# ============================================================

def compute_tdev_fwhm(t, residual):
    """
    Compute t_dev, defined as the temporal width of the interval
    CONTIGUOUS interval containing the global maximum of |residual| and satisfying

        |residual(t)| >= 0.5 * max(|residual|)

    The half-maximum crossings are linearly interpolated between
    puntos consecutivos.

    Parameters
    ----------
    t : array-like
        Vector temporal.

    residual : array-like
        Residuales, por ejemplo A_truth - A_fit.

    Returns
    -------
    t_dev : float
        Full width at half maximum de la feature dominante,
        en las mismas unidades que t.

    censored : bool
        True si la feature alcanza alguno de los extremos de la
        time window, so the full FWHM may
        extenderse fuera del intervalo simulado.
    """

    t = np.asarray(t, dtype=float)
    residual = np.asarray(residual, dtype=float)

    if len(t) != len(residual):

        raise ValueError(
            "t and residual must have the same length."
        )

    if len(t) < 2:

        return np.nan, True

    abs_resid = np.abs(residual)

    valid = (
        np.isfinite(t)
        & np.isfinite(abs_resid)
    )

    if not np.any(valid):

        return np.nan, True

    # In principle, t and resid should already be fully valid,
    # but we retain this treatment for robustness.

    t_valid = t[valid]
    y_valid = abs_resid[valid]

    if len(t_valid) < 2:

        return np.nan, True

    # Ordenar temporalmente por seguridad

    order = np.argsort(t_valid)

    t_valid = t_valid[order]
    y_valid = y_valid[order]

    # Global maximum of |residual|

    i_max = int(
        np.argmax(y_valid)
    )

    r_max = float(
        y_valid[i_max]
    )

    if (
        not np.isfinite(r_max)
        or r_max <= 0
    ):

        return np.nan, False

    half_max = 0.5 * r_max

    # ========================================================
    # Find the CONTIGUOUS interval around the maximum
    # ========================================================

    i_left = i_max

    while (
        i_left > 0
        and y_valid[i_left - 1] >= half_max
    ):

        i_left -= 1

    i_right = i_max

    while (
        i_right < len(y_valid) - 1
        and y_valid[i_right + 1] >= half_max
    ):

        i_right += 1

    # ========================================================
    # Cruce izquierdo
    # ========================================================

    left_censored = False

    if i_left == 0:

        # The signal is still above half maximum
        # en el borde izquierdo.

        t_left = t_valid[0]
        left_censored = True

    else:

        t1 = t_valid[i_left - 1]
        t2 = t_valid[i_left]

        y1 = y_valid[i_left - 1]
        y2 = y_valid[i_left]

        # Linear interpolation:
        #
        # y(t_cross) = half_max

        if np.isclose(
            y2,
            y1,
        ):

            t_left = 0.5 * (
                t1 + t2
            )

        else:

            frac = (
                (half_max - y1)
                / (y2 - y1)
            )

            t_left = (
                t1
                + frac * (t2 - t1)
            )

    # ========================================================
    # Cruce derecho
    # ========================================================

    right_censored = False

    if i_right == len(y_valid) - 1:

        # The signal is still above half maximum
        # en el borde derecho.

        t_right = t_valid[-1]
        right_censored = True

    else:

        t1 = t_valid[i_right]
        t2 = t_valid[i_right + 1]

        y1 = y_valid[i_right]
        y2 = y_valid[i_right + 1]

        if np.isclose(
            y2,
            y1,
        ):

            t_right = 0.5 * (
                t1 + t2
            )

        else:

            frac = (
                (half_max - y1)
                / (y2 - y1)
            )

            t_right = (
                t1
                + frac * (t2 - t1)
            )

    # ========================================================
    # FWHM
    # ========================================================

    t_dev = float(
        t_right - t_left
    )

    censored = (
        left_censored
        or right_censored
    )

    if (
        not np.isfinite(t_dev)
        or t_dev < 0
    ):

        return np.nan, censored

    return t_dev, censored


# ============================================================
# NUEVO
# Normalized BSPL--PSPL degeneracy metric
# ============================================================

def compute_D_metric(
    t,
    A_truth,
    A_fit,
    weight=None,
):
    """
    Compute the dimensionless metric

                    integral [A_truth(t) - A_fit(t)]^2 dt
        D^2 =      ------------------------------------------
                    integral [A_truth(t) - 1]^2 dt

    es decir,

        D = ||A_truth - A_fit||_2 / ||A_truth - 1||_2.

    The metric compares the irreducible residual of the best fit
    PSPL relative to the total scale of the BSPL microlensing signal
    respecto del baseline A = 1.

    Parameters
    ----------
    t : array-like
        Vector temporal.

    A_truth : array-like
        True magnification of the BSPL model.

    A_fit : array-like
        Magnification of the best-fitting PSPL model.

    Returns
    -------
    D : float
        Dimensionless mismatch metric.

        D -> 0:
            very strong BSPL--PSPL degeneracy.

        D grande:
            a significant fraction of the light-curve structure
            BSPL cannot be reproduced by the PSPL model.

    Notes
    -----
    D does not depend on the time units because the same
    diferencial dt aparece en numerador y denominador.

    It also does not require assuming a particular photometric precision.
    """

    t = np.asarray(
        t,
        dtype=float,
    )

    A_truth = np.asarray(
        A_truth,
        dtype=float,
    )

    A_fit = np.asarray(
        A_fit,
        dtype=float,
    )

    # --------------------------------------------------------
    # Check array sizes
    # --------------------------------------------------------

    if not (
        len(t)
        == len(A_truth)
        == len(A_fit)
    ):

        raise ValueError(
            "t, A_truth, and A_fit must have the same length."
        )

    # --------------------------------------------------------
    # Mask of valid values
    # --------------------------------------------------------

    valid = (
        np.isfinite(t)
        & np.isfinite(A_truth)
        & np.isfinite(A_fit)
    )

    if np.count_nonzero(valid) < 2:

        return np.nan

    t_valid = t[valid]
    A_truth_valid = A_truth[valid]
    A_fit_valid = A_fit[valid]
    w_valid = (np.ones_like(t_valid) if weight is None
               else np.asarray(weight, dtype=float)[valid])

    # --------------------------------------------------------
    # Ordenar temporalmente por seguridad
    # --------------------------------------------------------

    order = np.argsort(
        t_valid
    )

    t_valid = t_valid[order]

    A_truth_valid = (
        A_truth_valid[order]
    )

    A_fit_valid = (
        A_fit_valid[order]
    )

    w_valid = w_valid[order]

    # --------------------------------------------------------
    # Residual irreducible BSPL - PSPL
    # --------------------------------------------------------

    delta_A = (
        A_truth_valid
        - A_fit_valid
    )

    # --------------------------------------------------------
    # Total microlensing signal relative to the A = 1 baseline
    # --------------------------------------------------------

    signal_A = (
        A_truth_valid
        - 1.0
    )

    # --------------------------------------------------------
    # Norma L2 al cuadrado
    # --------------------------------------------------------

    numerator = _trapezoid(
        w_valid * delta_A**2,
        x=t_valid,
    )

    denominator = _trapezoid(
        w_valid * signal_A**2,
        x=t_valid,
    )

    # --------------------------------------------------------
    # Robustez
    # --------------------------------------------------------

    if (
        not np.isfinite(numerator)
        or numerator < 0
    ):

        return np.nan

    if (
        not np.isfinite(denominator)
        or denominator <= 0
    ):

        return np.nan

    # --------------------------------------------------------
    # D
    # --------------------------------------------------------

    D = np.sqrt(
        numerator / denominator
    )

    if not np.isfinite(D):

        return np.nan

    return float(D)


# ============================================================
# Main function
# ============================================================

def run_grid_and_save_npz_kepler(
    out_npz_path: str,
    t: np.ndarray,

    # truth PSPL-like trajectory params
    t0_true: float,
    u0_true: float,
    tE_true: float,

    # xallarap angular params
    phi_true: float,
    i_true: float,
    qflux_true: float,
    theta_true: float,

    # physical params for Kepler consistency
    M1_Msun: float,
    M2_Msun: float,
    rEhat_AU: float,

    # grid (P is scanned)
    P_grid: np.ndarray,

    # fixed photometric wrapper
    msource_true: float = 1.0,
    mtotal_true: float = 0.0,

    # legacy wrapper configuration; the intrinsic PSPL fit
    # is always performed in magnification space
    use_magnification_fit: bool = False,

    # storage
    store_curves: bool = True,

    # ========================================================
    # Additional configuration
    # ========================================================

    override_xiE: float | None = None,

    set_flux_from_truth_photometry: bool = True,

    rms_on_magnification: bool = True,

    # weight A_truth**(-weight_power) in the PSPL objective and in D
    # (0: uniform, the default D; 1: photon noise; 2: constant magnitude errors)
    weight_power: float = 0.0,

    # Roman F146 noise weights (roman_noise_weight), (source AB mag, blend ratio
    # g = F_B/F_S); replaces weight_power when given
    noise_f146: tuple | None = None,

    # also fit the best static configuration of the true pair (fit_static_pair):
    # D_ORB = D(truth - static pair), D_STATIC_PAIR = D(static pair - its PSPL)
    static_pair_fit: bool = False,
):

    """
    For each period:

    1) Generate the true BSPL/xallarap model.
    2) Build the theoretical photometry.
    3) Ajusta un PSPL variando [t0, u0, tE].
    4) Compute the residual metrics.
    5) Save the results to an NPZ file.

    Stored metrics
    ------------------
    RMS
        RMS del residual.

    MAXABS
        Maximum absolute residual.

    D
        Normalized distance between the BSPL light curve and its best
        PSPL fit:

            D = sqrt[
                    integral (A_BSPL - A_PSPL)^2 dt
                    --------------------------------
                    integral (A_BSPL - 1)^2 dt
                ]

        This metric is always computed in magnification space.

    TDEV
        FWHM temporal de la feature dominante de |residual|.

    TFWHM
        Alias de TDEV.

    TDEV_CENSORED
        True when the region above half maximum reaches
        either edge of the time window.

    Q_A
        sqrt(chi2/N), following the original implementation.
    """

    P_grid = np.asarray(
        P_grid,
        dtype=float,
    )

    t = np.asarray(
        t,
        dtype=float,
    )

    # ========================================================
    # Mass ratio y masa total
    # ========================================================

    q_mass_true = float(
        M2_Msun / M1_Msun
    )

    Mtot_Msun = float(
        M1_Msun + M2_Msun
    )

    n_P = len(P_grid)
    n_t = len(t)

    # ========================================================
    # Result arrays
    # ========================================================

    RMS = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    MAXABS = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    # ========================================================
    # NUEVO:
    # Normalized degeneracy metric
    # ========================================================

    D = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    # ========================================================
    # FWHM duration of the dominant feature
    # ========================================================

    TDEV = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    # ========================================================
    # indica si el FWHM toca el borde temporal
    # ========================================================

    TDEV_CENSORED = np.zeros(
        n_P,
        dtype=bool,
    )

    DT0 = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    DU0 = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    DTE = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    SUCCESS = np.zeros(
        n_P,
        dtype=bool,
    )

    Q_A = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    BEST_T0U0TE = np.full(
        (n_P, 3),
        np.nan,
        dtype=float,
    )

    D_ORB = np.full(n_P, np.nan)
    D_STATIC_PAIR = np.full(n_P, np.nan)
    STATIC_PAIR_X = np.full((n_P, 4), np.nan)     # t0, u0, tE, a of the best static pair
    STATIC_PAIR_DA = np.full(n_P, np.nan)         # a - a(t0), radians

    XI_E = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    A_AU = np.full(
        n_P,
        np.nan,
        dtype=float,
    )

    # ========================================================
    # Save complete light curves
    # ========================================================

    if store_curves:

        A_truth_grid = np.full(
            (n_P, n_t),
            np.nan,
            dtype=np.float32,
        )

        A_fit_grid = np.full(
            (n_P, n_t),
            np.nan,
            dtype=np.float32,
        )

        F_truth_grid = np.full(
            (n_P, n_t),
            np.nan,
            dtype=np.float32,
        )

        F_fit_grid = np.full(
            (n_P, n_t),
            np.nan,
            dtype=np.float32,
        )

    # ========================================================
    # Loop over period
    # ========================================================

    for j_P, P in enumerate(P_grid):

        try:

            omega = (
                2.0 * np.pi / P
            )

            # =================================================
            # xiE: Kepler o override
            # =================================================

            if override_xiE is None:

                a_AU = a_from_P_kepler_days(
                    P,
                    Mtot_Msun,
                )

                xiE = (
                    a_AU
                    / float(rEhat_AU)
                )

            else:

                xiE = float(
                    override_xiE
                )

                a_AU = (
                    xiE
                    * float(rEhat_AU)
                )

            A_AU[j_P] = a_AU
            XI_E[j_P] = xiE

            xi_para = (
                xiE
                * np.cos(theta_true)
            )

            xi_perp = (
                xiE
                * np.sin(theta_true)
            )

            # =================================================
            # Evento
            # =================================================

            ev = build_sim_event(
                t,
                mag0=19.0,
                emag=0.01,
                filt="G",
            )

            # =================================================
            # True BSPL/xallarap model
            # =================================================

            model_xal = PSPL_model.PSPLmodel(
                ev,
                parallax=["None", 0.0],
                double_source=[
                    "Circular",
                    t0_true,
                ],
            )

            model_xal.define_model_parameters()

            ZP = 27.615

            fsource_true = mag_to_flux(
                msource_true,
                zp=ZP,
            )

            ftotal_true = mag_to_flux(
                mtotal_true,
                zp=ZP,
            )

            fblend_true = 0.0

            params_xal = [
                t0_true,
                u0_true,
                tE_true,
                xi_para,
                xi_perp,
                omega,
                phi_true,
                i_true,
                q_mass_true,
                qflux_true,
                fsource_true,
                ftotal_true,
            ]

            py_params_xal = (
                model_xal.compute_pyLIMA_parameters(
                    params_xal
                )
            )

            # =================================================
            # True magnification light curve
            # =================================================

            A_truth = (
                model_xal.model_magnification(
                    ev.telescopes[0],
                    py_params_xal,
                )
                / (1.0 + qflux_true)
            )

            A_truth = np.asarray(
                A_truth,
                dtype=float,
            )

            # =================================================
            # True light curve in flux
            # =================================================

            F_truth = (
                model_xal.compute_the_microlensing_model(
                    ev.telescopes[0],
                    py_params_xal,
                )["photometry"]
            )

            F_truth = np.asarray(
                F_truth,
                dtype=float,
            )

            # =================================================
            # Data construction
            # =================================================

            if set_flux_from_truth_photometry:

                ev.telescopes[0].lightcurve[
                    "flux"
                ] = F_truth

            else:

                if use_magnification_fit:

                    ev.telescopes[0].lightcurve[
                        "flux"
                    ] = A_truth

                else:

                    ev.telescopes[0].lightcurve[
                        "flux"
                    ] = F_truth

            # =================================================
            # Modelo PSPL
            # =================================================

            model_pspl = PSPL_model.PSPLmodel(
                ev,
                parallax=["None", 0.0],
                double_source=["None", 0.0],
            )

            model_pspl.define_model_parameters()

            # =================================================
            # Fit [t0, u0, tE]
            # =================================================

            x0 = np.array(
                [
                    t0_true,
                    u0_true,
                    tE_true,
                ],
                dtype=float,
            )

            weight = (roman_noise_weight(A_truth, noise_f146) if noise_f146 is not None
                      else None if weight_power == 0.0
                      else np.asarray(A_truth, dtype=float) ** (-weight_power))

            res = so.minimize(
                intrinsic_magnification_objective,
                x0=x0,
                args=(
                    t,
                    A_truth,
                    weight,
                ),
                method="Nelder-Mead",
                options=dict(
                    maxiter=20000,
                    xatol=1e-10,
                    fatol=1e-12,
                ),
            )

            if not res.success:

                SUCCESS[j_P] = False
                continue

            best = np.asarray(
                res.x,
                dtype=float,
            )

            BEST_T0U0TE[
                j_P,
                :
            ] = best

            # =================================================
            # PSPL reconstruction
            # =================================================

            best_full = np.concatenate(
                [
                    best,
                    [
                        fsource_true,
                        ftotal_true,
                    ],
                ]
            )

            py_params_best = (
                model_pspl.compute_pyLIMA_parameters(
                    best_full
                )
            )

            A_fit = (
                model_pspl.model_magnification(
                    ev.telescopes[0],
                    py_params_best,
                )
            )

            A_fit = np.asarray(
                A_fit,
                dtype=float,
            )

            F_fit = (
                model_pspl.compute_the_microlensing_model(
                    ev.telescopes[0],
                    py_params_best,
                )["photometry"]
            )

            F_fit = np.asarray(
                F_fit,
                dtype=float,
            )

            # =================================================
            # Residual used for RMS/MAXABS/TDEV
            # =================================================

            if rms_on_magnification:

                resid = (
                    A_truth
                    - A_fit
                )

            else:

                resid = (
                    np.asarray(
                        ev.telescopes[0]
                        .lightcurve["flux"]
                        .value,
                        dtype=float,
                    )
                    -
                    F_fit
                )

            # =================================================
            # Q_A
            # =================================================

            mag_truth = flux_to_mag(
                F_truth
            )

            mag_fit = flux_to_mag(
                F_fit
            )

            mask = (
                (mag_truth >= 12.0)
                & (mag_truth <= 27.0)
                & (mag_fit >= 12.0)
                & (mag_fit <= 27.0)
            )

            F_truth_m = F_truth[
                mask
            ]

            F_fit_m = F_fit[
                mask
            ]

            err_truth = sigma_flux_from_flux(
                F_truth_m
            )

            err_fit = sigma_flux_from_flux(
                F_fit_m
            )

            residuals = (
                F_truth_m
                - F_fit_m
            )

            if len(residuals) > 0:

                q_A = (
                    np.sum(
                        (
                            residuals
                            / err_truth
                        ) ** 2
                    )
                    / len(residuals)
                )

                Q_A[j_P] = q_A

            # =================================================
            # RMS
            # =================================================

            RMS[j_P] = float(
                np.sqrt(
                    np.mean(
                        resid**2
                    )
                )
            )

            # =================================================
            # Maximum absolute residual
            # =================================================

            MAXABS[j_P] = float(
                np.max(
                    np.abs(resid)
                )
            )

            # =================================================
            # NUEVO:
            # D = mismatch BSPL--PSPL normalizado
            #
            # IMPORTANTE:
            # is ALWAYS computed in magnification space:
            #
            #             ∫(A_truth - A_fit)^2 dt
            # D^2 =      -------------------------
            #             ∫(A_truth - 1)^2 dt
            #
            # No depende de rms_on_magnification.
            # =================================================

            D[j_P] = compute_D_metric(
                t=t,
                A_truth=A_truth,
                A_fit=A_fit,
                weight=weight,
            )

            # =================================================
            # t_dev / t_FWHM
            # =================================================

            t_dev, censored = compute_tdev_fwhm(
                t,
                resid,
            )

            TDEV[j_P] = t_dev

            TDEV_CENSORED[
                j_P
            ] = censored

            # =================================================
            # Parameter biases
            # =================================================

            DT0[j_P] = (
                best[0]
                - t0_true
            )

            DU0[j_P] = (
                best[1]
                - u0_true
            )

            DTE[j_P] = (
                best[2]
                - tE_true
            )

            # =================================================
            # Best static configuration of the true pair
            # =================================================

            if static_pair_fit:
                traj = model_xal.sources_trajectory(
                    ev.telescopes[0], py_params_xal, data_type="photometry")
                s1x, s1y, s2x, s2y = (np.asarray(v, dtype=float) for v in traj[:4])
                x_frozen, s_sep = frozen_static_pair(t, t0_true, tE_true,
                                                     s1x, s1y, s2x, s2y)
                a0 = x_frozen[3]
                x_sp, A_sp = fit_static_pair(t, A_truth, x_frozen, s_sep, qflux_true,
                                             weight=weight)
                D_ORB[j_P] = compute_D_metric(t=t, A_truth=A_truth, A_fit=A_sp,
                                              weight=weight)
                w_sp = (roman_noise_weight(A_sp, noise_f146) if noise_f146 is not None
                        else None if weight_power == 0.0 else A_sp ** (-weight_power))
                r_sp = so.minimize(
                    intrinsic_magnification_objective, x0=x_sp[:3],
                    args=(t, A_sp, w_sp), method="Nelder-Mead",
                    options=dict(maxiter=20000, xatol=1e-10, fatol=1e-12))
                A_sp_fit = pspl_magnification(t, *r_sp.x)
                if A_sp_fit is not None:
                    D_STATIC_PAIR[j_P] = compute_D_metric(t=t, A_truth=A_sp,
                                                          A_fit=A_sp_fit, weight=w_sp)
                STATIC_PAIR_X[j_P] = x_sp
                STATIC_PAIR_DA[j_P] = (x_sp[3] - a0 + np.pi) % (2.0 * np.pi) - np.pi

            # =================================================
            # Save light curves
            # =================================================

            if store_curves:

                A_truth_grid[
                    j_P,
                    :
                ] = np.asarray(
                    A_truth,
                    dtype=np.float32,
                )

                A_fit_grid[
                    j_P,
                    :
                ] = np.asarray(
                    A_fit,
                    dtype=np.float32,
                )

                F_truth_grid[
                    j_P,
                    :
                ] = np.asarray(
                    F_truth,
                    dtype=np.float32,
                )

                F_fit_grid[
                    j_P,
                    :
                ] = np.asarray(
                    F_fit,
                    dtype=np.float32,
                )

            SUCCESS[
                j_P
            ] = True

        except Exception as error:

            SUCCESS[
                j_P
            ] = False

            print(
                f"[ERROR] "
                f"P={P:.6g} d: "
                f"{error}"
            )

            continue

    # ========================================================
    # Payload
    # ========================================================

    payload = dict(

        t=t,

        P_grid=P_grid,

        xiE_of_P=XI_E,

        a_AU_of_P=A_AU,

        # ====================================================
        # Metrics
        # ====================================================

        RMS=RMS,

        MAXABS=MAXABS,

        # NUEVO
        D=D,

        TDEV=TDEV,

        # Explicit alias
        TFWHM=TDEV,

        TDEV_CENSORED=TDEV_CENSORED,

        # ====================================================
        # Biases
        # ====================================================

        DT0=DT0,

        DU0=DU0,

        DTE=DTE,

        SUCCESS=SUCCESS,

        BEST_T0U0TE=BEST_T0U0TE,

        static_pair_fit=np.bool_(static_pair_fit),

        D_ORB=D_ORB,

        D_STATIC_PAIR=D_STATIC_PAIR,

        STATIC_PAIR_X=STATIC_PAIR_X,

        STATIC_PAIR_DA=STATIC_PAIR_DA,

        Q_A=np.sqrt(Q_A),


        # ================================================
        # Numerical provenance
        # ================================================

        fit_objective=np.array(FIT_OBJECTIVE),

        weight_power=np.float64(weight_power),

        noise_f146=np.asarray(noise_f146 if noise_f146 is not None
                              else (np.nan, np.nan), dtype=float),

        code_commit=np.array(CODE_COMMIT),

        code_dirty=np.bool_(CODE_DIRTY),

        n_time=np.int64(n_t),

        n_period=np.int64(n_P),

        time_min=np.float64(np.min(t)),

        time_max=np.float64(np.max(t)),

        n_success=np.int64(np.count_nonzero(SUCCESS)),

        n_failed=np.int64(n_P - np.count_nonzero(SUCCESS)),

        q_mass_true=np.float64(q_mass_true),

        Mtot_Msun=np.float64(Mtot_Msun),

        qflux_true=np.float64(qflux_true),

        rEhat_AU=np.float64(rEhat_AU),

        store_curves=np.bool_(store_curves),
        truth=np.array(
            [
                t0_true,
                u0_true,
                tE_true,
                phi_true,
                i_true,
                M1_Msun,
                M2_Msun,
                rEhat_AU,
                qflux_true,
                theta_true,
                fsource_true,
                fblend_true,
                float(
                    use_magnification_fit
                ),
                (
                    -1.0
                    if override_xiE is None
                    else float(
                        override_xiE
                    )
                ),
                float(
                    set_flux_from_truth_photometry
                ),
                float(
                    rms_on_magnification
                ),
            ],
            dtype=float,
        ),
    )

    # ========================================================
    # Save complete light curves
    # ========================================================

    if store_curves:

        payload[
            "A_truth_grid"
        ] = A_truth_grid

        payload[
            "A_fit_grid"
        ] = A_fit_grid

        payload[
            "F_truth_grid"
        ] = F_truth_grid

        payload[
            "F_fit_grid"
        ] = F_fit_grid

    # ========================================================
    # Save output
    # ========================================================

    np.savez_compressed(
        out_npz_path,
        **payload,
    )

    print(
        f"Saved: {out_npz_path} | "
        f"fits={np.count_nonzero(SUCCESS)}/{n_P} | "
        f"failed={n_P - np.count_nonzero(SUCCESS)}"
    )


# ============================================================
# EXECUTION EXAMPLE
# ============================================================

if __name__ == "__main__":

    t0_true = 50.0
    u0_true = 0.1
    tE_true = 173.0

    t = np.linspace(
        t0_true - 3.5 * tE_true,
        t0_true + 3.5 * tE_true,
        10000,
    )

    phi_true = 0.0
    i_true = np.pi / 2.0
    theta_true = 0.0
    qflux_true = 0.0

    M1 = 2.0
    M2 = 1.0
    rEhat = 5.0

    P_grid = np.logspace(
        1,
        5,
        60,
    )

    run_grid_and_save_npz_kepler(
        out_npz_path="scan_kepler.npz",
        t=t,
        t0_true=t0_true,
        u0_true=u0_true,
        tE_true=tE_true,
        phi_true=phi_true,
        i_true=i_true,
        qflux_true=qflux_true,
        theta_true=theta_true,
        M1_Msun=M1,
        M2_Msun=M2,
        rEhat_AU=rEhat,
        P_grid=P_grid,
        msource_true=24.0,
        mtotal_true=24.0,
        override_xiE=None,
        set_flux_from_truth_photometry=True,
        rms_on_magnification=True,
        store_curves=True,
    )

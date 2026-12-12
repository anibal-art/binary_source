#!/usr/bin/env python3
"""
Two binary-source events (one luminous source, q_f = 0): trajectory in the
(tau, beta) plane above the light curve, sharing the time axis, with the
best-fitting PSPL model and its mismatch D_BSPL-PSPL.

The luminous star moves around the reference trajectory (t0, u0, tE) by at
most 2 xi_E, so its minimum separation from the lens satisfies

    max(0, u0 - 2 xi_E) <= u_min <= u0 ,

and u0 does not set the peak magnification:

  (a) u0 = 0.3, small orbit       -> peak close to A(u0)
  (b) u0 = 0.3, xi_E = 0.3        -> peak well above A(u0)

The best-fitting PSPL model and D are those of the paper (Section 3):
plot_lightcurve_examples.fit_pspl (Nelder-Mead on the integrated squared
magnification difference over +-3.5 tE, started at the true (t0, u0, tE),
fluxes fixed) and plot_lightcurve_examples.intrinsic_distance.

All light curves and trajectories come from pyLIMA through
plot_lightcurve_examples.build_binary_source_state. Each case is one
physical system (masses, tE, rEhat in CASES) that gives the required xi_E;
the time axis is tau = (t - t0)/tE.

Output: figures/figures_lightcurves/u0_peak_examples.{pdf,png}; with --no-fit,
figures/figures_lightcurves/u0_peak_examples_simulated.{pdf,png}, the same two
simulated events without the PSPL fit (the fit and D are still printed).
With --case K, only CASES[K] is drawn, in one column and without a panel letter
(output stem u0_peak_example_simulated with --no-fit, u0_peak_example otherwise).

--compute simulates and fits the cases and stores them in
results/lightcurve_figures/u0_peak_case{K}.npz; without it the script only reads
those files and draws the figure.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, NullFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_lightcurve_examples as ple                                     # noqa: E402
from pyLIMA.models import PSPL_model                                       # noqa: E402
from paper_style import (apply_paper_style, fig_width, save_figure, sci_tex,  # noqa: E402
                         C_BLUE, C_VERMILION, LW_MAIN, LW_THIN, FS_ANNOT, FS_PANEL)

WINDOW_TE = 3.5        # time window of the light curve and of D [tE]
N_POINTS = 20_000
YEAR_D = 365.25

# u0, xi_E (luminous star), P/tE, alpha, phi, inclination, and one physical
# realisation: luminous mass M1, companion mass M2 (dark), tE [d]
CASES = [
    dict(u0=0.3, xiE=0.03, pte=3.0, alpha=0.0, phi=0.0, inc=np.pi / 2,
         M1=2.0, M2=1.0, tE=30.0),
    dict(u0=0.3, xiE=0.3, pte=1.5, alpha=0.7222 * np.pi, phi=1.1667 * np.pi,
         inc=np.pi / 2, M1=1.0, M2=1.4, tE=150.0),
]


def pspl_A(u):
    return (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))


def rehat_for(case):
    """rEhat [AU] that gives the requested xi_E for this physical system."""
    mtot, qM = case["M1"] + case["M2"], case["M2"] / case["M1"]
    P = case["pte"] * case["tE"]
    a_rel = (mtot * (P / YEAR_D) ** 2) ** (1.0 / 3.0)
    return qM / (1.0 + qM) * a_rel / case["xiE"]


def compute(case):
    tE, t0 = case["tE"], 0.0
    t = np.linspace(t0 - WINDOW_TE * tE, t0 + WINDOW_TE * tE, N_POINTS)
    mtot, qM = case["M1"] + case["M2"], case["M2"] / case["M1"]
    state = ple.build_binary_source_state(
        t=t, P_days=case["pte"] * tE, t0_true=t0, u0_true=case["u0"], tE_true=tE,
        Mtot_source_Msun=mtot, M_lens_Msun=ple.M_LENS, Dl_kpc=ple.DL_KPC,
        Ds_kpc=ple.DS_KPC, rEhat_AU=rehat_for(case), xi_source=ple.XI_SOURCE,
        theta=case["alpha"], phi0=case["phi"], lambda_xi=case["inc"],
        q_mass=qM, qflux=0.0)
    xiE1 = state["kepler_info"]["xi_E1"]
    assert np.isclose(xiE1, case["xiE"], rtol=1e-10), (xiE1, case["xiE"])

    # reference PSPL trajectory with the true (t0, u0, tE): no fit
    ev = state["event"]
    pspl = PSPL_model.PSPLmodel(ev, parallax=["None", 0.0], double_source=["None", 0.0])
    pspl.define_model_parameters()
    pp = pspl.compute_pyLIMA_parameters([t0, case["u0"], tE, state["fs"], state["ftotal"]])
    tr = pspl.sources_trajectory(ev.telescopes[0], pp, data_type="photometry")

    # best-fitting PSPL and D, as in the paper
    fit = ple.fit_pspl(ev, state["A"], t, t0, case["u0"], tE, state["fs"], state["ftotal"])
    D = ple.intrinsic_distance(t, state["A"], fit["A_fit"])

    s1x, s1y = state["source1_x"], state["source1_y"]
    u1 = np.hypot(s1x, s1y)
    k = int(np.argmin(u1))
    return dict(tau=(t - t0) / tE, A=state["A"], A_fit=fit["A_fit"], D=D,
                best_fit=fit["best_fit"], fx=fit["x"], fy=fit["y"],
                s1x=s1x, s1y=s1y, s2x=state["source2_x"], s2y=state["source2_y"],
                px=ple._arr(tr[0]), py=ple._arr(tr[1]), k0=int(np.argmin(np.abs(t - t0))),
                kmin=k, umin=float(u1[k]), Amax=float(np.max(state["A"])),
                rehat=rehat_for(case), P=case["pte"] * tE,
                vratio=2 * np.pi * case["xiE"] / case["pte"])


def case_path(k):
    return ple.FIGDATA / f"u0_peak_case{k}.npz"


def store(k, out):
    ple.FIGDATA.mkdir(parents=True, exist_ok=True)
    np.savez(case_path(k), **{key: np.asarray(v) for key, v in out.items()})
    print("stored:", case_path(k))


def load(k):
    path = case_path(k)
    if not path.exists():
        raise SystemExit(f"{path} missing: run with --compute first")
    with np.load(path) as z:
        out = {key: z[key] for key in z.files}
    for key in ("k0", "kmin"):
        out[key] = int(out[key])
    for key in ("D", "umin", "Amax", "rehat", "P", "vratio"):
        out[key] = float(out[key])
    return out


def draw_case(fig, rect_traj, rect_lc, case, out, letter, xlim, show_fit=True):
    axA = fig.add_axes(rect_lc)
    axT = fig.add_axes(rect_traj, sharex=axA)

    # ---------------- trajectories in the (tau, beta) plane -----------------
    # pyLIMA returns lens-relative positions as -(tau, beta); flip the sign so
    # that the reference trajectory is beta = u0 and tau = (t - t0)/tE.
    s1t, s1b = -out["s1x"], -out["s1y"]
    s2t, s2b = -out["s2x"], -out["s2y"]
    pt, pb = -out["px"], -out["py"]
    ft, fb = -out["fx"], -out["fy"]
    axT.axhline(0.0, color="0.85", lw=0.5, zorder=0)
    axT.axvline(0.0, color="0.85", lw=0.5, zorder=0)
    axT.plot(s2t, s2b, color="0.55", lw=LW_THIN, zorder=2)
    #axT.plot(pt, pb, color=C_BLUE, lw=LW_THIN, ls=":", zorder=3)
    if show_fit:
        axT.plot(ft, fb, color=C_VERMILION, lw=LW_MAIN, ls="--", zorder=4)
    axT.plot(s1t, s1b, color="k", lw=LW_MAIN, zorder=5)
    k0, km = out["k0"], out["kmin"]
    axT.plot(s1t[k0], s1b[k0], "o", ms=4, mfc="white", mec="k", zorder=6)
    axT.plot(s1t[km], s1b[km], "o", ms=4, mfc="k", mec="k", zorder=6)
    axT.plot([0.0], [0.0], marker="+", ms=7, mew=1.1, color="k", ls="none", zorder=7)
    ys = np.concatenate([s1b, pb, fb if show_fit else s2b, [0.0]])
    pad = 0.12 * (ys.max() - ys.min())
    axT.set_ylim(ys.min() - pad, ys.max() + pad)
    axT.set_ylabel(r"$\beta$")
    axT.tick_params(labelbottom=False)
    axT.yaxis.set_major_locator(MaxNLocator(nbins=4))

    D_tex = sci_tex(out["D"], sig=2).strip("$")
    if letter:
        fig.text(rect_traj[0] - 0.07, rect_traj[1] + rect_traj[3] + 0.006, f"({letter})",
                 ha="left", va="bottom", fontsize=FS_PANEL)
    fig.text(rect_traj[0], rect_traj[1] + rect_traj[3] + 0.006,
             rf"$u_0={case['u0']:g}$, $\xi_E={case['xiE']:g}$, $P/t_E={case['pte']:g}$"
             + ("," + "\n" + rf"$\mathcal{{D}}={D_tex}$" if show_fit else ""),
             ha="left", va="bottom", fontsize=FS_ANNOT)

    # ---------------- light curve -------------------------------------------
    tau = out["tau"]
    axA.plot(tau, out["A"], color="k", lw=LW_MAIN, zorder=3)
    if show_fit:
        axA.plot(tau, out["A_fit"], color=C_VERMILION, lw=LW_MAIN, ls="--", zorder=4)
    Au0 = pspl_A(case["u0"])
    #axA.axhline(Au0, color=C_BLUE, lw=LW_THIN, ls=":", zorder=2)
    axA.set_yscale("log")
    axA.set_ylim(0.9, max(out["Amax"], Au0, np.max(out["A_fit"]) if show_fit else 1.0) * 1.8)
    axA.yaxis.set_minor_formatter(NullFormatter())
    axA.text(0.03, 0.95, rf"$A_{{\max}}={out['Amax']:.3g}$" + "\n"
             + "\n" + rf"$u_{{\min}}={out['umin']:.2g}$",
             transform=axA.transAxes, ha="left", va="top", fontsize=FS_ANNOT - 1,
             linespacing=1.15)
    axA.set_xlim(*xlim)
    axA.xaxis.set_major_locator(MultipleLocator(1 if xlim[1] - xlim[0] < 10 else 2))
    axA.set_xlabel(r"$\tau=(t-t_0)/t_E$")
    axA.set_ylabel(r"$A$")
    return axT, axA


def main():
    show_fit = "--no-fit" not in sys.argv[1:]
    apply_paper_style(usetex="--no-usetex" not in sys.argv[1:])
    args = sys.argv[1:]
    single = "--case" in args
    ks = [int(args[args.index("--case") + 1])] if single else list(range(len(CASES)))
    cases = [CASES[k] for k in ks]
    if "--compute" in args:
        for k, c in zip(ks, cases):
            store(k, compute(c))
    outs = [load(k) for k in ks]
    for c, o in zip(cases, outs):
        t0f, u0f, tEf = o["best_fit"]
        print(f"u0={c['u0']:<4} xiE={c['xiE']:<5} P/tE={c['pte']:<4} | "
              f"M1={c['M1']} M2={c['M2']} tE={c['tE']:.0f} d P={o['P']:.0f} d "
              f"rEhat={o['rehat']:.2f} AU | u_min={o['umin']:.3f} A_max={o['Amax']:.2f} "
              f"A(u0)={pspl_A(c['u0']):.3f} | v_orb/v_rel={o['vratio']:.2f} | "
              f"best PSPL t0={t0f:.4g} u0={u0f:.4g} tE={tEf:.4g} | D={o['D']:.3g}")

    # layout in inches (per case: header, trajectory, light curve)
    W = fig_width(1.0)
    h_head, h_tr, gap, h_lc, h_xl = 0.45, 1.25, 0.06, 1.25, 0.50
    h_case = h_head + h_tr + gap + h_lc + h_xl
    h_leg = 0.55
    n_rows = (len(cases) + 1) // 2
    H = n_rows * h_case + h_leg
    fig = plt.figure(figsize=(W, H))
    colx = (0.13,) if single else (0.085, 0.585)
    w = 0.83 if single else 0.395
    for i, (c, o) in enumerate(zip(cases, outs)):
        r, col = divmod(i, 2)
        y_case = H - (r + 1) * h_case                     # bottom of this case block
        y_lc = y_case + h_xl
        y_tr = y_lc + h_lc + gap
        rect_lc = [colx[col], y_lc / H, w, h_lc / H]
        rect_tr = [colx[col], y_tr / H, w, h_tr / H]
        draw_case(fig, rect_tr, rect_lc, c, o, None if single else "abcd"[i],
                  (-WINDOW_TE, WINDOW_TE), show_fit)

    handles = [Line2D([], [], color="k", lw=LW_MAIN),
               Line2D([], [], color="0.55", lw=LW_THIN),
               Line2D([], [], color=C_VERMILION, lw=LW_MAIN, ls="--"),
              # Line2D([], [], color=C_BLUE, lw=LW_THIN, ls=":"),
               Line2D([], [], marker="o", ms=4, mfc="white", mec="k", ls="none"),
               Line2D([], [], marker="o", ms=4, mfc="k", mec="k", ls="none"),
               Line2D([], [], marker="+", ms=7, mew=1.1, color="k", ls="none")]
    labels = ["luminous source (BSPL)", "dark companion", "best-fitting PSPL",
              r"luminous source at $t_0$",
              "closest approach", "lens"]
    if not show_fit:
        del handles[2], labels[2]
    fig.legend(handles, labels, loc="lower center", ncol=4 if show_fit else 3,
               bbox_to_anchor=(0.5, 0.005),
               fontsize=FS_ANNOT - 1.5, handlelength=1.6, columnspacing=1.0)
    name = "u0_peak_example" if single else "u0_peak_examples"
    stem = ple.OUTDIR / (name if show_fit else name + "_simulated")
    save_figure(fig, stem)
    plt.close(fig)
    print("saved:", stem.with_suffix(".png"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Light curves and trajectories showing that u0 does not set the peak
magnification of a binary-source event (one luminous source, q_f = 0).

The luminous star moves around the PSPL trajectory (t0, u0, tE) by at most
2 xi_E, so its minimum separation from the lens satisfies

    max(0, u0 - 2 xi_E) <= u_min <= u0 .

Four cases (all light curves and trajectories from pyLIMA through
plot_lightcurve_examples.build_binary_source_state):

  (a) u0 = 0.3, small orbit            -> peak close to A(u0)
  (b) u0 = 0.3, xi_E = 0.3             -> peak well above A(u0)
  (c) u0 = 1.5, xi_E = 1.0             -> high magnification with u0 > 1
  (d) u0 = 6,   xi_E = 3.5             -> high magnification with u0 = 6

The light curve depends only on (u0, xi_E, P/tE) and the orientation, so
the time axis is tau = (t - t0)/tE. Each case is built from one physical
system (masses, tE, rEhat listed in CASES) that gives the required xi_E;
the ratio v_orb/v_rel = 2 pi xi_E / (P/tE) of the orbital speed of the
luminous star to the lens-source relative speed is printed for each case.

Output: figures/figures_lightcurves/u0_peak_examples.{pdf,png}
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
from paper_style import (apply_paper_style, fig_width, save_figure,      # noqa: E402
                         C_VERMILION, LW_MAIN, LW_THIN, FS_ANNOT, FS_PANEL)

WINDOW_TE = 3.5        # time window of the simulated light curve [tE]
N_POINTS = 20_000
YEAR_D = 365.25

# name, u0, xi_E (luminous star), P/tE, alpha, phi, inclination, and one
# physical realisation: luminous mass M1, companion mass M2 (dark), tE [d]
CASES = [
    dict(u0=0.3, xiE=0.03, pte=3.0, alpha=0.0, phi=0.0, inc=np.pi / 2,
         M1=2.0, M2=1.0, tE=30.0),
    dict(u0=0.3, xiE=0.3, pte=1.5, alpha=0.7222 * np.pi, phi=1.1667 * np.pi,
         inc=np.pi / 2, M1=1.0, M2=1.4, tE=150.0),
#    dict(u0=1.5, xiE=1.0, pte=2.0, alpha=1.9583 * np.pi, phi=0.1250 * np.pi,
#         inc=np.pi / 2, M1=1.0, M2=10.0, tE=150.0),
#    dict(u0=6.0, xiE=3.5, pte=2.0, alpha=1.4583 * np.pi, phi=0.0833 * np.pi,
#         inc=np.pi / 2, M1=1.0, M2=10.0, tE=300.0),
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

    # PSPL trajectory with the same (t0, u0, tE): no fit
    ev = state["event"]
    pspl = PSPL_model.PSPLmodel(ev, parallax=["None", 0.0], double_source=["None", 0.0])
    pspl.define_model_parameters()
    pp = pspl.compute_pyLIMA_parameters([t0, case["u0"], tE, state["fs"], state["ftotal"]])
    tr = pspl.sources_trajectory(ev.telescopes[0], pp, data_type="photometry")

    s1x, s1y = state["source1_x"], state["source1_y"]
    u1 = np.hypot(s1x, s1y)
    k = int(np.argmin(u1))
    return dict(tau=(t - t0) / tE, A=state["A"], s1x=s1x, s1y=s1y,
                s2x=state["source2_x"], s2y=state["source2_y"],
                px=ple._arr(tr[0]), py=ple._arr(tr[1]), k0=int(np.argmin(np.abs(t - t0))),
                kmin=k, umin=float(u1[k]), Amax=float(np.max(state["A"])),
                rehat=rehat_for(case), P=case["pte"] * tE,
                vratio=2 * np.pi * case["xiE"] / case["pte"])


def draw_case(fig, rect_traj, rect_lc, case, out, letter, xlim):
    axA = fig.add_axes(rect_lc)
    axT = fig.add_axes(rect_traj, sharex=axA)

    # ---------------- trajectories in the (tau, beta) plane -----------------
    # pyLIMA returns lens-relative positions as -(tau, beta); flip the sign so
    # that the PSPL trajectory is beta = u0 and tau = (t - t0)/tE.
    s1t, s1b = -out["s1x"], -out["s1y"]
    s2t, s2b = -out["s2x"], -out["s2y"]
    pt, pb = -out["px"], -out["py"]
    axT.axhline(0.0, color="0.85", lw=0.5, zorder=0)
    axT.axvline(0.0, color="0.85", lw=0.5, zorder=0)
    axT.plot(s2t, s2b, color="0.55", lw=LW_THIN, zorder=2)
    axT.plot(pt, pb, color=C_VERMILION, lw=LW_MAIN, ls="--", zorder=3)
    axT.plot(s1t, s1b, color="k", lw=LW_MAIN, zorder=4)
    k0, km = out["k0"], out["kmin"]
    axT.plot(s1t[k0], s1b[k0], "o", ms=4, mfc="white", mec="k", zorder=6)
    axT.plot(s1t[km], s1b[km], "o", ms=4, mfc="k", mec="k", zorder=6)
    axT.plot([0.0], [0.0], marker="+", ms=7, mew=1.1, color="k", ls="none", zorder=7)
    ys = np.concatenate([s1b, pb, [0.0]])
    pad = 0.12 * (ys.max() - ys.min())
    axT.set_ylim(ys.min() - pad, ys.max() + pad)
    axT.set_ylabel(r"$\beta$")
    axT.tick_params(labelbottom=False)
    axT.yaxis.set_major_locator(MaxNLocator(nbins=4))

    fig.text(rect_traj[0] - 0.07, rect_traj[1] + rect_traj[3] + 0.006, f"({letter})",
             ha="left", va="bottom", fontsize=FS_PANEL)
    fig.text(rect_traj[0], rect_traj[1] + rect_traj[3] + 0.006,
             rf"$u_0={case['u0']:g}$, $\xi_E={case['xiE']:g}$, $P/t_E={case['pte']:g}$",
             ha="left", va="bottom", fontsize=FS_ANNOT)

    # ---------------- light curve -------------------------------------------
    tau = out["tau"]
    axA.plot(tau, out["A"], color="k", lw=LW_MAIN, zorder=3)
    Au0 = pspl_A(case["u0"])
    axA.axhline(Au0, color=C_VERMILION, lw=LW_THIN, ls=":", zorder=2)
    axA.set_yscale("log")
    axA.set_ylim(0.9, max(out["Amax"], Au0) * 1.8)
    axA.yaxis.set_minor_formatter(NullFormatter())
    axA.text(0.03, 0.95, rf"$A_{{\max}}={out['Amax']:.3g}$" + "\n"
             + rf"$A(u_0)={Au0:.3g}$" + "\n" + rf"$u_{{\min}}={out['umin']:.2g}$",
             transform=axA.transAxes, ha="left", va="top", fontsize=FS_ANNOT - 1,
             linespacing=1.15)
    axA.set_xlim(*xlim)
    axA.xaxis.set_major_locator(MultipleLocator(1 if xlim[1] - xlim[0] < 10 else 2))
    axA.set_xlabel(r"$\tau=(t-t_0)/t_E$")
    axA.set_ylabel(r"$A$")
    return axT, axA


def main():
    apply_paper_style()
    outs = [compute(c) for c in CASES]
    for c, o in zip(CASES, outs):
        print(f"u0={c['u0']:<4} xiE={c['xiE']:<5} P/tE={c['pte']:<4} | "
              f"M1={c['M1']} M2={c['M2']} tE={c['tE']:.0f} d P={o['P']:.0f} d "
              f"rEhat={o['rehat']:.2f} AU | u_min={o['umin']:.3f} A_max={o['Amax']:.2f} "
              f"A(u0)={pspl_A(c['u0']):.3f} | v_orb/v_rel={o['vratio']:.2f}")

    # layout in inches (per case: header, trajectory, light curve)
    W = fig_width(1.0)
    h_head, h_tr, gap, h_lc, h_xl = 0.25, 1.25, 0.06, 1.25, 0.50
    h_case = h_head + h_tr + gap + h_lc + h_xl
    h_leg = 0.55
    H = 2 * h_case + h_leg
    fig = plt.figure(figsize=(W, H))
    colx = (0.085, 0.585)
    w = 0.395
    for i, (c, o) in enumerate(zip(CASES, outs)):
        r, col = divmod(i, 2)
        y_case = H - (r + 1) * h_case                     # bottom of this case block
        y_lc = y_case + h_xl
        y_tr = y_lc + h_lc + gap
        rect_lc = [colx[col], y_lc / H, w, h_lc / H]
        rect_tr = [colx[col], y_tr / H, w, h_tr / H]
        xlim = (-WINDOW_TE, WINDOW_TE)
        draw_case(fig, rect_tr, rect_lc, c, o, "abcd"[i], xlim)

    handles = [Line2D([], [], color="k", lw=LW_MAIN),
               Line2D([], [], color="0.55", lw=LW_THIN),
               Line2D([], [], color=C_VERMILION, lw=LW_MAIN, ls="--"),
               Line2D([], [], color=C_VERMILION, lw=LW_THIN, ls=":"),
               Line2D([], [], marker="o", ms=4, mfc="white", mec="k", ls="none"),
               Line2D([], [], marker="o", ms=4, mfc="k", mec="k", ls="none"),
               Line2D([], [], marker="+", ms=7, mew=1.1, color="k", ls="none")]
    labels = ["luminous source", "dark companion", r"PSPL trajectory $(t_0,u_0,t_E)$",
              r"PSPL peak $A(u_0)$", r"luminous source at $t_0$",
              "closest approach", "lens"]
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.005),
               fontsize=FS_ANNOT - 1.5, handlelength=1.6, columnspacing=1.0)
    stem = ple.OUTDIR / "u0_peak_examples"
    save_figure(fig, stem)
    plt.close(fig)
    print("saved:", stem.with_suffix(".png"))


if __name__ == "__main__":
    main()

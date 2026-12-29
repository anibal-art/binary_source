#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Intrinsic BSPL--PSPL maps in the exact variables of the one-luminous-source
problem: (u0, xi_E, P/tE), marginalised over the projected orbital geometry.

For one luminous source (q_f = 0) the magnification, written as a function of
tau = (t - t0)/tE, depends only on u0, xi_E, P/tE and the orientation
(alpha, phi, i). Masses, q_M, rEhat and tE enter only through

    xi_E = q_M / (1 + q_M) * a_rel / rEhat .

Every fit is done with degeneracy_fit.run_grid_and_save_npz_kepler, the same
routine used for all other intrinsic maps of the paper. That routine takes
the RELATIVE amplitude xi_rel through ``override_xiE``; we pass

    override_xiE = xi_E * (1 + q_M) / q_M

so that the luminous star moves with amplitude xi_E. Because only xi_E
matters for q_f = 0, the choice of (M1, M2) is irrelevant; we keep the
paper's M1 = 2, M2 = 1 Msun. tE is also irrelevant; we use tE = 30 d.

One call of run_grid_and_save_npz_kepler scans P/tE for a fixed
(u0, xi_E, geometry) and writes one NPZ. ``--summarize`` collects all NPZ
files into one summary with medians and 16/84th percentiles over geometry.

Geometry: index 0 is the reference geometry of the main text,
(theta, phi, i) = (0, 0, pi/2). Indices 1..N are isotropic random
orientations: theta, phi uniform in [0, 2 pi), sin(i) uniform in [-1, 1]
(pyLIMA's i is the complement of the usual inclination, so uniform sin(i)
is uniform cos(inclination)). The random geometries are drawn once from a
fixed seed and stored in the output.

Two luminous sources (--qM, --qf): with q_f > 0 the light curve depends on
(u0, xi_rel, P/tE, q_M, q_f) and the orientation. The grid is then read as
the RELATIVE amplitude xi_rel and passed unchanged through ``override_xiE``;
masses enter only through q_M (we use M1 = 1, M2 = q_M), and rEhat and tE are
again irrelevant. Requires --u0; the output directory name carries q_M and q_f.

Usage (from the repository root):
    python binary_source/scan_codes/scan_xiE_ptE.py --estimate
    python binary_source/scan_codes/scan_xiE_ptE.py --smoke
    python binary_source/scan_codes/scan_xiE_ptE.py
    python binary_source/scan_codes/scan_xiE_ptE.py --summarize
    python binary_source/scan_codes/scan_xiE_ptE.py --u0 0.01 0.3 1 --refine 2 --qM 0.5 --qf 0.05
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCAN_DIR = Path(__file__).resolve().parent
SOURCE_DIR = SCAN_DIR.parent
for p in (SOURCE_DIR, SCAN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from degeneracy_fit import FIT_OBJECTIVE, run_grid_and_save_npz_kepler  # noqa: E402
from final_config import (  # noqa: E402
    CODE_COMMIT, CODE_DIRTY, FINAL_N_TIME, MAX_WORKERS, final_output_dir,
)

# ============================================================
# Configuration (same physical defaults as run_final_scans.py)
# ============================================================

T0 = 50.0
TE = 30.0                      # irrelevant for the dimensionless maps
WINDOW_TE = 3.5
M1, M2 = 2.0, 1.0              # irrelevant for q_f = 0 once xi_E is fixed
Q_M = M2 / M1
REHAT_AU = 5.0                 # irrelevant once xi_E is fixed
MSOURCE = 24.0
MTOTAL = 24.0

U0_VALUES = np.array([0.03, 0.1, 0.3])
N_XI = 40
N_PTE = 40
XI_E_GRID = np.logspace(-3.0, 0.5, N_XI)        # amplitude of the luminous star
PTE_GRID = np.logspace(np.log10(0.3), np.log10(3000.0), N_PTE)
N_GEOMETRIES = 24                                # random, plus the reference one
GEOMETRY_SEED = 20261030

SMOKE = dict(u0=np.array([0.1]), xi=np.logspace(-2, 0, 3),
             pte=np.logspace(0, 2, 4), n_geo=2)

OUTPUT_NAME = "xiE_ptE_maps"


def geometries(n_random, seed=GEOMETRY_SEED, method="random", grid=(4, 8, 8)):
    """
    Rows (theta, phi, i). Row 0 is the main-text reference geometry.
    random: theta, phi uniform in [0, 2pi), sin i uniform in [-1, 1].
    sobol : scrambled Sobol sequence in the reduced domain theta in [0, pi/2),
            phi in [0, 2pi), sin i in [-1, 1]; (theta + pi, phi + pi) is the same
            orbit and (-theta, pi - phi) its mirror image traversed backwards in time,
            with the same D, D_ORB, D_STATIC_PAIR, DTE and DU0
            (validation/check_orientation_symmetry.py).
    grid  : grid[0] x grid[1] x grid[2] nodes at the centres of equal cells of
            theta in [0, pi/2), phi in [0, 2pi), sin i in [-1, 1] (the same reduced
            domain); every node stands for the same probability, so no weights.
    """
    if method == "grid":
        n_t, n_p, n_s = grid
        t = 0.5 * np.pi * (np.arange(n_t) + 0.5) / n_t
        p = 2.0 * np.pi * (np.arange(n_p) + 0.5) / n_p
        s = -1.0 + 2.0 * (np.arange(n_s) + 0.5) / n_s
        T, F, S = np.meshgrid(t, p, s, indexing="ij")
        rows = np.c_[T.ravel(), F.ravel(), np.arcsin(S.ravel())]
        return np.vstack([[0.0, 0.0, np.pi / 2.0], rows])
    if method == "sobol":
        from scipy.stats import qmc
        sampler = qmc.Sobol(d=3, scramble=True, seed=seed)
        m = int(round(np.log2(n_random)))
        u = sampler.random_base2(m) if 2 ** m == n_random else sampler.random(n_random)
        theta = 0.5 * np.pi * u[:, 0]
        phi = 2.0 * np.pi * u[:, 1]
        inc = np.arcsin(2.0 * u[:, 2] - 1.0)
    elif method == "random":
        rng = np.random.default_rng(seed)
        theta = rng.uniform(0.0, 2.0 * np.pi, n_random)
        phi = rng.uniform(0.0, 2.0 * np.pi, n_random)
        inc = np.arcsin(rng.uniform(-1.0, 1.0, n_random))
    else:
        raise ValueError(f"unknown orientation method {method!r}")
    ref = np.array([[0.0, 0.0, np.pi / 2.0]])
    return np.vstack([ref, np.c_[theta, phi, inc]])


def time_grid(window_te=WINDOW_TE):
    return np.linspace(T0 - window_te * TE, T0 + window_te * TE, FINAL_N_TIME)


def outfile_for(directory, i_u0, i_xi, i_geo):
    return Path(directory) / f"u0_{i_u0:02d}" / f"xi_{i_xi:03d}_geo_{i_geo:03d}.npz"


# Task files of other commits accepted as valid (comma-separated short hashes), for
# runs that extend an earlier one with more orientations when the fitting code is the
# same in both commits (check with git diff before using it). Each file keeps its own
# code_commit, so the summary still records where every value came from.
ACCEPTED_COMMITS = {CODE_COMMIT} | {c.strip() for c in os.environ.get(
    "BINARY_SOURCE_ACCEPT_COMMITS", "").split(",") if c.strip()}


def valid_npz(path, expected_P, weight_power=0.0, static_pair=False, noise=None):
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            return (np.allclose(d["P_grid"], expected_P, rtol=1e-12, atol=0.0)
                    and str(d["code_commit"].item()) in ACCEPTED_COMMITS
                    and not bool(d["code_dirty"].item())
                    and str(d["fit_objective"].item()) == FIT_OBJECTIVE
                    and (float(d["weight_power"]) == weight_power
                         if "weight_power" in d.files else weight_power == 0.0)
                    and (np.allclose(d["noise_f146"], noise) if noise is not None
                         else "noise_f146" not in d.files
                         or np.all(np.isnan(d["noise_f146"])))
                    and (not static_pair or ("static_pair_fit" in d.files
                                             and bool(d["static_pair_fit"]))))
    except Exception:
        return False


def grid_kwargs(u0, xi, geom, pte, q_pair, window_te=WINDOW_TE, weight_power=0.0,
                static_pair=False, t=None, store_curves=False, noise=None):
    """Arguments of run_grid_and_save_npz_kepler for one (u0, xi, orientation) task."""
    theta, phi, inc = geom
    q_m, q_f = q_pair
    return dict(
        t=time_grid(window_te) if t is None else np.asarray(t, dtype=float),
        t0_true=T0,
        u0_true=float(u0),
        tE_true=TE,
        phi_true=float(phi),
        i_true=float(inc),
        qflux_true=float(q_f),
        theta_true=float(theta),
        M1_Msun=M1 if q_f == 0.0 else 1.0,
        M2_Msun=M2 if q_f == 0.0 else float(q_m),
        rEhat_AU=REHAT_AU,
        P_grid=np.asarray(pte) * TE,
        msource_true=MSOURCE,
        mtotal_true=MTOTAL,
        override_xiE=(float(xi) * (1.0 + Q_M) / Q_M if q_f == 0.0   # xi_E -> xi_rel
                      else float(xi)),                              # grid is xi_rel
        set_flux_from_truth_photometry=True,
        rms_on_magnification=True,
        store_curves=bool(store_curves),
        weight_power=float(weight_power),
        noise_f146=None if noise is None else tuple(float(v) for v in noise),
        static_pair_fit=bool(static_pair),
    )


def worker(task):
    i_u0, u0, i_xi, xi, i_geo, geom, pte, q_pair, directory, *opt = task
    window_te, weight_power, static_pair, noise = (tuple(opt) + (False, None))[:4] if opt else (
        WINDOW_TE, 0.0, False, None)
    out = outfile_for(directory, i_u0, i_xi, i_geo)
    P_grid = np.asarray(pte) * TE
    if valid_npz(out, P_grid, weight_power, static_pair, noise):
        return "skip"
    out.parent.mkdir(parents=True, exist_ok=True)
    run_grid_and_save_npz_kepler(
        out_npz_path=str(out),
        **grid_kwargs(u0, xi, geom, pte, q_pair, window_te, weight_power, static_pair,
                      noise=noise))
    return "done"


def build_tasks(u0_values, xi_grid, pte_grid, geo, directory, q_pair=(Q_M, 0.0),
                window_te=WINDOW_TE, weight_power=0.0, static_pair=False, noise=None):
    return [(i_u0, float(u0), i_xi, float(xi), i_g, tuple(g), pte_grid, tuple(q_pair),
             str(directory), float(window_te), float(weight_power), bool(static_pair),
             noise)
            for i_u0, u0 in enumerate(u0_values)
            for i_xi, xi in enumerate(xi_grid)
            for i_g, g in enumerate(geo)]


def run(tasks, max_workers):
    done = skipped = failed = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=max_workers,
                             mp_context=mp.get_context("spawn")) as ex:
        futures = [ex.submit(worker, t) for t in tasks]
        for k, f in enumerate(as_completed(futures), start=1):
            try:
                if f.result() == "done":
                    done += 1
                else:
                    skipped += 1
            except Exception as error:      # noqa: BLE001
                failed += 1
                print("ERROR:", repr(error))
            if k % 50 == 0 or k == len(tasks):
                el = time.time() - t_start
                print(f"[{k}/{len(tasks)}] done={done} skipped={skipped} "
                      f"failed={failed} elapsed={el/60:.1f} min", flush=True)
    if failed:
        raise RuntimeError(f"{failed} tasks failed")


def _read_task_file(f, u0):
    """Quantities of one task file for summarize(); None if the file is missing."""
    if not f.exists():
        return None
    with np.load(f, allow_pickle=False) as d:
        ok = d["SUCCESS"]
        out = [np.where(ok, d["D"], np.nan), np.where(ok, d["DTE"] / TE, np.nan),
               np.where(ok, d["DU0"] / u0, np.nan), np.where(ok, d["DT0"] / TE, np.nan)]
        if "D_ORB" in d.files:
            out += [np.where(ok, d["D_ORB"], np.nan),
                    np.where(ok, d["D_STATIC_PAIR"], np.nan)]
    return out


def summarize(u0_values, xi_grid, pte_grid, geo, directory, q_pair=(Q_M, 0.0),
              read_threads=32):
    from concurrent.futures import ThreadPoolExecutor
    shape = (len(u0_values), len(xi_grid), len(geo), len(pte_grid))
    D = np.full(shape, np.nan)
    DTE = np.full(shape, np.nan)
    DU0 = np.full(shape, np.nan)
    DT0 = np.full(shape, np.nan)
    DORB = np.full(shape, np.nan)
    DSTP = np.full(shape, np.nan)
    missing = 0
    index = [(i_u0, i_xi, i_g) for i_u0 in range(len(u0_values))
             for i_xi in range(len(xi_grid)) for i_g in range(len(geo))]
    t_start = time.time()
    print(f"summarize: reading {len(index)} files with {read_threads} threads", flush=True)
    with ThreadPoolExecutor(max_workers=read_threads) as ex:
        results = ex.map(lambda ix: _read_task_file(
            outfile_for(directory, *ix), float(u0_values[ix[0]])), index)
        for n, (ix, r) in enumerate(zip(index, results), start=1):
            if r is None:
                missing += 1
            else:
                for arr, val in zip((D, DTE, DU0, DT0, DORB, DSTP), r):
                    arr[ix] = val
            if n % 500 == 0 or n == len(index):
                print(f"  read {n}/{len(index)}  missing={missing}  "
                      f"{time.time() - t_start:.0f} s", flush=True)
    rnd = slice(1, None)                    # random geometries only
    pct = lambda a: np.nanpercentile(a[:, :, rnd], [16, 50, 84], axis=2)  # noqa: E731
    out = Path(directory) / "summary_xiE_ptE.npz"
    np.savez(
        out,
        u0=u0_values, **{("xi_E" if q_pair[1] == 0.0 else "xi_rel"): xi_grid},
        P_over_tE=pte_grid, geometries=geo,
        D_all=D, dtE_over_tE_all=DTE, du0_over_u0_all=DU0, dt0_over_tE_all=DT0,
        D_orb_all=DORB, D_static_pair_all=DSTP,
        D_p16_p50_p84=pct(D),
        abs_dtE_over_tE_p16_p50_p84=pct(np.abs(DTE)),
        D_reference_geometry=D[:, :, 0], dtE_over_tE_reference_geometry=DTE[:, :, 0],
        q_mass_used=q_pair[0], q_flux_used=q_pair[1], tE_used=TE,
        n_random_geometries=len(geo) - 1,
        code_commit=np.array(CODE_COMMIT), code_dirty=np.bool_(CODE_DIRTY),
        fit_objective=np.array(FIT_OBJECTIVE),
    )
    print(f"summary written: {out}  (missing files: {missing})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny grid to test the pipeline")
    ap.add_argument("--estimate", action="store_true",
                    help="time a few tasks and estimate the full run")
    ap.add_argument("--summarize", action="store_true", help="collect NPZ files")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--u0", type=float, nargs="+", default=None,
                    help="u0 values instead of U0_VALUES; written to a separate "
                         "directory xiE_ptE_maps_u0_<values> (files are indexed by "
                         "the position of u0 in the list)")
    ap.add_argument("--refine", type=int, default=1,
                    help="k > 1 inserts k-1 nodes between the nodes of XI_E_GRID and "
                         "PTE_GRID (same range; every original node is kept)")
    ap.add_argument("--qM", type=float, default=None,
                    help="two luminous sources: mass ratio M2/M1 (requires --qf > 0)")
    ap.add_argument("--qf", type=float, default=0.0,
                    help="two luminous sources: flux ratio F2/F1; with qf > 0 the xi "
                         "grid is the relative amplitude xi_rel")
    ap.add_argument("--window-te", type=float, default=WINDOW_TE,
                    help="half width of the time window in tE (robustness test)")
    ap.add_argument("--weight-power", type=float, default=0.0,
                    help="weight A**(-p) in the PSPL objective and in D: 0 uniform "
                         "(default D), 1 photon noise, 2 constant magnitude errors")
    ap.add_argument("--noise-f146", type=float, default=None, metavar="MAG",
                    help="weights of the Roman F146 noise model (roman_rubin) for a source "
                         "of this AB magnitude, propagated to magnification (replaces "
                         "--weight-power); directory tag _f146_<MAG>_g<G>")
    ap.add_argument("--blend", type=float, default=0.0, metavar="G",
                    help="with --noise-f146: blend ratio g = F_B/F_S")
    ap.add_argument("--xi-step", type=int, default=1,
                    help="keep every k-th xi node (robustness test on a subset)")
    ap.add_argument("--static-pair", action="store_true",
                    help="also fit the best static configuration of the true pair "
                         "(D_ORB, D_STATIC_PAIR)")
    ap.add_argument("--n-geo", type=int, default=N_GEOMETRIES,
                    help="number of orientations (random: the first n of the 24)")
    ap.add_argument("--orientations", choices=("random", "sobol", "grid"), default="random",
                    help="random (default), a scrambled Sobol sequence in the reduced "
                         "domain of orientations (directory tag _sobol), or a grid in that "
                         "domain (--grid; tag _grid<n_t>x<n_p>x<n_s>)")
    ap.add_argument("--grid", type=int, nargs=3, default=(4, 8, 8),
                    metavar=("N_THETA", "N_PHI", "N_SINI"),
                    help="with --orientations grid: nodes in theta, phi and sin i")
    ap.add_argument("--directory", type=Path, default=None,
                    help="with --summarize: directory of the run (results/final_<commit>/...), "
                         "needed when the code has been committed since the run")
    ap.add_argument("--shard", type=int, nargs=2, default=None, metavar=("K", "N"),
                    help="run only tasks K, K+N, ...; then --summarize once")
    args = ap.parse_args()
    if args.shard and not 0 <= args.shard[0] < args.shard[1]:
        ap.error("--shard K N requires 0 <= K < N")
    if (args.qM is None) != (args.qf == 0.0):
        ap.error("--qM and --qf > 0 must be given together")
    if args.qf > 0.0 and not args.u0:
        ap.error("--qM/--qf require --u0")
    q_pair = (Q_M, 0.0) if args.qf == 0.0 else (args.qM, args.qf)

    if args.smoke:
        u0s, xis, ptes, geo = SMOKE["u0"], SMOKE["xi"], SMOKE["pte"], geometries(SMOKE["n_geo"])
        directory = final_output_dir(OUTPUT_NAME + "_smoke")
    elif args.u0:
        u0s, xis, ptes, geo = (np.array(args.u0, dtype=float), XI_E_GRID, PTE_GRID,
                               geometries(N_GEOMETRIES) if args.orientations == "random"
                               else geometries(args.n_geo, method=args.orientations,
                                               grid=tuple(args.grid)))
        tag = "_".join(f"{u:g}".replace(".", "p") for u in u0s)
        if args.refine > 1:
            k = args.refine
            xis = np.logspace(np.log10(XI_E_GRID[0]), np.log10(XI_E_GRID[-1]),
                              k * (len(XI_E_GRID) - 1) + 1)
            ptes = np.logspace(np.log10(PTE_GRID[0]), np.log10(PTE_GRID[-1]),
                               k * (len(PTE_GRID) - 1) + 1)
            assert np.allclose(xis[::k], XI_E_GRID) and np.allclose(ptes[::k], PTE_GRID)
            tag += f"_refine{k}"
        if q_pair[1] > 0.0:
            tag += f"_qM{q_pair[0]:g}_qf{q_pair[1]:g}".replace(".", "p")
        if args.xi_step > 1:
            xis = xis[::args.xi_step]
            tag += f"_xs{args.xi_step}"
        if args.orientations == "grid":
            tag += "_grid" + "x".join(str(n) for n in args.grid)
        else:
            if args.n_geo != N_GEOMETRIES:
                if args.orientations == "random":
                    geo = geo[:args.n_geo + 1]
                tag += f"_g{args.n_geo}"
            if args.orientations != "random":
                tag += f"_{args.orientations}"
        if args.window_te != WINDOW_TE or args.weight_power != 0.0:
            tag += f"_w{args.window_te:g}_p{args.weight_power:g}".replace(".", "p")
        if args.noise_f146 is not None:
            tag += f"_f146_{args.noise_f146:g}_g{args.blend:g}".replace(".", "p")
        if args.static_pair:
            tag += "_sp"
        directory = final_output_dir(f"{OUTPUT_NAME}_u0_{tag}")
    else:
        u0s, xis, ptes, geo = U0_VALUES, XI_E_GRID, PTE_GRID, geometries(N_GEOMETRIES)
        directory = final_output_dir(OUTPUT_NAME)
    if CODE_DIRTY and not args.smoke:
        print("WARNING: repository has uncommitted changes; outputs will be "
              "marked dirty and not reused on a later run.")

    if args.directory is not None:
        if not args.summarize:
            ap.error("--directory is only used with --summarize")
        if not args.directory.is_dir():
            ap.error(f"{args.directory} does not exist")
        directory = args.directory
    if args.summarize:
        summarize(u0s, xis, ptes, geo, directory, q_pair)
        return

    tasks = build_tasks(u0s, xis, ptes, geo, directory, q_pair,
                        window_te=args.window_te, weight_power=args.weight_power,
                        noise=(None if args.noise_f146 is None
                               else (args.noise_f146, args.blend)),
                        static_pair=args.static_pair)
    if args.shard:
        k_sh, n_sh = args.shard
        tasks = tasks[k_sh::n_sh]
        print(f"shard    : {k_sh} of {n_sh} ({len(tasks)} tasks)")
    print(f"output   : {directory}")
    xi_name = ("xi_E" if q_pair[1] == 0.0
               else f"xi_rel (q_M={q_pair[0]:g}, q_f={q_pair[1]:g})")
    print(f"grid     : {len(u0s)} u0 x {len(xis)} {xi_name} x {len(geo)} geometries "
          f"x {len(ptes)} P/tE = {len(tasks) * len(ptes)} PSPL fits")
    print(f"commit   : {CODE_COMMIT} (dirty={CODE_DIRTY})  workers={args.workers}")
    if len(ACCEPTED_COMMITS) > 1:
        print(f"accepted : task files of commits {sorted(ACCEPTED_COMMITS - {CODE_COMMIT})}")

    if args.estimate:
        rng = np.random.default_rng(0)
        sample = [tasks[i] for i in rng.choice(len(tasks), size=min(4, len(tasks)),
                                               replace=False)]
        est_dir = final_output_dir(Path(directory).name + "_estimate")
        # the output directory is element 8 of a task (window and weight follow it)
        sample = [t[:8] + (str(est_dir),) + t[9:] for t in sample]
        t1 = time.time()
        for t in sample:
            worker(t)
        per_task = (time.time() - t1) / len(sample)
        total_h = per_task * len(tasks) / 3600.0
        print(f"time per task ({len(ptes)} fits): {per_task:.1f} s")
        print(f"estimated total: {total_h:.1f} CPU-h, "
              f"{total_h / args.workers:.1f} h with {args.workers} workers")
        return

    run(tasks, args.workers)
    if args.shard:
        print("shard finished; run once with --summarize (same arguments, no --shard) "
              "when all shards are done")
        return
    summarize(u0s, xis, ptes, geo, directory, q_pair)


if __name__ == "__main__":
    main()

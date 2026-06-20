"""
cma_optimize_cst.py -- parallel CMA-ES over CST airfoils, driving the
Wegmann conformal map + Navier-Stokes solver exactly like the old grid
search (grid_search.py), but with an optimizer instead of itertools.

    pip install cma          (Hansen's reference pycma implementation)

Design decisions (read once):
-----------------------------
* Genome = [c_0..c_{N_C-1}, d_0..d_{N_D-1}]  (camber / half-thickness
  CST, see cst_airfoil.py).  Non-crossing is GUARANTEED by the box
  bound d_i >= D_MIN -- pycma's BoundTransform keeps every asked
  candidate inside the box, so no geometry is ever wasted.
* D_MIN = 1e-3  =>  t(x) >= 2 C(x) D_MIN, i.e. max thickness >= 0.077%c
  (max of C = C(1/3) ~ 0.385).  This is the Wegmann convergence floor
  you asked for; raise D_MIN if the map still struggles.
* z_te = 0 always: WegmannFoil needs a closed Jordan curve.
* Every single evaluation (including infeasible / failed ones) is
  appended to EVAL_LOG with the full genome, geometric descriptors,
  status and objective -- your growing database.
* The NS solver is called with the SAME signature as in the grid script
  (a_coeffs, c0, ...) and keeps writing its own Results/<tag>
  dirs and data_{Re}.csv under the shared manager lock.  Since
  (m, p, q) are meaningless for CST shapes, the CSV tag columns are
  reused as:
      m = max camber, p = x of max camber, t = max thickness,
      q = UNIQUE RUN ID (float)  <-- lets you join data_{Re}.csv rows
                                     back to genomes in EVAL_LOG.
* OBJECTIVE: maximize c_l^1.5 / c_d at Re = MAX_RE (CMA minimizes its
  negative).  It is recomputed from the c_l, c_d columns of
  data_{MAX_RE}.csv (row located by q == uid) rather than taken from
  run_solver_multi_level_adaptive's return value, because that return
  value (a) becomes COMPLEX/nan on failure -- (-100)**1.5 is complex in
  Python -- and (b) may belong to an intermediate Re when the solver
  early-returns on c_l < 0.  Negative-lift / non-converged candidates
  get the failure penalty, which steers CMA-ES away from them exactly
  like the solver's own early-return prunes the grid search.
* Failed candidates never crash the run: they get a rank-based penalty
  PENALTY_FAIL + PENALTY_SLOPE * violation.  CMA-ES is invariant to
  monotone transformations of f, so the exact penalty values only need
  to be worse than any real objective.
* es is pickled every generation -> set RESUME = True to continue an
  interrupted run.
"""

import os
import csv
import pickle
import hashlib
import multiprocessing
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import cma

from cst_airfoil import (cst_coordinates, cst_violation, split_genome,
                         geometry_descriptors, fit_cst_from_coordinates)
from wegmann_foil import WegmannFoil
from solver_jouk_seq2_modified import run_solver_multi_level_adaptive
from run_map import generate_airfoil          # only for the x0 seed fit

# ── Configuration ─────────────────────────────────────────────────────────────
NUM_WORKERS = 2                # processors used for parallel evaluation
MAX_RE      = 100
ALPHA       = np.deg2rad(-4.0)  # fixed AoA (append to genome if you want
                                # CMA-ES to optimize it too)

# ── CST genome ────────────────────────────────────────────────────────────────
N_C, N_D   = 6, 6              # camber / half-thickness coefficients
N1, N2     = 0.5, 1.0          # class fn: N1=0.5 round LE, N1=1.0 sharp LE
Z_TE       = 0.0               # MUST stay 0 for the conformal map
D_MIN      = 1.0e-3            # => max thickness >= ~0.077%c (Wegmann floor)
D_MAX      = 0.10              # half-thickness coefficient cap
C_ABS_MAX  = 0.80              # camber coefficient box
T_CAP      = 0.25              # reject t_max above this (map-friendliness)
CAMBER_CAP = 0.25

# ── Theodorsen/Wegmann mapping settings (same as grid script) ────────────────
N_POINTS_GEO  = 1000           # boundary points handed to WegmannFoil
N_POINTS_MAP  = 2048
RES_TOL       = 1e-8
N_COEFFS      = 80
MAP_RESID_MAX = 1e-5           # reject maps with poor analyticity residual

# ── Solver settings (same as grid script) ─────────────────────────────────────
N_R       = 450
N_S       = 600
R_MAX     = 3.2
S_MAX     = 3.29
THRESHOLD = 20
CSV_DIR   = '.'
RESULTS_ROOT = 'Results/CMA'

# ── Objective: maximize c_l^1.5 / c_d at Re = MAX_RE ─────────────────────────
# Recomputed from the c_l, c_d columns of data_{MAX_RE}.csv (row found by
# q == uid) instead of using the solver's return value -- see docstring.
def OBJECTIVE(c_l, c_d):
    return c_l ** 1.5 / c_d          # maximized; driver minimizes -OBJECTIVE

# ── CMA-ES settings ───────────────────────────────────────────────────────────
SIGMA_C   = 0.05               # initial per-axis std, camber coeffs
SIGMA_D   = 0.005              # initial per-axis std, thickness coeffs
POPSIZE   = None               # None -> pycma default 4 + 3 ln(dim)
MAX_GEN   = 60
SEED      = 1
PENALTY_FAIL  = 1.0e3
PENALTY_SLOPE = 1.0e3
EVAL_LOG   = 'cma_evaluations.csv'
STATE_FILE = 'cma_state.pkl'
RESUME     = False

# Seed shape for x0 (least-squares CST fit of your 4-parameter foil)
SEED_M, SEED_P, SEED_T, SEED_Q = 0.10, 0.45, 0.01, 1.0


# ── helpers ───────────────────────────────────────────────────────────────────
def _run_uid(xvec, gen, idx):
    """Deterministic unique float id, reused as the solver's 'q' column."""
    h = hashlib.sha1(np.asarray(xvec).tobytes()
                     + f'{gen}_{idx}'.encode()).hexdigest()
    return float(int(h[:12], 16) % 10**8) / 1e2   # e.g. 123456.78


def _log_header():
    return (['timestamp', 'gen', 'idx', 'status', 'f', 'violation',
             'run_uid', 'alpha_deg', 't_max', 'x_t_max',
             'camber_max', 'x_camber_max']
            + [f'c{i}' for i in range(N_C)]
            + [f'd{i}' for i in range(N_D)])


def _log_row(csv_lock, gen, idx, status, fval, viol, uid, desc, xvec):
    row = ([datetime.now().isoformat(timespec='seconds'), gen, idx, status,
            f'{fval:.8g}', f'{viol:.3g}', f'{uid:.2f}',
            f'{np.rad2deg(ALPHA):.3f}',
            f"{desc['t_max']:.6f}", f"{desc['x_t_max']:.4f}",
            f"{desc['camber_max']:.6f}", f"{desc['x_camber_max']:.4f}"]
           + [f'{v:.10g}' for v in xvec])
    with csv_lock:
        with open(EVAL_LOG, 'a', newline='') as fh:
            csv.writer(fh).writerow(row)


def objective_from_csv(uid, csv_lock):
    """
    Locate this run's row (q == uid) in data_{MAX_RE}.csv and return the
    CMA-ES objective  f = -c_l^1.5/c_d.

    Raises (-> failure penalty in the caller) when:
      * no row at the TARGET Re exists -- the solver early-returned at an
        intermediate Re because c_l < 0 there, or crashed;
      * the row carries failure sentinels (c_l in {-100, -300}) or any
        non-positive / non-finite c_l, c_d, for which c_l^1.5 is
        meaningless (complex/nan).
    """
    path = os.path.join(CSV_DIR, f'data_{MAX_RE}.csv')
    if not os.path.exists(path):
        raise RuntimeError(f'{path} not found: no candidate reached '
                           f'Re={MAX_RE} yet')
    with csv_lock:
        with open(path, newline='') as fh:
            rows = list(csv.DictReader(fh))
    match = [r for r in rows if abs(float(r['q']) - uid) < 1e-6]
    if not match:
        raise RuntimeError(f'no row at Re={MAX_RE}: solver stopped early '
                           f'(negative lift at intermediate Re or crash)')
    c_l, c_d = float(match[-1]['c_l']), float(match[-1]['c_d'])
    if not (np.isfinite(c_l) and np.isfinite(c_d)) or c_l <= 0 or c_d <= 0:
        raise RuntimeError(f'invalid forces at Re={MAX_RE}: '
                           f'c_l={c_l}, c_d={c_d}')
    return -OBJECTIVE(c_l, c_d)


# ── worker ────────────────────────────────────────────────────────────────────
def evaluate_candidate(args):
    """
    args = (gen, idx, xvec, csv_lock).  Returns (idx, f, status).
    Order of gates: geometry -> conformal map -> NS solver -> objective.
    Every outcome is logged.
    """
    gen, idx, xvec, csv_lock = args
    c, d = split_genome(xvec, N_C, N_D)
    desc = geometry_descriptors(c, d, Z_TE, N1=N1, N2=N2)
    uid = _run_uid(xvec, gen, idx)

    # 1) geometry feasibility (cheap; bounds make this almost always 0)
    viol = cst_violation(c, d, d_min=D_MIN, t_cap=T_CAP,
                         camber_cap=CAMBER_CAP, z_te=Z_TE, N1=N1, N2=N2)
    if viol > 0.0:
        f = PENALTY_FAIL + PENALTY_SLOPE * viol
        _log_row(csv_lock, gen, idx, 'infeasible', f, viol, uid, desc, xvec)
        return idx, f, 'infeasible'

    # 2) conformal map
    try:
        coords = cst_coordinates(c, d, Z_TE, n_points=N_POINTS_GEO,
                                 N1=N1, N2=N2)
        fmap = WegmannFoil(coords, nPoints=N_POINTS_MAP, kt_exponent=None,
                           tol=RES_TOL, verbose=False)
        if fmap.analyticity_residual_z > MAP_RESID_MAX:
            raise RuntimeError(
                f'analyticity residual {fmap.analyticity_residual_z:.2e}')
        coeffs = fmap.full_laurent_coefficients(nCoeffs=N_COEFFS)
    except Exception as e:
        f = PENALTY_FAIL
        _log_row(csv_lock, gen, idx, f'mapping failed: {e}',
                 f, 0.0, uid, desc, xvec)
        return idx, f, 'mapping failed'

    # 3) Navier-Stokes solve (same call as the grid script;
    #    m/p/t carry geometric descriptors, q carries the run uid)
    output_dir = os.path.join(
        RESULTS_ROOT, f'gen{gen:03d}_ind{idx:02d}_uid{uid:.2f}')
    try:
        run_solver_multi_level_adaptive(
            coeffs['a_monic'], coeffs['c0_monic'],
            N_r=N_R, N_s=N_S, Re=MAX_RE,
            angle_of_attack=ALPHA,
            r_max=R_MAX, s_max=S_MAX,
            threshold_moderate=THRESHOLD,
            output_dir=output_dir,
            m=desc['camber_max'], p=desc['x_camber_max'],
            t=desc['t_max'], q=uid,
            csv_lock=csv_lock,
            csv_dir=CSV_DIR,
        )
    except Exception as e:
        f = PENALTY_FAIL
        _log_row(csv_lock, gen, idx, f'solver failed: {e}',
                 f, 0.0, uid, desc, xvec)
        return idx, f, 'solver failed'

    # 4) objective: -c_l^1.5/c_d at the TARGET Re, joined by uid
    try:
        f = objective_from_csv(uid, csv_lock)
    except Exception as e:
        f = PENALTY_FAIL
        _log_row(csv_lock, gen, idx, f'no objective: {e}',
                 f, 0.0, uid, desc, xvec)
        return idx, f, 'no objective'
    _log_row(csv_lock, gen, idx, 'success', f, 0.0, uid, desc, xvec)
    return idx, f, 'success'


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    manager  = multiprocessing.Manager()
    csv_lock = manager.Lock()
    os.makedirs(RESULTS_ROOT, exist_ok=True)

    if not os.path.exists(EVAL_LOG):
        with open(EVAL_LOG, 'w', newline='') as fh:
            csv.writer(fh).writerow(_log_header())

    if RESUME and os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'rb') as fh:
            es = pickle.load(fh)
        print(f'Resumed from {STATE_FILE} at generation {es.countiter}')
    else:
        # x0: CST fit of your current best-guess 4-parameter foil
        seed_coords = generate_airfoil(m=SEED_M, p=SEED_P, t=SEED_T,
                                       q=SEED_Q, n_points=1000)
        c0, d0, rms = fit_cst_from_coordinates(seed_coords, N_C, N_D,
                                               z_te=Z_TE, N1=N1, N2=N2)
        d0 = np.clip(d0, 2.0 * D_MIN, D_MAX)   # start strictly inside box
        x0 = np.r_[c0, d0]
        print(f'x0 from CST fit (rms {rms:.2e}):')
        print('  c0 =', np.round(c0, 4), '\n  d0 =', np.round(d0, 5))

        lb = [-C_ABS_MAX] * N_C + [D_MIN] * N_D
        ub = [+C_ABS_MAX] * N_C + [D_MAX] * N_D
        opts = {'bounds': [lb, ub],
                'CMA_stds': [SIGMA_C] * N_C + [SIGMA_D] * N_D,
                'seed': SEED,
                'verb_filenameprefix': os.path.join(RESULTS_ROOT, 'outcmaes_')}
        if POPSIZE is not None:
            opts['popsize'] = POPSIZE
        es = cma.CMAEvolutionStrategy(list(x0), 1.0, opts)

    print(f'\nDimension: {N_C}+{N_D} | popsize: {es.popsize} | '
          f'workers: {NUM_WORKERS} | Re: {MAX_RE} | '
          f'alpha: {np.rad2deg(ALPHA):.2f} deg')
    print(f'Started: {datetime.now():%Y-%m-%d %H:%M:%S}\n')

    executor = ProcessPoolExecutor(max_workers=NUM_WORKERS)
    try:
        while not es.stop() and es.countiter < MAX_GEN:
            gen = es.countiter + 1
            X = es.ask()
            futures = {executor.submit(
                evaluate_candidate,
                (gen, k, np.asarray(xk), csv_lock)): k
                for k, xk in enumerate(X)}

            fvals = [None] * len(X)
            stats = [None] * len(X)
            for fut in as_completed(futures):
                idx, fval, status = fut.result()
                fvals[idx] = fval
                stats[idx] = status

            es.tell(X, fvals)
            es.logger.add()

            n_ok = sum(s == 'success' for s in stats)
            print(f'[gen {gen:3d}] best f = {min(fvals):.6g} | '
                  f'overall best = {es.result.fbest:.6g} | '
                  f'success {n_ok}/{len(X)} | sigma = {es.sigma:.3g}')

            with open(STATE_FILE, 'wb') as fh:
                pickle.dump(es, fh)
    finally:
        executor.shutdown()

    res = es.result
    print(f'\nFinished: {datetime.now():%Y-%m-%d %H:%M:%S}')
    print('Best f :', res.fbest)
    print('Best x :', np.round(res.xbest, 6))

    c_b, d_b = split_genome(res.xbest, N_C, N_D)
    best = cst_coordinates(c_b, d_b, Z_TE, n_points=N_POINTS_GEO,
                           N1=N1, N2=N2)
    np.savetxt(os.path.join(RESULTS_ROOT, 'best_airfoil.dat'), best,
               header=f'CST best  f={res.fbest:.6g}  '
                      f'c={list(np.round(c_b, 6))}  '
                      f'd={list(np.round(d_b, 6))}', fmt='%.8f')
    print(f"Best geometry written to {RESULTS_ROOT}/best_airfoil.dat; "
          f"full evaluation database in {EVAL_LOG}")
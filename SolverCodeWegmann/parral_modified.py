"""
Parallel parameter-sweep driver: builds the Cartesian product of the camber /
position / thickness / TE-shape / angle ranges and runs the NS solver on each
combination across worker processes, logging to CSV.
"""
import numpy as np
from itertools import product as iterproduct
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from solver_jouk_seq2_modified import run_solver_multi_level_adaptive
from run_map import get_coeff_laurent
import multiprocessing

# ── Configuration ─────────────────────────────────────────────────────────────
NUM_WORKERS = 2
MAX_RE = 100

# ── Parameter sweep (fill in your ranges / lists) ─────────────────────────────
# Each entry is a list/array of values to sweep over. 
# The grid is the full Cartesian product of all non-None entries.
# Set a parameter to a single-element list to hold it fixed.

M_VALUES     = [0.1]                        # camber magnitude
P_VALUES     = [0.45]                        # camber position
T_VALUES     = [0.01] # thickness: PLACEHOLDER
Q_VALUES     = [0.6]                         # trailing-edge shape
ANGLE_VALUES = np.deg2rad([-4])     # angle of attack [rad]: PLACEHOLDER

# ── Theodorsen mapping settings ───────────────────────────────────────────────
N_POINTS  = 2048
RES_TOL   = 1e-8
MAX_ITER  = 200
N_COEFFS  = 80

# ── Solver settings ───────────────────────────────────────────────────────────
N_R       = 450
N_S       = 600
R_MAX     = 3.2
S_MAX     = 3.29
THRESHOLD = 20
CSV_DIR   = '.'

def generate_parameter_grid(m_vals, p_vals, t_vals, q_vals, angle_vals):
    """Cartesian product of all parameter lists."""
    return list(iterproduct(m_vals, p_vals, t_vals, q_vals, angle_vals))


def evaluate_point(args):
    """
    Worker function. args = (m, p, t, q, angle_of_attack, csv_lock).
    csv_lock is a multiprocessing.Manager lock — safe across processes.
    """
    m, p, t, q, angle_of_attack, csv_lock = args

    try:
        coeffs   = get_coeff_laurent(
            m=m, p=p, t=t, q=q,
            nPoints=N_POINTS, resTol=RES_TOL, nCoeffs=N_COEFFS)
        c0 = coeffs['c0_monic']
        a_coeffs  = coeffs['a_monic']  
    except Exception as e:
        return (m, p, t, q, np.rad2deg(angle_of_attack), f'mapping failed: {e}')

    try:
        run_solver_multi_level_adaptive(
            a_coeffs, c0,
            N_r=N_R, N_s=N_S, Re=MAX_RE,
            angle_of_attack=angle_of_attack,
            r_max=R_MAX, s_max=S_MAX,
            threshold_moderate=THRESHOLD,
            output_dir=f'Results/m{m:.4f}_p{p:.4f}_t{t:.4f}_q{q:.4f}_a{np.rad2deg(angle_of_attack):.2f}',
            m=m, p=p, t=t, q=q,
            csv_lock=csv_lock,
            csv_dir=CSV_DIR,
        )
        return (m, p, t, q, np.rad2deg(angle_of_attack), 'success')
    except Exception as e:
        return (m, p, t, q, np.rad2deg(angle_of_attack), f'solver failed: {e}')


if __name__ == '__main__':
    # multiprocessing.Manager().Lock() is required here instead of threading.Lock —
    # threading.Lock is not shared across processes and silently fails to protect the CSV.
    manager  = multiprocessing.Manager()
    csv_lock = manager.Lock()

    points = generate_parameter_grid(M_VALUES, P_VALUES, T_VALUES, Q_VALUES, ANGLE_VALUES)
    # Append the shared lock to each argument tuple
    args   = [(*p, csv_lock) for p in points]

    print(f"Parameter grid: {len(points)} points")
    print(f"  m:     {M_VALUES}")
    print(f"  p:     {P_VALUES}")
    print(f"  t:     {list(T_VALUES)}")
    print(f"  q:     {Q_VALUES}")
    print(f"  angle: {[round(np.rad2deg(a),2) for a in ANGLE_VALUES]} deg")
    print(f"Workers: {NUM_WORKERS} | Max Re: {MAX_RE}")
    print(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}\n")

    completed = 0
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(evaluate_point, a): a for a in args}

        for future in as_completed(futures):
            result    = future.result()
            completed += 1
            m, p, t, q, angle_deg, status = result

            if completed % 10 == 0 or status != 'success':
                print(f"[{completed}/{len(points)}] "
                      f"m={m:.4f} p={p:.4f} t={t:.4f} q={q:.4f} "
                      f"α={angle_deg:.2f}° — {status}")

    print(f"\nFinished: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Results in {CSV_DIR}/data_{{Re}}.csv files")
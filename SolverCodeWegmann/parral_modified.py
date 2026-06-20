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

# NACA0012_coeffs = {'c0': np.complex128(-0.06849481667169256+5.741269795057005e-08j), 'a': np.array([ 8.14076651e-01+3.52011685e-08j,  5.45839007e-02-1.27883306e-08j,
#         5.88681482e-03-4.07106310e-08j,  2.61560829e-03-6.89190047e-08j,
#         1.18383672e-03-8.98150582e-08j,  8.31102770e-04-5.08281380e-08j,
#         1.89732131e-04-5.98573082e-08j,  2.12603997e-04-2.63964531e-08j,
#        -1.47776965e-05-3.85071489e-08j,  2.78175097e-05-1.68462023e-08j,
#        -6.88047060e-05-2.64743748e-08j, -3.70406120e-05-1.15926996e-08j,
#        -8.21341334e-05-1.86541578e-08j, -6.02388072e-05-8.19983651e-09j,
#        -8.17564251e-05-1.33366440e-08j, -6.64350914e-05-5.85371457e-09j,
#        -7.67667168e-05-9.55656970e-09j, -6.60231666e-05-4.15109104e-09j,
#        -6.99080193e-05-6.75549063e-09j, -6.18616695e-05-2.80464616e-09j,
#        -6.34819075e-05-4.60225901e-09j, -5.70513499e-05-1.66897422e-09j,
#        -5.68738866e-05-2.90991279e-09j, -5.17903334e-05-7.63498896e-10j,
#        -5.11682494e-05-1.63329584e-09j, -4.71395802e-05-9.35086626e-11j,
#        -4.55201781e-05-5.97593871e-10j, -4.26496347e-05+5.33232591e-10j,
#        -4.12087264e-05+1.91437658e-10j, -3.81046310e-05+1.06383277e-09j,
#        -3.67902360e-05+8.41690008e-10j, -3.44795920e-05+1.42388932e-09j,
#        -3.26427212e-05+1.40739884e-09j, -3.08713181e-05+1.82685776e-09j,
#        -2.95659814e-05+1.84122682e-09j, -2.77200675e-05+2.21600421e-09j,
#        -2.65897526e-05+2.14694219e-09j, -2.47666797e-05+2.45845151e-09j,
#        -2.37458571e-05+2.38945351e-09j, -2.22461351e-05+2.78287944e-09j,
#        -2.14811011e-05+2.80305265e-09j, -2.03985792e-05+3.15318133e-09j,
#        -1.92213241e-05+3.08826331e-09j, -1.80143545e-05+3.30988008e-09j,
#        -1.72544872e-05+3.10970227e-09j, -1.59966122e-05+3.38459395e-09j,
#        -1.54085763e-05+3.20539807e-09j, -1.41559537e-05+3.45706945e-09j,
#        -1.33450112e-05+3.35180841e-09j, -1.26944454e-05+3.49438085e-09j,
#        -1.20145343e-05+3.39382521e-09j, -1.10851923e-05+3.58290175e-09j,
#        -1.04661005e-05+3.51596902e-09j, -9.76850785e-06+3.69376586e-09j,
#        -9.07901380e-06+3.57020563e-09j, -8.30541424e-06+3.71550019e-09j,
#        -7.80190716e-06+3.49290839e-09j, -6.91983068e-06+3.76752262e-09j,
#        -6.56808792e-06+3.60620793e-09j, -5.99181396e-06+3.87860881e-09j,
#        -5.61190989e-06+3.67897106e-09j, -4.84463146e-06+3.91847521e-09j,
#        -4.56998674e-06+3.62567317e-09j, -3.65689084e-06+4.03189261e-09j,
#        -3.65781042e-06+3.72566198e-09j, -3.02189459e-06+4.14706819e-09j,
#        -2.98268719e-06+3.68836699e-09j, -2.11648264e-06+4.04692413e-09j,
#        -2.09609104e-06+3.45779482e-09j,  8.46360888e-05-3.18558273e-08j])}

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
        # coeffs = NACA0012_coeffs
        # c0       = coeffs['c0']
        # a_coeffs = coeffs['a']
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
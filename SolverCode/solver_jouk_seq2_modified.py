"""
Damped Newton-Raphson solver with backtracking line search for the steady
streamfunction-vorticity Navier-Stokes system (paper Sec. 2.5, Appendix A),
plus a Reynolds-number continuation driver: each converged (psi, omega) seeds
the next, higher Re. Writes solution arrays, coefficient files, and an optional
CSV log of (parameters -> C_L, C_D and their pressure/friction split).

Equation/section numbers refer to arXiv:2605.19468 (v2).
"""
import numpy as np
from setup_jouk import initialise, assemble_newton_system_vectorized, get_something
import os
import glob
import numpy as np
from forces_new import calculate_forces_mizumoto
import time
from scipy.sparse.linalg import  splu
import csv
import shutil
def boundary_condition_psi_r1(mapped_z, u_infinity=1, angle_of_attack=0):
    # Far-field streamfunction of a uniform stream at angle of attack:
    # psi = U (y cos a - x sin a). Used to set the outer-boundary data.
    x = mapped_z.real
    y = mapped_z.imag
    return u_infinity * (y * np.cos(angle_of_attack) - x * np.sin(angle_of_attack))

def line_search_armijo(psi, omega, delta_psi, delta_omega, gradient_dot_direction,
                       ddr, dds, Laplace, jac_inv, Re, detJ,
                       N_r, N_s, dr, ds, B, A, angle_of_attack,
                       alpha_init=1.0, c1=1e-4, rho=0.3, max_iter=10, alpha_min=0.1):
    """Backtracking line search for the damped step alpha^n of Eq. 14.

    Accepts the largest alpha (halving from 1) that sufficiently decreases the
    merit function 0.5||R||^2 (Armijo condition); falls back to alpha_min to
    avoid stalling. Globalizes Newton when the iterate is far from the solution.
    """

    alpha = alpha_init
    
    # Compute initial residual norm
    dwdr_0, dwds_0, dpsidr_0, dpsids_0, rhs1_0, rhs2_0 = get_something(
        psi, omega, ddr, dds, Laplace, detJ, Re)
    _, b_0 = assemble_newton_system_vectorized(
        psi, omega, dwdr_0, dwds_0, dpsidr_0, dpsids_0, 
        detJ, rhs1_0, rhs2_0,
        N_r, N_s, dr, ds, Re, B, A, angle_of_attack)
    f_0 = 0.5 * np.dot(b_0, b_0)  # Merit function: 0.5||F||²
    
    for i in range(max_iter):
        # Trial point
        psi_trial = psi + alpha * delta_psi
        omega_trial = omega + alpha * delta_omega
        
        # Evaluate merit function at trial point
        dwdr_trial, dwds_trial, dpsidr_trial, dpsids_trial, rhs1_trial, rhs2_trial = get_something(
            psi_trial, omega_trial, ddr, dds, Laplace, detJ, Re)
        
        _, b_trial = assemble_newton_system_vectorized(
            psi_trial, omega_trial, dwdr_trial, dwds_trial, dpsidr_trial, dpsids_trial,
            detJ, rhs1_trial, rhs2_trial,
            N_r, N_s, dr, ds, Re, B, A, angle_of_attack)
        
        f_trial = 0.5 * np.dot(b_trial, b_trial)
        
        # Armijo condition: f(x + α*d) ≤ f(x) + c1*α*∇f·d
        if f_trial <= f_0 + c1 * alpha * gradient_dot_direction:
            return alpha
        
        # Backtrack
        alpha *= rho
        
        # Enforce minimum step size
        if alpha < alpha_min:
            return alpha_min
    
    return alpha_min  # Return alpha_min if max iterations reached

def newtonstep_multi_level_adaptive(psi, omega, N_r, N_s, ddr, dds, Laplace, jac_inv, detJ, 
                                    Re, dr, ds, iter, B, A, angle_of_attack,
                                    lu_factor=None,
                                    threshold_moderate=1e-4, X_old=None):
    """One damped Newton step (Eqs. 14-15).

    Assemble (A_csr, b), solve for the increment, then line-search the step.
    Performance detail: the LU factorization is reused across iterations and
    only refreshed every few steps -- more often (every 4) while the residual is
    large and the Jacobian still changes, less often (every 26) once near the
    solution.
    """
    # Compute derivatives and RHS
    dwdr, dwds, dpsidr, dpsids, rhs1, rhs2 = get_something(
        psi, omega, ddr, dds, Laplace, detJ, Re)
    
    # Assemble Jacobian matrix
    A_csr, b = assemble_newton_system_vectorized(
        psi, omega, dwdr, dwds, dpsidr, dpsids, 
        detJ, rhs1, rhs2, N_r, N_s, dr, ds, Re, B, A, angle_of_attack)
    
    residual_norm = np.linalg.norm(b)
    print(f"Iter {iter}: Residual norm: {residual_norm:.6e}", end="")
    
    # Adaptive refactorization
    if residual_norm < threshold_moderate:
        refactor_freq = 26
    else:
        refactor_freq = 4
    
    refactor = (iter % refactor_freq == 0) or (lu_factor is None)
    
    # LU decomposition and solve
    start_time = time.time()
    if refactor:
        print(f" -> Refactoring LU", end="")
        lu_factor = splu(A_csr)
    else:
        print(f" -> Reusing LU", end="")
    
    X = lu_factor.solve(b)
    solve_time = time.time() - start_time
    print(f" | LU solve: {solve_time:.3f}s", end="")
    
    increment_norm = np.linalg.norm(X)
    delta_psi = X[0::2]
    delta_omega = X[1::2]
    
    # directional derivative of the merit function along the step, = -b . delta
    gradient_dot_direction = -np.dot(b, X)
    
    # Armijo line search
    alpha = line_search_armijo(
        psi, omega, delta_psi, delta_omega, gradient_dot_direction,
        ddr, dds, Laplace, jac_inv, Re, detJ,
        N_r, N_s, dr, ds, B, A, angle_of_attack,
        alpha_init=1.0, c1=1e-4, rho=0.5, max_iter=10)
    
    print(f" | Line search: α={alpha:.4f}")
    
    # Apply step
    psi_new = psi + alpha * delta_psi
    omega_new = omega + alpha * delta_omega
    
    # Compute new residual for convergence check
    _, _, _, _, rhs1_new, rhs2_new = get_something(
        psi_new, omega_new, ddr, dds, Laplace, detJ, Re)
    _, b_new = assemble_newton_system_vectorized(
        psi_new, omega_new, dwdr, dwds, dpsidr, dpsids,
        detJ, rhs1_new, rhs2_new, N_r, N_s, dr, ds, Re, B, A, angle_of_attack)
    new_residual_norm = np.linalg.norm(b_new)
    
    return psi_new, omega_new, increment_norm, new_residual_norm, lu_factor, X

def newtonmethod_multi_level_adaptive(N_r, N_s, Re, r_max, s_max, shift_x, shift_y, k, 
                                      angle_of_attack, path='Empty', 
                                      threshold_moderate=1e-4, psi_init=None, omega_init=None,
                                      grid_data=None):
    """Newton iteration at a single Reynolds number until convergence.

    Stops on a small increment norm (||delta X|| < 1e-8) and aborts if the
    residual diverges (> 5e5). On success saves psi/omega and evaluates the
    forces; on failure returns sentinel coefficients so the parameter sweep can
    continue. Supports grid reuse and continuation (psi_init / omega_init) from
    a lower Re.
    """
    # Initialize grid only once
    if grid_data is None:
        (detJ, dr, ds, mapped_z, ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega, A, B) = initialise(
            N_r, N_s, Re, r_max, s_max, shift_x, shift_y, k, angle_of_attack)
        print(f"Grid initialized for first time")
    else:
        (detJ, dr, ds, mapped_z, ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega, A, B) = grid_data
        print(f"Reusing grid from previous Re")
    
    # Use provided initial conditions if available
    if psi_init is not None and omega_init is not None:
        psi = psi_init.copy()
        omega = omega_init.copy()
        print(f"Using continuation from previous Re")

    increment_norm = 1
    residual_norm = 1e10
    lu_factor = None
    X = np.empty(psi.size + omega.size)
    X[0::2] = psi  # Even indices
    X[1::2] = omega  # Odd indices
    converged = False    
    for iter in range(50):
        psi, omega, increment_norm, residual_norm, lu_factor, X = \
            newtonstep_multi_level_adaptive(
                psi, omega, N_r, N_s, ddr, dds, Laplace, jac_inv, detJ, 
                Re, dr, ds, iter, B, A, angle_of_attack, 
                lu_factor, threshold_moderate, X)
        if increment_norm < 1e-8:
            print(f"\n{'='*70}")
            print(f"Converged at iteration {iter}")
            print(f"{'='*70}")
            converged = True
            break
        if residual_norm > 5e5:
            print("\nDiverged!")
            converged = False
            break
    
    # Save solutions
    if converged:
        np.save(f'{path}/psi_solution_{N_r}_{N_s}_{shift_x}_{shift_y}_{k}_{Re}.npy', psi)
        np.save(f'{path}/omega_solution_{N_r}_{N_s}_{shift_x}_{shift_y}_{k}_{Re}.npy', omega)
        c_d, c_l, p_surface,C_Dp,C_Lp,C_Df,C_Lf = calculate_forces_mizumoto(omega, ddr, dds, A, B, inner_boundary, N_r, N_s, Re, dr, ds)
    else:
        c_l = -100
        c_d = 1
        C_Dp = C_Lp = C_Df = C_Lf = -100
        p_surface = None
    
    # Save coefficients
    filename = f"{path}/coefficients_{N_r}_{N_s}_{shift_x}_{shift_y}_{k}_{Re}.txt"
    if abs(c_l) < 1e-4:
        c_l = 0
    if abs(c_d) > 100 or abs(c_l) > 100:
        c_l = -300
        c_d = 1
    
    with open(filename, 'w') as file:
        file.write(f'For Re = {Re}, lift coefficient = {c_l}, drag coefficient = {c_d}')
    
    print(f'\nFor Re = {Re}, lift coefficient = {c_l}, drag coefficient = {c_d}')
    
    # Pack grid data for reuse
    grid_data_out = (detJ, dr, ds, mapped_z, ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega, A, B)
    
    # first return value is the endurance factor C_L^(3/2)/C_D (one of the objectives)
    return c_l**(1.5) / c_d, psi, omega, grid_data_out, c_l, c_d, C_Dp, C_Lp, C_Df, C_Lf


def run_solver_multi_level_adaptive(shift_x, shift_y, k, N_r=412, N_s=356, Re=100, 
                                    angle_of_attack=0, r_max=2.6, s_max=3.29, 
                                    threshold_moderate=1e-4, output_dir=None, resume_from_re=None,
                                    A_param=None, C_param=None, csv_lock=None, csv_dir='.', run_id='default'):
    """Reach a target Re by continuation through a sequence of lower Re (Sec. 2.5).

    Each converged solution initializes the next. Handles resuming from a saved
    Re, per-Re output subfolders, thread-safe CSV logging, and discarding the
    run if a result is non-physical (c_l < 0).
    """

    # continuation ladder, solved in order up to the target Re
    re_sequence = [250,500,1000,1250,1500,2000,2250,2500,2750,3000]
   
    # Determine which Re values to compute
    if Re < 250:
        # Direct computation for low Re
        re_steps = [r for r in re_sequence if r <= Re]
        if Re not in re_sequence:
            re_steps.append(Re)
    else:
        # Use continuation: compute all Re values up to and including target Re
        re_steps = [r for r in re_sequence if r <= Re]
        if Re not in re_sequence:
            re_steps.append(Re)
    
    # Filter out already-computed Re values if resuming
    if resume_from_re is not None:
        re_steps = [r for r in re_steps if r > resume_from_re]
        print(f"Resuming from Re={resume_from_re}, will compute: {re_steps}")
    
    # Create main folder (or use existing if resuming)
    if output_dir is None:
        path_main = f'Results_{Re}_{N_r}_{N_s}_{abs(k)}_{angle_of_attack}_{r_max}'
    else:
        path_main = output_dir
    
    os.makedirs(path_main, exist_ok=True)
    
    psi_init = None
    omega_init = None
    grid_data = None
    target_value = -300  # Default if all Re fail
    
    # Load initial conditions if resuming
    if resume_from_re is not None:
        resume_folder = f'{path_main}/Re_{resume_from_re}'
        # Find the solution files using pattern matching
        psi_files = glob.glob(f'{resume_folder}/psi_solution_*.npy')
        omega_files = glob.glob(f'{resume_folder}/omega_solution_*.npy')
        
        if psi_files and omega_files:
            psi_init = np.load(psi_files[0])
            omega_init = np.load(omega_files[0])
            print(f"Loaded initial conditions from Re={resume_from_re}")
        else:
            print(f"Warning: Could not find solution files in {resume_folder}, starting from scratch")
            resume_from_re = None
    
    # Solve for each Re in sequence
    for re_current in re_steps:
        print(f"\n{'='*70}")
        print(f"Solving for Re = {re_current}")
        print(f"{'='*70}")
        
        # Create subfolder for this Re
        path_current = f'{path_main}/Re_{re_current}'
        os.makedirs(path_current, exist_ok=True)
        
        try:
            # Solve with continuation from previous Re
            target_value, psi_init, omega_init, grid_data, c_l, c_d, C_Dp, C_Lp, C_Df, C_Lf = newtonmethod_multi_level_adaptive(
                N_r=N_r, N_s=N_s, Re=re_current, r_max=r_max, s_max=s_max,
                shift_x=shift_x, shift_y=shift_y, k=k,
                angle_of_attack=angle_of_attack,
                path=path_current,
                threshold_moderate=threshold_moderate,
                psi_init=psi_init, omega_init=omega_init,
                grid_data=grid_data)
        except Exception as e:
            print(f"\n!!! FAILED for Re={re_current}: {str(e)}")
            print(f"!!! Will continue with next Re using FRESH initialization (new grid)")

            # on solver failure, drop the grid + guess and restart the next Re from scratch
            psi_init = None
            omega_init = None
            grid_data = None  # Force fresh grid initialization
            
            # Set failed values
            c_l = c_d = C_Dp = C_Lp = C_Df = C_Lf = -300
        # NEW: Write to CSV if A_param and C_param are provided
        if A_param is not None and C_param is not None:
            csv_file = os.path.join(csv_dir, f'data_{re_current}.csv')

            if csv_lock is not None:
                csv_lock.acquire()

            write_header = not os.path.exists(csv_file)
            with open(csv_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(['A', 'C', 'c_l', 'c_d', 'C_Dp', 'C_Lp', 'C_Df', 'C_Lf'])
                writer.writerow([A_param, C_param, c_l, c_d, C_Dp, C_Lp, C_Df, C_Lf])

            if csv_lock is not None:
                csv_lock.release()
        if c_l < 0:
            shutil.rmtree(path_main, ignore_errors=True)
            return None
    # shutil.rmtree(path_main, ignore_errors=True)
    return target_value

if __name__ == "__main__":

    # Example run. The thickness parameter A sets the circle shift via
    # shift_y = sqrt(A/(2-A)) (the inverse of Eq. 12) and k = sqrt(1-shift_y^2)
    # - eps, i.e. the zero-thickness Joukowski limit. angle_of_attack is in radians.
    r_max = 3
    s_max = 3.29
    N_r = 450
    N_s = int(4*N_r /3)
    shift_x = 0
# shift_y = 0
    A =  0.025000
    shift_y = np.sqrt(A/(2-A))
    k = np.sqrt(1-shift_y**2) - 1e-7
    # shift_y = 0.3
    # shift_x = -0.1
    # k = 0.85
    angle_of_attack = -0.139626
    Re = 1000
    target_value = run_solver_multi_level_adaptive(A_param = A, C_param= angle_of_attack,
        shift_x=shift_x, shift_y=shift_y, k=k, N_r=N_r, N_s=N_s, Re=Re,
        angle_of_attack=angle_of_attack, r_max=r_max, s_max=s_max,
        threshold_moderate=20)


    print(f'Initial parameters: {k}, Target Value = {target_value}')

import numpy as np
from setup_theodorsen import initialise, assemble_newton_system_vectorized, get_something
import os
import glob
import numpy as np
from forces_new import calculate_forces_mizumoto
import time
from scipy.sparse.linalg import  splu
import csv
import shutil
from run_map import get_coeff_laurent

def boundary_condition_psi_r1(mapped_z, u_infinity=1, angle_of_attack=0):
    x = mapped_z.real
    y = mapped_z.imag
    return u_infinity * (y * np.cos(angle_of_attack) - x * np.sin(angle_of_attack))

def line_search_armijo(psi, omega, delta_psi, delta_omega, gradient_dot_direction,
                       ddr, dds, Laplace, jac_inv, Re, detJ,
                       N_r, N_s, dr, ds, B, A, angle_of_attack,
                       alpha_init=1.0, c1=1e-4, rho=0.3, max_iter=10, alpha_min=0.1):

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
    """
    Single Newton step with LU decomposition and Armijo line search.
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
    
    # Compute directional derivative for line search: ∇F·d = -J^T*F·d = -F·(J*d) = -b·X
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

def newtonmethod_multi_level_adaptive(N_r, N_s, Re, r_max, s_max, a_coeffs,c0,t_TE,
                                      angle_of_attack, path='Empty', 
                                      threshold_moderate=1e-4, psi_init=None, omega_init=None,
                                      grid_data=None):
    # Initialize grid only once
    if grid_data is None:
        (detJ, dr, ds, mapped_z, ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega, A, B) = initialise(
            N_r, N_s, r_max, s_max, angle_of_attack, a_coeffs, c0,t_TE)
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
        if residual_norm > 5e6:
            print("\nDiverged!")
            converged = False
            break
    
    # Save solutions
    if converged:
        np.save(f'{path}/psi_solution.npy', psi)
        np.save(f'{path}/omega_solution.npy', omega)
        c_d, c_l, p_surface,C_Dp,C_Lp,C_Df,C_Lf = calculate_forces_mizumoto(omega, ddr, dds, A, B, inner_boundary, N_r, N_s, Re, dr, ds)
    else:
        c_l = -100
        c_d = 1
        C_Dp = C_Lp = C_Df = C_Lf = -100
        p_surface = None
    
    # Save coefficients
    filename = f"{path}/coefficients_{Re}.txt"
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
    
    # MODIFIED: Return force components for CSV
    return c_l**(1.5) / c_d, psi, omega, grid_data_out, c_l, c_d, C_Dp, C_Lp, C_Df, C_Lf


def run_solver_multi_level_adaptive(a_coeffs, c0,t_TE, N_r=412, N_s=356, Re=100, 
                                    angle_of_attack=0, r_max=2.6, s_max=3.29, 
                                    threshold_moderate=1e-4, output_dir=None, resume_from_re=None,
                                    m=None, p=None, t=None, q=None,
                                    csv_lock=None, csv_dir='.', run_id='default'):
    
    # Define continuation sequence
    re_sequence = [100,250,500,1000,1250,1500,2000,2250,2500,2750,3000]
   
    # Determine which Re values to compute
    if Re < 100:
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
        path_main = f'Results_{Re}'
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
        psi_files = glob.glob(f'{resume_folder}/psi_solution*.npy')
        omega_files = glob.glob(f'{resume_folder}/omega_solution*.npy')
        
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
                a_coeffs = a_coeffs,c0=c0,t_TE = t_TE,
                angle_of_attack=angle_of_attack,
                path=path_current,
                threshold_moderate=threshold_moderate,
                psi_init=psi_init, omega_init=omega_init,
                grid_data=grid_data)
        except Exception as e:
            print(f"\n!!! FAILED for Re={re_current}: {str(e)}")
            print(f"!!! Will continue with next Re using FRESH initialization (new grid)")
            
            # Reset EVERYTHING for next Re - including grid
            psi_init = None
            omega_init = None
            grid_data = None  # Force fresh grid initialization
            
            # Set failed values
            c_l = c_d = C_Dp = C_Lp = C_Df = C_Lf = -300
        # Write to CSV if shape parameters are provided
        if m is not None and p is not None:
            csv_file = os.path.join(csv_dir, f'data_{re_current}.csv')

            if csv_lock is not None:
                csv_lock.acquire()
            try:
                write_header = not os.path.exists(csv_file)
                with open(csv_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(['m', 'p', 't', 'q', 'aoa',
                                         'c_l', 'c_d', 'C_Dp', 'C_Lp', 'C_Df', 'C_Lf'])
                    writer.writerow([m, p, t, q, np.rad2deg(angle_of_attack),
                                     c_l, c_d, C_Dp, C_Lp, C_Df, C_Lf])
            finally:
                if csv_lock is not None:
                    csv_lock.release()
        if c_l < 0:
            return target_value  # or return None, depending on how your parallel caller interprets it
        
    return target_value

if __name__ == "__main__":

    r_max = 3.0
    s_max = 3.29

    N_r = 450
    N_s = int(4*N_r /3)

    Re = 3000
    m = 0.01
    p = 0.5
    t = 0.01
    q = 1.5
    coeffs = get_coeff_laurent(m=m,p=p,t=t,q=q,nPoints=1024,resTol=1e-10,nCoeffs=70)
    # coeffs = {'c0_monic': np.complex128(1.621843061318447e-05+0.3011230689973332j), 'a_monic': np.array([ 8.99832080e-01+3.84621039e-05j,  1.74808368e-05-2.70932064e-01j,
    #    -8.15758638e-02-7.12747179e-06j, -2.65048995e-06+2.45625823e-02j,
    #     7.39574879e-03+8.27779882e-07j,  2.42320565e-07-2.22615122e-03j,
    #    -6.69726313e-04-1.83705944e-07j, -1.71517451e-07+2.01990491e-04j,
    #     6.16040927e-05+2.33424669e-08j, -1.21254155e-07-1.86785419e-05j,
    #    -4.88299220e-06+8.30174270e-08j, -7.48533558e-08+8.76220309e-07j,
    #     6.70312830e-07+1.27222456e-07j,  1.34125337e-09-1.07328945e-06j,
    #    -4.37511128e-07+1.24122423e-07j,  7.37232351e-08-7.07048447e-07j,
    #    -8.50477871e-07+7.86441398e-08j,  1.17740531e-07-2.25019201e-07j,
    #    -1.02994540e-06+8.58293968e-09j,  1.19704269e-07+4.02708143e-07j,
    #    -8.24852892e-07-6.05701149e-08j,  8.15751551e-08+9.29166702e-07j,
    #    -2.86156512e-07-1.05494651e-07j,  1.89123306e-08+1.14530863e-06j,
    #     4.08906290e-07-1.12970793e-07j, -4.57484983e-08+9.41342491e-07j,
    #     1.00743249e-06-8.34431690e-08j, -9.12469235e-08+3.59188538e-07j,
    #     1.27186047e-06-2.94373054e-08j, -1.04675861e-07-4.10854303e-07j,
    #     1.07209744e-06+2.99227360e-08j, -8.45906865e-08-1.09018998e-06j,
    #     4.44491910e-07+7.58249418e-08j, -4.00251164e-08-1.41086740e-06j,
    #    -4.07683281e-07+9.55464139e-08j,  1.36349195e-08-1.21901952e-06j,
    #    -1.17749177e-06+8.54191959e-08j,  5.99949012e-08-5.43758045e-07j,
    #    -1.56285163e-06+5.06290936e-08j,  8.63244924e-08+3.97893449e-07j,
    #    -1.38289671e-06+2.62650075e-09j,  8.63956838e-08+1.26776886e-06j,
    #    -6.58246118e-07-4.45461864e-08j,  6.12528944e-08+1.72603311e-06j,
    #     3.79137501e-07-7.78448328e-08j,  1.83436798e-08+1.56219531e-06j,
    #     1.35701025e-06-8.80869650e-08j, -3.03947485e-08+7.87905689e-07j,
    #     1.89492378e-06-7.19247383e-08j, -7.11158938e-08-3.48361268e-07j])}
    c0 = coeffs['c0_monic']
    a_coeffs  = coeffs['a_monic']  
    t_TE = 0
    angle_of_attack = -0.104720
    target_value = run_solver_multi_level_adaptive(
        a_coeffs, c0,t_TE, N_r=N_r, N_s=N_s, Re=Re,
        angle_of_attack=angle_of_attack, r_max=r_max, s_max=s_max,
        threshold_moderate=20,
        m=m, p=p, t=t, q=q,          # <-- add these
        csv_dir='.')                   # <-- and this if needed

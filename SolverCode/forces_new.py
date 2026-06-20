import numpy as np
from scipy.integrate import cumulative_trapezoid

def solve_for_pressure_mizumoto(omega, ddr, dds, inner_boundary, N_r, N_s, Re, dr, ds):
    #domega_dr = ddr @ omega
    #domega_dr_surface = domega_dr[inner_boundary]
    #domega_dr_closed = np.append(domega_dr_surface, domega_dr_surface[0])
    #p_relative = -(1.0 / Re) * cumulative_trapezoid(domega_dr_closed, dx=ds, initial=0.0)
    #p_surface = p_relative[:-1]  # Keep only N_s points
    #return p_surface
    domega_dr_surface = (ddr @ omega)[inner_boundary]
    f = -domega_dr_surface / Re

    F = np.fft.rfft(f)
    k = np.fft.rfftfreq(N_s, d=ds / (2 * np.pi))  # wavenumbers

    # dp/ds = f  =>  ik * P_k = F_k
    P = np.zeros_like(F)
    P[1:] = F[1:] / (1j * k[1:])
    P[0]  = 0.0  # gauge: mean pressure = 0

    return np.fft.irfft(P, n=N_s)


def calculate_forces_mizumoto(omega, ddr, dds, A, B, inner_boundary, N_r, N_s, Re, dr, ds):
    omega_surface = omega[inner_boundary]
    A_surface = A[inner_boundary]
    B_surface = B[inner_boundary]

    p_surface = solve_for_pressure_mizumoto(omega, ddr, dds, inner_boundary, N_r, N_s, Re, dr, ds)

    # Close the contour for all integrands
    p_closed = np.append(p_surface, p_surface[0])
    A_closed = np.append(A_surface, A_surface[0])
    B_closed = np.append(B_surface, B_surface[0])
    omega_closed = np.append(omega_surface, omega_surface[0])

    # Pressure contributions
    C_Dp = 2.0 * np.trapezoid(p_closed * A_closed, dx=ds)
    C_Lp = 2.0 * np.trapezoid(p_closed * B_closed, dx=ds)

    # Friction contributions (note signs depend on your convention)
    C_Df = (2.0 / Re) * np.trapezoid(omega_closed * B_closed, dx=ds)
    C_Lf = (2.0 / Re) * np.trapezoid(omega_closed * A_closed, dx=ds)

    C_D = C_Dp - C_Df  # or + depending on sign convention
    C_L = C_Lp + C_Lf  # friction contributes to lift!

    return C_D, C_L, p_surface,C_Dp,C_Lp,C_Df,C_Lf

"""
Recover surface pressure and aerodynamic coefficients from the vorticity field
(paper Sec. 2.5, Eq. 11). Pressure comes from the wall tangential-momentum
balance; lift and drag are split into pressure and friction contributions.

Equation/section numbers refer to arXiv:2605.19468 (v2).
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid

def solve_for_pressure_mizumoto(omega, ddr, dds, inner_boundary, N_r, N_s, Re, dr, ds):
    """Surface pressure from the wall balance dP/ds = -(1/Re)(d omega/d r)|_Gamma.

    Integrated spectrally (FFT) along the periodic airfoil contour. The k=0 mode
    is set to zero to impose the gauge integral_Gamma P ds = 0 (pressure is
    defined up to a constant).
    """

    domega_dr_surface = (ddr @ omega)[inner_boundary]
    f = -domega_dr_surface / Re

    F = np.fft.rfft(f)
    k = np.fft.rfftfreq(N_s, d=ds / (2 * np.pi))  # wavenumbers

    P = np.zeros_like(F)
    P[1:] = F[1:] / (1j * k[1:])
    P[0]  = 0.0  # gauge: mean pressure = 0

    return np.fft.irfft(P, n=N_s)


def calculate_forces_mizumoto(omega, ddr, dds, A, B, inner_boundary, N_r, N_s, Re, dr, ds):
    """Lift and drag coefficients from surface integrals (paper Eq. 11).

    C_Dp, C_Lp : pressure parts  (P integrated against the map normals A, B)
    C_Df, C_Lf : friction parts  (vorticity / Re)
    The factor 2 is the nondimensionalization q_inf = 1/2 (so C = 2F). The
    contour is closed (first point appended) before trapezoidal integration.
    """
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

    # Friction contributions 
    C_Df = (2.0 / Re) * np.trapezoid(omega_closed * B_closed, dx=ds)
    C_Lf = (2.0 / Re) * np.trapezoid(omega_closed * A_closed, dx=ds)

    C_D = C_Dp - C_Df  
    C_L = C_Lp + C_Lf  

    return C_D, C_L, p_surface,C_Dp,C_Lp,C_Df,C_Lf

"""
run_map.py -- drive wegmann_foil.py the way the old Theodorsen chain was used.

Old pipeline                          ->  new equivalent
-----------------------------------------------------------------------
inverse_joukowski_with_params(...)    ->  done internally (continuation-
                                          safe branch, normalization)
theodorsen_integral_equation(...)     ->  WegmannFoil(...)  (the solve)
reconstruct_mapping(...)              ->  f.z_of_w(exp(1j*t)), f.z1
full_laurent_coefficients(...)        ->  f.c (zeta-map), f.d (z-map),
                                          f.m1_z = coefficient of w
phi, theta arrays                     ->  f.phi (circle angle t),
                                          f.S   (curve parameter),
                                          f.theta (polar angle, diagnostic)
"""
import numpy as np
import matplotlib.pyplot as plt
from wegmann_foil import WegmannFoil
from cst_airfoil import cst_coordinates


def generate_airfoil(m=0.2, p=0.35, t=0.01, q=1.5, n_points=1000):
    """4-parameter airfoil: NACA-style camber line (max camber m at x=p),
    thickness t, and TE closure exponent q (thickness ~ (1-x)^q near the
    TE: q = 1.5 gives a Joukowsky-like cusp, q = 1 a wedge).
    Returns Selig-ordered (x, y): TE -> upper -> LE -> lower -> TE."""
    beta = np.linspace(0.0, np.pi, n_points // 2 + 1)
    x = 0.5 * (1.0 + np.cos(beta))                       # 1 -> 0, cosine spaced
    # thickness distribution, closed TE with exponent q
    yt = t / 0.2 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                    + 0.2843 * x**3 - 0.1015 * x**4)
    yt *= (1.0 - x) ** (q - 1.0) / (1.0 - x[len(x)//2]) ** (q - 1.0) \
        if q != 1.0 else 1.0
    yt = np.abs(yt)
    yt[0] = 0.0                                          # exact closure
    # camber line
    yc = np.where(x < p, m / p**2 * (2*p*x - x**2),
                  m / (1-p)**2 * ((1 - 2*p) + 2*p*x - x**2))
    dyc = np.where(x < p, 2*m / p**2 * (p - x),
                   2*m / (1-p)**2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt*np.sin(th), yc + yt*np.cos(th)
    xl, yl = x + yt*np.sin(th), yc - yt*np.cos(th)
    X = np.r_[xu, xl[::-1][1:]]
    Y = np.r_[yu, yl[::-1][1:]]
    return np.column_stack([X, Y])

def read_airfoil_file(datFileName):
    """
    Read airfoil coordinates from file.
    Handles files with or without header.
    """
    with open(datFileName, 'r') as datFile:
        datPoints = datFile.read().split('\n')
    
    # Remove empty lines
    datPoints = [line.strip() for line in datPoints if line.strip()]
    
    # Try to detect if first line is a header
    first_line_parts = datPoints[0].split()
    try:
        float(first_line_parts[0])
        has_header = False
    except ValueError:
        has_header = True
    
    if has_header:
        datPoints.pop(0)
    
    # Check if trailing edge is repeated
    first_point = datPoints[0].split()
    last_point = datPoints[-1].split()
    
    # if (abs(float(first_point[0]) - float(last_point[0])) < 1e-6 and 
    #     abs(float(first_point[1]) - float(last_point[1])) < 1e-6):
    #     datPoints.pop(-1)
    
    # Convert to coordinates
    coordinates = []
    for line in datPoints:
        parts = line.split()
        if len(parts) >= 2:
            coordinates.append([float(parts[0]), float(parts[1])])
    
    return np.array(coordinates)

if __name__ == "__main__":
    m, p, t, q = 0.1, 0.6, 0.01, 1.5
    coordinates = generate_airfoil(m=m, p=p, t=t, q=q, n_points=1000)


    # coordinates = cst_coordinates(c_coeffs, d_coeffs, z_te=z_te, n_points=1000)
    # coordinates = read_airfoil_file('/Users/gz/Documents/Papers/LowReynoldsDesign/coordinates_jouk.txt')
    
    # ---- the whole map in one call -----------------------------------
    # kt_exponent=None  -> auto Karman-Trefftz (recommended; removes the
    #                      TE corner exactly).  Use kt_exponent=2.0 to
    #                      force the plain Joukowsky pre-map z = zeta+1/zeta.
    f = WegmannFoil(coordinates, nPoints=2048, kt_exponent=None,
                    tol=1e-10, verbose=True)
    coefficients = f.full_laurent_coefficients(nCoeffs=50, frame='original')
    t_TE = f.t_TE

    t_fine = np.linspace(0.0, 2.0*np.pi, 4000, endpoint=False)
    z_reconstructed = f.z_of_w(np.exp(1j*t_fine))        # normalized frame
    z_orig_frame    = f.to_original(z_reconstructed)     # your (x, y) frame

    # ---- plots, panel-for-panel as before ----------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].plot(coordinates[:, 0], coordinates[:, 1], 'b-', lw=2)
    axes[0, 0].set_title('Input airfoil (m=%.2f p=%.2f t=%.2f q=%.2f)'
                         % (m, p, t, q))

    axes[0, 1].plot(f.zeta_nodes.real, f.zeta_nodes.imag, 'r-')
    th_c = np.linspace(0, 2*np.pi, 400)
    axes[0, 1].plot(np.cos(th_c), np.sin(th_c), 'g--', lw=0.6)
    axes[0, 1].set_title('Near-circle (%sstar-shaped)'
                         % ('' if f.starlike else 'NOT '))

    axes[0, 2].plot(z_reconstructed.real, z_reconstructed.imag, 'g-', lw=2)
    axes[0, 2].set_title('z(e^{it}) from the computed map')

    axes[1, 0].plot(coordinates[:, 0], coordinates[:, 1], 'b-',
                    label='input')
    axes[1, 0].plot(z_orig_frame.real, z_orig_frame.imag, 'r--',
                    label='mapped circle (back in input frame)')
    axes[1, 0].set_title('Input vs reconstructed')
    axes[1, 0].legend()

    axes[1, 1].plot(f.phi, f.S, 'b-')
    axes[1, 1].plot(f.phi, f.phi, 'r--', alpha=0.5, label='S = t')
    axes[1, 1].set_xlabel('t (circle angle)')
    axes[1, 1].set_ylabel('S (curve parameter)')
    axes[1, 1].set_title('Boundary correspondence S(t)')
    axes[1, 1].legend()

    axes[1, 2].semilogy(f.history, 'ko-')
    axes[1, 2].set_xlabel('iteration')
    axes[1, 2].set_ylabel('max|u|')
    axes[1, 2].set_title('Wegmann convergence')

    for ax in axes.flat[:4]:
        ax.set_aspect('equal')
    for ax in axes.flat:
        ax.grid(True)
    plt.tight_layout()
    plt.show()

    # ---- numbers the old pipeline produced ---------------------------
    print("\npsi0 = ln m         :", f.psi0)
    print("capacity m_z = z'(inf):", abs(f.m1_z))
    print("zero-lift angle      : %.4f deg" % np.degrees(f.eta_t))
    print("Laurent coeffs of z(w): m1_z*w + d[0] + d[1]/w + ...")
    print("  m1_z =", f.m1_z)
    print("  d[:6] =", np.round(f.d[:6], 8))
    print("a posteriori accuracy (analyticity residual, z-map): %.2e"
          % f.analyticity_residual_z)
    
    print(coefficients)
    print(f't_te = {t_TE}')

def get_coeff_laurent(m,p,t,q, nPoints=512, resTol=1e-8, nCoeffs=15):
    coordinates = generate_airfoil(m=m, p=p, t=t, q=q, n_points=1000)

    # ---- the whole map in one call -----------------------------------
    # kt_exponent=None  -> auto Karman-Trefftz (recommended; removes the
    #                      TE corner exactly).  Use kt_exponent=2.0 to
    #                      force the plain Joukowsky pre-map z = zeta+1/zeta.
    f = WegmannFoil(coordinates, nPoints=nPoints, kt_exponent=None,
                    tol=resTol, verbose=True)
    coefficients = f.full_laurent_coefficients(nCoeffs=nCoeffs)   
    return coefficients

def get_coeff_laurent_cst(c_coeffs, d_coeffs, z_te=0.0,
                          nPoints=512, resTol=1e-8, nCoeffs=15):
    
    coordinates = cst_coordinates(c_coeffs, d_coeffs, z_te=z_te, n_points=1000)
    f = WegmannFoil(coordinates, nPoints=nPoints, kt_exponent=None,
                    tol=resTol, verbose=False)
    return f.full_laurent_coefficients(nCoeffs=nCoeffs)
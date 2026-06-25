"""
CST (Class-Shape Transformation) airfoil parametrisation: a class function times
a Bernstein-polynomial shape series defines the camber and thickness curves.
Includes symbolic (sympy) helpers.
"""
import numpy as np
from scipy.integrate import trapezoid as trapz
from matplotlib import pyplot as plt
import sympy as sp
from scipy.special import comb
from sympy import I

# CST method implementation
def bernstein_polynomial(i, n, x):
    """Compute Bernstein polynomial B_{i,n}(x)"""
    return comb(n, i) * (x ** i) * ((1 - x) ** (n - i))

def shape_function(x, coeffs):
    """
    Compute the shape function S(x)
    
    Parameters:
    x: coordinate (0 to 1)
    coeffs: list of coefficients a0 to a_n
    """
    n = len(coeffs) - 1  # Degree of Bernstein polynomials
    S = 0
    
    # Bernstein polynomial part
    for i, a in enumerate(coeffs):
        S += a * bernstein_polynomial(i, n, x)
    
    return S

def cst_surface(x, coeffs, z_te=0):
    """
    Generate a single surface (upper or lower) using CST method
    
    Parameters:
    x: array of x-coordinates (0 to 1)
    coeffs: list of shape function coefficients (a0 to a_n)
    z_te: trailing-edge thickness
    
    Returns:
    z: array of z-coordinates
    """
    z = np.zeros_like(x)
    
    for i, xi in enumerate(x):
        # CST formula: z(x) = (x^0.5 * (1-x)) * S(x) + x * z_te
        S = shape_function(xi, coeffs)
        z[i] = (xi ** 0.5 * (1 - xi)) * S + xi * z_te
    
    return z

def generate_airfoil_from_cst(coeffs_upper, coeffs_lower, n_points=300, z_te=0.0):
    """
    Generate full airfoil coordinates using CST method
    
    Parameters:
    coeffs_upper: coefficients for upper surface (list or numpy array)
    coeffs_lower: coefficients for lower surface (list or numpy array)
    n_points: number of points for each surface
    z_te: trailing-edge thickness (positive for upper, negative for lower)
    
    Returns:
    coordinates: numpy array of (x,y) coordinates arranged from upper TE to lower TE
    """
    # Generate x-coordinates (from LE to TE)
    x = np.linspace(0, 1, n_points)
    
    # Upper surface (positive z_te)
    z_upper = cst_surface(x, coeffs_upper, z_te)
    
    # Lower surface (negative z_te to close the TE)
    z_lower = cst_surface(x, coeffs_lower, z_te)
    
    # Combine upper and lower surfaces
    # Upper surface from TE to LE (reverse order for clockwise orientation)
    x_upper = x[::-1]
    y_upper = z_upper[::-1]
    
    # Lower surface from LE to TE
    x_lower = x[1:]  # Skip LE point to avoid duplication
    y_lower = z_lower[1:]
    
    # Combine coordinates
    x_coords = np.concatenate([x_upper, x_lower])
    y_coords = np.concatenate([y_upper, y_lower])
    
    return np.column_stack([x_coords, y_coords])


def theodorsen_map_fast(coeffs_upper, coeffs_lower,z_te, nPoints=100, resTol=0.001, maxIter=50, nCoeffs=10):
    """
    Fast Theodorsen mapping using vectorized operations from Code 2
    """
    # Generate airfoil coordinates using CST
    print(f"Generating airfoil using CST with {nPoints} points...")
    coords = generate_airfoil_from_cst(coeffs_upper, coeffs_lower, nPoints,z_te)
    
    # Create complex array from coordinates
    z1 = coords[:,0] + 1j*coords[:,1]
    
    # Find leading edge index (minimum x)
    LEindex = int(np.argmin(z1.real))
    
    # Calculate leading edge radius (keep your original function)
    def get_radius(x1, y1, x2, y2, x3, y3):
        A = x1*(y2-y3) - y1*(x2-x3) + x2*y3 - x3*y2
        B = (x1**2+y1**2)*(y3-y2) + (x2**2+y2**2)*(y1-y3) + (x3**2+y3**2)*(y2-y1)
        C = (x1**2+y1**2)*(x2-x3) + (x2**2+y2**2)*(x3-x1) + (x3**2+y3**2)*(x1-x2)
        D = (x1**2+y1**2)*(x3*y2-x2*y3) + (x2**2+y2**2)*(x1*y3-x3*y1) + (x3**2+y3**2)*(x2*y1-x1*y2)
        return np.sqrt((B**2+C**2-4*A*D)/(4*A**2)) if A != 0 else 0
    
    LEradius = get_radius(z1[LEindex-1].real, z1[LEindex-1].imag,
                          z1[LEindex].real, z1[LEindex].imag,
                          z1[LEindex+1].real, z1[LEindex+1].imag)
    
    # Scale and shift airfoil
    z1 = 4/(1-0.5*LEradius) * z1
    z1 = z1 - z1[0].real + 2
    
    # Inverse Joukowsky mapping (keep your original branch selection)
    z2 = np.empty(len(z1), dtype=complex)
    z2[0] = z1[0]/2 + ((z1[0]/2)**2 - 1)**0.5
    
    z2_1 = z1[1]/2 + ((z1[1]/2)**2 - 1)**0.5
    z2_2 = z1[1]/2 - ((z1[1]/2)**2 - 1)**0.5
    z2[1] = z2_1 if z2_1.imag > 0 else z2_2
    
    for i in range(2, len(z2)):
        z2_1 = z1[i]/2 + ((z1[i]/2)**2 - 1)**0.5
        z2_2 = z1[i]/2 - ((z1[i]/2)**2 - 1)**0.5
        
        v3 = z2[i-1] - z2[i-2]
        v1 = z2_1 - z2[i-1]
        v2 = z2_2 - z2[i-1]
        
        cos1 = (v1.real*v3.real + v1.imag*v3.imag)/np.abs(v1)/np.abs(v3)
        cos2 = (v2.real*v3.real + v2.imag*v3.imag)/np.abs(v2)/np.abs(v3)
        
        z2[i] = z2_1 if cos1 > cos2 else z2_2
    
    # Convert to polar coordinates
    psi = np.log(np.abs(z2))
    theta = np.angle(z2)
    theta[theta < 0] += 2*np.pi
    
    # Sort by theta
    sort_idx = np.argsort(theta)
    theta = theta[sort_idx]
    psi = psi[sort_idx]
    
    # Remove duplicate theta values if any
    _, unique_idx = np.unique(theta, return_index=True)
    theta = theta[unique_idx]
    psi = psi[unique_idx]
    
    # ========== FAST PART - Using Code 2's vectorization ==========
    
    # Periodic extension for interpolation (from Code 2)
    theta_per = np.concatenate([theta - 2*np.pi, theta, theta + 2*np.pi])
    psi_per = np.tile(psi, 3)
    
    def _interp(queries):
        """Vectorized interpolation from Code 2"""
        return np.interp(queries % (2*np.pi), theta_per, psi_per)
    
    # Theodorsen iteration setup (from Code 2)
    phi = np.linspace(0, 2*np.pi, nPoints, endpoint=False)
    delPhi = phi[1] - phi[0]
    
    # Build kernel matrix once (vectorized - THIS IS THE KEY SPEEDUP)
    diff = phi[:, None] - phi[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        kernel = np.log(
            np.abs(np.sin(0.5*(diff + 0.5*delPhi))) /
            np.abs(np.sin(0.5*(diff - 0.5*delPhi)))
        )
    np.fill_diagonal(kernel, 0.0)
    
    etaOld = np.zeros(nPoints)
    res = 1
    iter_count = 0
    
    print(f'Starting FAST Theodorsen iteration with {nPoints} points...')
    
    while res > resTol and iter_count < maxIter:
        # Vectorized evaluation of psi at all points (no Python loops!)
        psi_vals = _interp(phi - etaOld)
        
        # Matrix multiplication (fast C-level operation)
        off_diag = 2.0 * (psi_vals @ kernel)
        
        # Vectorized diagonal calculation (from Code 2)
        eps = 1e-6
        theta_plus = (phi - etaOld + eps) % (2*np.pi)
        theta_minus = (phi - etaOld - eps) % (2*np.pi)
        dpsi_dtheta = (_interp(theta_plus) - _interp(theta_minus)) / (2*eps)
        deta_dphi = (np.roll(etaOld, -1) - np.roll(etaOld, 1)) / (2.0 * delPhi)
        diag = 2.0 * delPhi * dpsi_dtheta * (1.0 - deta_dphi)
        
        etaNew = -(off_diag + diag) / (2.0*np.pi)
        
        res = np.max(np.abs(etaNew - etaOld))
        etaOld = etaNew.copy()
        iter_count += 1
        print(f'Iteration {iter_count}: residual = {res:.6f}')
    
    # Recompute arrays with converged eta (vectorized)
    theta_mapped = phi - etaNew
    psi_mapped = _interp(theta_mapped)
    z2_mapped = np.exp(psi_mapped) * (np.cos(theta_mapped) + 1j*np.sin(theta_mapped))
    z1_mapped = z2_mapped + 1/z2_mapped
    
    # Rest of your coefficient calculation remains the same...
    # (Keep your original Fourier analysis and coefficient extraction)
    
    # Calculate average exponential scaling factor
    phi_temp = np.append(phi, phi[0] + 2*np.pi)
    psi_temp = np.append(psi_mapped, psi_mapped[0])
    psi0 = 0.5/np.pi * trapz(psi_temp, phi_temp)
    
    # Unit circle points
    z3 = np.exp(psi0) * (np.cos(phi) + 1j*np.sin(phi))
    
    # Calculate mapping coefficients (keep your original method)
    print(f'\nCalculating mapping coefficients with {nCoeffs} terms...')
    
    c = np.zeros(nCoeffs + 1, dtype=complex)
    for n in range(nCoeffs + 1):
        cos_term = np.array([psi_temp[i] * np.cos((n+1)*phi_temp[i]) for i in range(len(phi_temp))])
        sin_term = np.array([psi_temp[i] * np.sin((n+1)*phi_temp[i]) for i in range(len(phi_temp))])
        A = np.exp(psi0)**(n+1)/np.pi * trapz(cos_term, phi_temp)
        B = np.exp(psi0)**(n+1)/np.pi * trapz(sin_term, phi_temp)
        c[n] = A + B*1j
    
    k = np.zeros(nCoeffs + 2, dtype=complex)
    h = np.zeros(nCoeffs + 2, dtype=complex)
    k[0] = 1
    h[0] = 1
    
    for n in range(nCoeffs + 1):
        k[n+1] = sum([k[n-o]*c[o]*(o+1)/(n+1) for o in range(n+1)])
        h[n+1] = sum([-h[n-o]*c[o]*(o+1)/(n+1) for o in range(n+1)])
    
    a_original = np.zeros(nCoeffs, dtype=complex)
    for n in range(nCoeffs):
        a_original[n] = k[n+2] + h[n]
    
    c0_original = c[0]
    R = np.exp(psi0)
    
    c0_unit = c0_original / R
    a_unit = np.zeros(nCoeffs, dtype=complex)
    for n in range(nCoeffs):
        a_unit[n] = a_original[n] / (R**(n+2))
    
    # Create SymPy expression
    xi = sp.Symbol('xi', complex=True)
    mapping_expr = c0_unit + xi
    for n in range(nCoeffs):
        mapping_expr += a_unit[n] / (xi**(n+1))
    
    phi_sym = sp.Symbol('phi', real=True)
    xi_expr = sp.exp(I * phi_sym)
    mapping_angle_expr = mapping_expr.subs(xi, xi_expr)
    mapping_angle_expr = sp.simplify(mapping_angle_expr)
    
    coefficients = {
        'c0': c0_unit,
        'a': a_unit,
    }
    
    xi_points = np.exp(1j * phi)
    z_from_unit_circle = c0_unit + xi_points
    for n in range(nCoeffs):
        z_from_unit_circle += a_unit[n] / (xi_points**(n+1))
    
    return coefficients
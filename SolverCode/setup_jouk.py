"""
Grid generation, conformal mapping, and Newton-system assembly for the
streamfunction-vorticity Navier-Stokes solver (paper Sec. 2).

The airfoil exterior is mapped to a rectangular (r, s) computational grid by a
two-stage conformal map (Sec. 2.1, Fig. 1). All operators below act on that
rectangular grid; the geometry enters only through the metric factor
detJ = A^2 + B^2 with A = Re(phi' a z), B = Im(phi' a z).

Equation/section numbers refer to arXiv:2605.19468 (v2).
"""
import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse import coo_matrix
def Jouk_transform(z,k):
    # Joukowski map phi(z) = z + k^2/z (z is already the shifted circle
    # coordinate). Sends the unit circle to the airfoil contour; paper Sec. 2.3.
    # k controls thickness -> 0 thickness (flat plate) at the upper bound in Eq. 5.
    return z  + k**2/(z)

def calculate_phi_prime(z_comp,k):
    # phi'(z) = 1 - k^2/z^2. Enters the map Jacobian A = Re(phi' a z),
    # B = Im(phi' a z) used to transform the equations (Sec. 2.1).
    return (1 - k**2/(z_comp)**2)

def boundary_condition_psi_r1(mapped_z,u_infinity = 1):
    """Boundary condition at r = r1"""
    x = mapped_z.real
    y = mapped_z.imag
    return u_infinity*(y)


def create_derivative_operators(N_r, N_s, dr, ds):
    """Second-order finite-difference operators in r and s (paper Sec. 2.5).

    r is bounded: central differences inside, one-sided 3-/4-point stencils at
    the inner (airfoil) and outer (far-field) boundaries.
    s is periodic: the j=0 and j=N_s-1 rows wrap around (corner entries below).
    """

    main_diag = np.zeros(N_r)
    lower_diag = np.full(N_r - 1, -1/(2*dr))
    upper_diag = np.full(N_r - 1, 1/(2*dr))

    d1r = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1],
                shape=(N_r, N_r), format='lil')
    # one-sided stencils at the r-boundaries (no wrap-around there)
    d1r[0,0] = -3.0/(2*dr)
    d1r[0,1] = 4.0/(2*dr)
    d1r[0,2] = -1.0/(2*dr)
    d1r[-1,-1] = 3.0/(2*dr)
    d1r[-1,-2] = -4.0/(2*dr)
    d1r[-1,-3] = 1.0/(2*dr)
    d1r = d1r.tocsr()
    
    # First derivative in θ: ∂/∂θ (periodic)
    main_diag = np.zeros(N_s)
    lower_diag = np.full(N_s - 1, -1/(2*ds))
    upper_diag = np.full(N_s - 1, 1/(2*ds))
    
    d1s = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1],
                shape=(N_s, N_s), format='lil')
    # periodic wrap in s
    d1s[0, -1] = -1.0/(2*ds)
    d1s[-1, 0] = 1.0/(2*ds)
    d1s = d1s.tocsr()
    
    # Second derivative in r: ∂²/∂r²
    main_diag = np.full(N_r, -2/(dr**2))
    lower_diag = np.full(N_r - 1, 1/(dr**2))
    upper_diag = np.full(N_r - 1, 1/(dr**2))
    
    d2r = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1],
                shape=(N_r, N_r), format='lil')
    d2r[0,0] = 2.0/(dr**2)
    d2r[0,1] = -5.0/(dr**2)
    d2r[0,2] = 4.0/(dr**2)
    d2r[0,3] = -1.0/(dr**2)
    d2r[-1,-1] = 2.0/(dr**2)
    d2r[-1,-2] = -5.0/(dr**2)
    d2r[-1,-3] = 4.0/(dr**2)
    d2r[-1,-4] = -1.0/(dr**2)
    d2r = d2r.tocsr()
    
    # Second derivative in θ: ∂²/∂θ² (periodic)
    main_diag = np.full(N_s, -2/(ds**2))
    lower_diag = np.full(N_s - 1, 1/(ds**2))
    upper_diag = np.full(N_s - 1, 1/(ds**2))
    
    d2s = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1],
                shape=(N_s, N_s), format='lil')
    d2s[0, -1] = 1.0/(ds**2)
    d2s[-1, 0] = 1.0/(ds**2)
    d2s = d2s.tocsr()
    
    return d1r, d1s,d2r,d2s
def initialise(N_r,N_s,Re,r_max,s_max,shift_x,shift_y,k,angle_of_attack):
    """Build the grid, conformal map, derivative operators, and initial guess.

    Returns the geometry metrics (detJ, A, B), grid spacings, mapped physical
    coordinates, the (r,s) derivative operators (ddr, dds, Laplace), the
    inverse-Jacobian operator, the inner-boundary index list, and the
    potential-flow initial guess (psi, omega) for the Newton solver.
    """

    r = np.linspace(0,r_max,N_r,dtype=np.float64)
    dr = r[1]-r[0]
    # s is periodic, so the final point is dropped to avoid duplicating s=0
    s = np.linspace(0,s_max,N_s,endpoint=False,dtype=np.float64)
    ds = s[1] - s[0]

    rr,ss = np.meshgrid(r,s)
    rr_flat = rr.flatten()
    ss_flat = ss.flatten()
    # lift the 1-D stencils to the 2-D grid; Laplace = d^2/dr^2 + d^2/ds^2
    d1r, d1s,d2r,d2s = create_derivative_operators(N_r, N_s, dr, ds)
    ddr = kron(eye(N_s), d1r)
    dds = kron(d1s, eye(N_r))
    ddr2 = kron(eye(N_s),d2r)
    dds2 = kron(d2s,eye(N_r))

    Laplace = ddr2 + dds2

    inner_radius = 1
    # stretching a of the first map z = exp(a(r+i s)); larger a => larger domain
    a_exp = 2*np.pi/s_max
    z_0 = shift_x + 1j*shift_y
    # rotate the angular grid by half a cell so the leading/trailing edges sit
    # between grid points, not on them (avoids sampling the sharp TE exactly)
    cut_angle = np.pi / N_s
    # (r,s) -> annulus -> circle shifted to z_0 (two-stage map, Sec. 2.1 / Fig. 1)
    z_comp = inner_radius*np.exp(a_exp*rr_flat + 1j*(a_exp*ss_flat + cut_angle)) + z_0
    z_comp_streamfunction = inner_radius*np.exp(a_exp*rr_flat + 1j*(a_exp*ss_flat + cut_angle)) * np.exp(1j*angle_of_attack) + z_0
    inner_boundary = np.arange(0, N_s * N_r, N_r, dtype=np.int64)
    # annulus -> physical airfoil via the Joukowski map
    mapped_z = Jouk_transform(z_comp,k=k)
    airfoil_boundary = mapped_z[inner_boundary]
    x_coords = airfoil_boundary.real
    index_le = np.argmin(x_coords)
    index_te = np.argmax(x_coords)
    chord_length = abs(airfoil_boundary[index_te] - airfoil_boundary[index_le])
    print(chord_length)
    # normalize to unit chord and rotate by the angle of attack (Eq. 6)
    mapped_z = mapped_z/chord_length* np.exp(1j*angle_of_attack)
    # A, B, detJ are the Jacobian of the full composite map, d(x,y)/d(r,s) (Sec. 2.1)
    prejacobian = calculate_phi_prime(z_comp,k=k)*a_exp*(z_comp - z_0)/chord_length*np.exp(1j*angle_of_attack)
    A = prejacobian.real
    B = prejacobian.imag
    detJ = A**2 + B**2
    # 1/detJ: the Laplacian transforms as (1/detJ) * Lap_{r,s} under the map (Eq. 2)
    jac_inv = diags(1.0/detJ, 0, format='csr')

    inner_boundary = np.arange(0, N_s * N_r, N_r, dtype=np.int64)

    L_with_jac = jac_inv @ Laplace
    # circulation fixed by the Kutta condition (finite velocity at the TE);
    # k==0 is the symmetric case with zero circulation
    if k == 0:
        gamma = 0
    else:
        gamma = np.real(-2*np.pi*1j*((k-z_0)*np.exp(-1j*angle_of_attack)-1/((k-z_0)*np.exp(-1j*angle_of_attack))))

    # complex potential of flow past the shifted circle
    f = np.exp(-1j*0)*(z_comp_streamfunction - z_0 + np.exp(2*1j*0)/(z_comp_streamfunction-z_0)) - 1j*gamma/(2*np.pi) * np.log((z_comp_streamfunction-z_0)*np.exp(-1j*0))

    # potential-flow seed for Newton at low Re (Sec. 2.5): psi0 = Im(f), omega0 = -Lap psi0
    psi = np.imag(f)
    omega = -L_with_jac @ psi

    return detJ, dr, ds, mapped_z,ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega,A,B

def get_something(psi,omega,ddr,dds,Laplace,detJ,Re):
    """Current residuals of the two governing equations at (psi, omega).

    rhs1 : vorticity transport, -(1/Re)Lap omega + (psi_s w_r - psi_r w_s)  (Eq. 4, top)
    rhs2 : Poisson coupling,     -Lap psi - detJ * omega                    (Eq. 4, bottom)
    The assembler turns these into the Newton right-hand side (Eqs. 15b, 15c).
    """

    dwdr = ddr @ omega
    dwds = dds @ omega
    dpsidr = ddr @ psi
    dpsids = dds @ psi
    rhs1 = -1/Re* Laplace@omega + (dpsids * dwdr - dpsidr * dwds)
    rhs2 = -Laplace@psi - detJ*omega
    return dwdr, dwds, dpsidr, dpsids, rhs1, rhs2

def first_derivative_operators(A_diag,B_diag,jac_inv,ddr,dds):
    # Physical d/dx, d/dy as operators on the (r,s) grid, from the conformal
    # chain rule: d/dx = (1/detJ)(A d/dr - B d/ds), d/dy = (1/detJ)(B d/dr + A d/ds).
    x_derivative = jac_inv@A_diag@ddr - jac_inv@B_diag@dds
    y_derivative = jac_inv@B_diag@ddr + jac_inv@A_diag@dds
    return x_derivative,y_derivative
def second_derivative_operators(A_diag, B_diag, jac_inv, ddr, dds, ddr2, dds2,drs):
    """Physical 2nd-derivative operators d2/dx2, d2/dy2, d2/dxdy on the (r,s) grid.

    Each is the chain rule applied twice: three terms per operator from
    differentiating the metric fields (A, B, 1/detJ) and the base stencils.
    Provided for diagnostics / alternative force evaluations; the main solver
    uses the transformed Laplacian directly.
    """
    # Extract coefficient fields as vectors
    A = A_diag.diagonal()
    B = B_diag.diagonal()
    jac_inv_vec = jac_inv.diagonal()
    
    # Compute derivatives of A and B
    dA_dr = ddr @ A
    dA_ds = dds @ A
    dB_dr = ddr @ B
    dB_ds = dds @ B
    
    # Compute ∂A/∂x, ∂A/∂y, ∂B/∂x, ∂B/∂y using equation (6)
    dA_dx = jac_inv @ (A_diag @ dA_dr - B_diag @ dA_ds)
    dA_dy = jac_inv @ (B_diag @ dA_dr + A_diag @ dA_ds)
    dB_dx = jac_inv @ (A_diag @ dB_dr - B_diag @ dB_ds)
    dB_dy = jac_inv @ (B_diag @ dB_dr + A_diag @ dB_ds)
    
    # Compute derivatives of 1/detJ
    djac_inv_dr = ddr @ jac_inv_vec
    djac_inv_ds = dds @ jac_inv_vec
    djac_inv_dx = jac_inv @ (A_diag @ djac_inv_dr - B_diag @ djac_inv_ds)
    djac_inv_dy = jac_inv @ (B_diag @ djac_inv_dr + A_diag @ djac_inv_ds)
    
    # Create diagonal matrices for coefficient fields
    dA_dx_diag = diags(dA_dx, 0, format='csr')
    dA_dy_diag = diags(dA_dy, 0, format='csr')
    dB_dx_diag = diags(dB_dx, 0, format='csr')
    dB_dy_diag = diags(dB_dy, 0, format='csr')
    djac_inv_dx_diag = diags(djac_inv_dx, 0, format='csr')
    djac_inv_dy_diag = diags(djac_inv_dy, 0, format='csr')
    jac_inv_sq = diags(jac_inv_vec**2, 0, format='csr')

    term1_xx = djac_inv_dx_diag @ (A_diag @ ddr - B_diag @ dds)

    term2_xx = jac_inv @ (dA_dx_diag @ ddr - dB_dx_diag @ dds)

    term3_xx = jac_inv_sq @ (A_diag @ A_diag @ ddr2 + B_diag @ B_diag @ dds2 
                             - 2.0 * A_diag @ B_diag @ drs)
    
    second_xx = term1_xx + term2_xx + term3_xx
    term1_yy = djac_inv_dy_diag @ (B_diag @ ddr + A_diag @ dds)
    term2_yy = jac_inv @ (dB_dy_diag @ ddr + dA_dy_diag @ dds)
    term3_yy = jac_inv_sq @ (B_diag @ B_diag @ ddr2 + A_diag @ A_diag @ dds2 
                             + 2.0 * A_diag @ B_diag @ drs)
    
    second_yy = term1_yy + term2_yy + term3_yy
    
    # ∂²/∂x∂y operator - Equation (9)
    # Term 1: ∂/∂x(1/detJ) · (B ∂/∂r + A ∂/∂s)
    term1_xy = djac_inv_dx_diag @ (B_diag @ ddr + A_diag @ dds)
    
    # Term 2: 1/detJ · (∂B/∂x · ∂/∂r + ∂A/∂x · ∂/∂s)
    term2_xy = jac_inv @ (dB_dx_diag @ ddr + dA_dx_diag @ dds)
    
    # Term 3: 1/(detJ)² · (AB(∂²/∂r² - ∂²/∂s²) + (A² - B²)∂²/∂r∂s)
    term3_xy = jac_inv_sq @ (A_diag @ B_diag @ (ddr2 - dds2) 
                             + (A_diag @ A_diag - B_diag @ B_diag) @ drs)
    
    second_xy = term1_xy + term2_xy + term3_xy
    
    return second_xx, second_yy, second_xy

# Unknowns are interleaved per node: [psi_0, omega_0, psi_1, omega_1, ...].
# psi -> even global indices, omega -> odd. Keeps the two fields' couplings in
# adjacent rows/cols for a tighter sparse pattern.
def idx_psi_vec(i, j, N_r):
    return 2 * (j * N_r + i)

def idx_omega_vec(i, j, N_r, N_s):
    return 2 * (j * N_r + i) + 1

def assemble_newton_system_vectorized(psi, omega, dwdr, dwds, dpsidr, dpsids, detJ,
                                      rhs1, rhs2, N_r, N_s, dr, ds, Re,B,A,angle_of_attack):
    """Assemble the sparse Newton Jacobian A_csr and residual b for one step.

    Vectorized COO assembly of the linearized system (paper Eqs. 15a-g). Six row
    blocks:
      Eq.1  vorticity transport, interior nodes         (Eq. 15a-b)
      Eq.2  Poisson coupling, interior nodes            (Eq. 15c)
      Eq.3  psi = 0        on airfoil   (Dirichlet)      (Eq. 15d)
      Eq.4  d psi/d r = 0  on airfoil   (no penetration) (Eq. 15e)
      Eq.5  d psi/d r = B  on far field (uniform stream) (Eq. 15f)
      Eq.6  omega = 0      on far field (irrotational)   (Eq. 15g)
    Solving A_csr @ delta = b gives the Newton increment (delta psi, delta omega).
    """
    n_total = 2 * N_r * N_s
    
    # Pre-allocate lists for COO format
    rows_list = []
    cols_list = []
    data_list = []
    b = np.zeros(n_total, dtype=np.float64)
    
    # ========================================================================
    # EQUATION 1: VORTICITY TRANSPORT (i=1 to N_r-2, all j)
    # ========================================================================
    n_interior = N_r - 2
    
    # Create meshgrid for interior points
    i_interior = np.arange(1, N_r - 1, dtype=np.int32)  # shape: (n_interior,)
    j_all = np.arange(N_s, dtype=np.int32)              # shape: (N_s,)
    
    # Create 2D grids: ii shape (n_interior, N_s), jj shape (n_interior, N_s)
    ii, jj = np.meshgrid(i_interior, j_all, indexing='ij')
    ii_flat = ii.ravel()  # shape: (n_interior * N_s,)
    jj_flat = jj.ravel()
    
    # Row indices for equation 1
    eq1_rows = np.arange(n_interior * N_s, dtype=np.int32)
    
    # Flat indices in the solution vectors
    flat_idx = jj_flat * N_r + ii_flat
    
    # Periodic boundary handling for j direction
    jp_flat = (jj_flat + 1) % N_s
    jm_flat = (jj_flat - 1) % N_s
    
    # Extract field values at interior points
    dpsidr_int = dpsidr[flat_idx]
    dpsids_int = dpsids[flat_idx]
    dwdr_int = dwdr[flat_idx]
    dwds_int = dwds[flat_idx]
    
    # Coefficients (vectorized)
    dr2_inv = 1.0 / (dr**2)
    ds2_inv = 1.0 / (ds**2)
    two_dr_inv = 1.0 / (2.0 * dr)
    two_ds_inv = 1.0 / (2.0 * ds)
    Re_inv = 1.0 / Re
    
    # --- Omega coefficients (5 per equation) ---
    # Central point: omega[i,j]
    rows_list.append(eq1_rows)
    cols_list.append(idx_omega_vec(ii_flat, jj_flat, N_r, N_s))
    data_list.append(-2.0 * Re_inv * (dr2_inv + ds2_inv) * np.ones_like(eq1_rows, dtype=np.float64))
    
    # omega[i+1,j]
    rows_list.append(eq1_rows)
    cols_list.append(idx_omega_vec(ii_flat + 1, jj_flat, N_r, N_s))
    data_list.append(Re_inv * dr2_inv - dpsids_int * two_dr_inv)
    
    # omega[i-1,j]
    rows_list.append(eq1_rows)
    cols_list.append(idx_omega_vec(ii_flat - 1, jj_flat, N_r, N_s))
    data_list.append(Re_inv * dr2_inv + dpsids_int * two_dr_inv)
    
    # omega[i,j+1] (periodic)
    rows_list.append(eq1_rows)
    cols_list.append(idx_omega_vec(ii_flat, jp_flat, N_r, N_s))
    data_list.append(Re_inv * ds2_inv + dpsidr_int * two_ds_inv)
    
    # omega[i,j-1] (periodic)
    rows_list.append(eq1_rows)
    cols_list.append(idx_omega_vec(ii_flat, jm_flat, N_r, N_s))
    data_list.append(Re_inv * ds2_inv - dpsidr_int * two_ds_inv)
    
    # --- Psi coefficients (4 per equation) ---
    # psi[i+1,j]
    rows_list.append(eq1_rows)
    cols_list.append(idx_psi_vec(ii_flat + 1, jj_flat, N_r))
    data_list.append(dwds_int * two_dr_inv)
    
    # psi[i-1,j]
    rows_list.append(eq1_rows)
    cols_list.append(idx_psi_vec(ii_flat - 1, jj_flat, N_r))
    data_list.append(-dwds_int * two_dr_inv)
    
    # psi[i,j+1]
    rows_list.append(eq1_rows)
    cols_list.append(idx_psi_vec(ii_flat, jp_flat, N_r))
    data_list.append(-dwdr_int * two_ds_inv)
    
    # psi[i,j-1]
    rows_list.append(eq1_rows)
    cols_list.append(idx_psi_vec(ii_flat, jm_flat, N_r))
    data_list.append(dwdr_int * two_ds_inv)
    
    # RHS for equation 1
    b[eq1_rows] = rhs1[flat_idx]
    
    # ========================================================================
# EQUATION 2: STREAM-VORTICITY (i=1 to N_r-2, all j)
# ========================================================================
    eq2_row_offset = n_interior * N_s
    eq2_rows = eq2_row_offset + np.arange(n_interior * N_s, dtype=np.int32)

# Reuse same interior point indices
# REMOVED: inv_detJ = 1.0 / detJ[flat_idx]

# --- Psi coefficients (5 per equation) ---
# psi[i+1,j]
    rows_list.append(eq2_rows)
    cols_list.append(idx_psi_vec(ii_flat + 1, jj_flat, N_r))
    data_list.append(dr2_inv * np.ones_like(eq2_rows, dtype=np.float64))  # was: inv_detJ * dr2_inv

# psi[i,j] (central)
    rows_list.append(eq2_rows)
    cols_list.append(idx_psi_vec(ii_flat, jj_flat, N_r))
    data_list.append((-2.0 * dr2_inv - 2.0 * ds2_inv) * np.ones_like(eq2_rows, dtype=np.float64))  # was: inv_detJ * (...)

# psi[i-1,j]
    rows_list.append(eq2_rows)
    cols_list.append(idx_psi_vec(ii_flat - 1, jj_flat, N_r))
    data_list.append(dr2_inv * np.ones_like(eq2_rows, dtype=np.float64))  # was: inv_detJ * dr2_inv

# psi[i,j+1]
    rows_list.append(eq2_rows)
    cols_list.append(idx_psi_vec(ii_flat, jp_flat, N_r))
    data_list.append(ds2_inv * np.ones_like(eq2_rows, dtype=np.float64))  # was: inv_detJ * ds2_inv

# psi[i,j-1]
    rows_list.append(eq2_rows)
    cols_list.append(idx_psi_vec(ii_flat, jm_flat, N_r))
    data_list.append(ds2_inv * np.ones_like(eq2_rows, dtype=np.float64))  # was: inv_detJ * ds2_inv

# --- Omega coefficient (1 per equation) ---
    # Poisson row multiplied through by detJ (so the coefficient is detJ, not 1):
    # avoids dividing by the tiny detJ near the trailing-edge cusp
    rows_list.append(eq2_rows)
    cols_list.append(idx_omega_vec(ii_flat, jj_flat, N_r, N_s))
    data_list.append(detJ[flat_idx])  # was: np.ones_like(eq2_rows, dtype=np.float64)

# RHS for equation 2
    b[eq2_rows] = rhs2[flat_idx]   
    # ========================================================================
    # EQUATION 3: BC ψ = 0 at i=0 (inner boundary - Dirichlet)
    # ========================================================================
    eq3_row_offset = 2 * n_interior * N_s
    j_boundary = np.arange(N_s, dtype=np.int32)
    eq3_rows = eq3_row_offset + j_boundary

    flat_boundary_0 = j_boundary * N_r + 0

    # δψ[0,j] = -ψ^k
    rows_list.append(eq3_rows)
    cols_list.append(idx_psi_vec(0, j_boundary, N_r))
    data_list.append(np.ones(N_s, dtype=np.float64))

    b[eq3_rows] = -psi[flat_boundary_0]

    # ========================================================================
    # EQUATION 4: BC ∂ψ/∂r = 0 at i=0 (inner boundary - no penetration)
    # ========================================================================
    eq4_row_offset = 2 * n_interior * N_s + N_s
    eq4_rows = eq4_row_offset + j_boundary

    # Forward 3-point stencil: (-3ψ₀ + 4ψ₁ - ψ₂)/(2dr) = -∂ψ/∂r
    # psi[0,j]: coefficient -3/(2dr)
    rows_list.append(eq4_rows)
    cols_list.append(idx_psi_vec(0, j_boundary, N_r))
    data_list.append(-3.0 / (2.0 * dr) * np.ones(N_s, dtype=np.float64))

    # psi[1,j]: coefficient 4/(2dr)
    rows_list.append(eq4_rows)
    cols_list.append(idx_psi_vec(1, j_boundary, N_r))
    data_list.append(4.0 / (2.0 * dr) * np.ones(N_s, dtype=np.float64))

    # psi[2,j]: coefficient -1/(2dr)
    rows_list.append(eq4_rows)
    cols_list.append(idx_psi_vec(2, j_boundary, N_r))
    data_list.append(-1.0 / (2.0 * dr) * np.ones(N_s, dtype=np.float64))

    # RHS: use precalculated dpsidr at inner boundary
    b[eq4_rows] = -dpsidr[flat_boundary_0]

    # ========================================================================
    # EQUATION 5: BC ∂ψ/∂r = B at i=N_r-1 (outer boundary - Neumann)
    # ========================================================================
    eq5_row_offset = 2 * n_interior * N_s + 2 * N_s
    eq5_rows = eq5_row_offset + j_boundary

    flat_boundary_end = j_boundary * N_r + (N_r - 1)

    # Backward 3-point stencil: (3ψ_{N-1} - 4ψ_{N-2} + ψ_{N-3})/(2dr) = B - ∂ψ/∂r
    # psi[N_r-1,j]: coefficient 3/(2dr)
    rows_list.append(eq5_rows)
    cols_list.append(idx_psi_vec(N_r - 1, j_boundary, N_r))
    data_list.append(3.0 / (2.0 * dr) * np.ones(N_s, dtype=np.float64))

    # psi[N_r-2,j]: coefficient -4/(2dr)
    rows_list.append(eq5_rows)
    cols_list.append(idx_psi_vec(N_r - 2, j_boundary, N_r))
    data_list.append(-4.0 / (2.0 * dr) * np.ones(N_s, dtype=np.float64))

    # psi[N_r-3,j]: coefficient 1/(2dr)
    rows_list.append(eq5_rows)
    cols_list.append(idx_psi_vec(N_r - 3, j_boundary, N_r))
    data_list.append(1.0 / (2.0 * dr) * np.ones(N_s, dtype=np.float64))

    # RHS: B - current ∂ψ/∂r
    B_outer = B[flat_boundary_end]*np.cos(0) + A[flat_boundary_end]*np.sin(0)  # Extract B at outer boundary
    b[eq5_rows] = B_outer - dpsidr[flat_boundary_end]

    # ========================================================================
    # EQUATION 6: BC ω = 0 at i=N_r-1 (outer boundary - Dirichlet)
    # ========================================================================
    eq6_row_offset = 2 * n_interior * N_s + 3 * N_s
    eq6_rows = eq6_row_offset + j_boundary

    # δω[N_r-1,j] = -ω^k
    rows_list.append(eq6_rows)
    cols_list.append(idx_omega_vec(N_r - 1, j_boundary, N_r, N_s))
    data_list.append(np.ones(N_s, dtype=np.float64))

    b[eq6_rows] = -omega[flat_boundary_end]
# ========================================================================
    # BUILD SPARSE MATRIX
    # ========================================================================
    # Concatenate all row/col/data arrays
    all_rows = np.concatenate(rows_list)
    all_cols = np.concatenate(cols_list)
    all_data = np.concatenate(data_list)
    
    # assemble from COO triplets; CSC is the format splu() wants for the solve
    A_coo = coo_matrix((all_data, (all_rows, all_cols)), shape=(n_total, n_total))
    A_csr = A_coo.tocsc()
    
    return A_csr, b

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse import coo_matrix
def Theodorsen_series(z,c0, a_coeffs):
    return c0 + z + sum(a_n / (z ** (n+1)) for n, a_n in enumerate(a_coeffs))

def derivative_theodorsen(z, a_coeffs):
    return 1 - sum((n+1) * a_n / (z ** (n+2)) for n, a_n in enumerate(a_coeffs))

def boundary_condition_psi_r1(mapped_z,u_infinity = 1):
    """Boundary condition at r = r1"""
    x = mapped_z.real
    y = mapped_z.imag
    return u_infinity*(y)


def create_derivative_operators(N_r, N_s, dr, ds):
    """Create first derivative operators for r and θ directions"""
    
    main_diag = np.zeros(N_r)
    lower_diag = np.full(N_r - 1, -1/(2*dr))
    upper_diag = np.full(N_r - 1, 1/(2*dr))
    
    d1r = diags([lower_diag, main_diag, upper_diag], [-1, 0, 1], 
                shape=(N_r, N_r), format='lil')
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
def initialise(N_r, N_s, r_max, s_max, angle_of_attack, a_coeffs, c0,t_TE):

    r = np.linspace(0,r_max,N_r,dtype=np.float64)
    dr = r[1]-r[0]
    s = np.linspace(0,s_max,N_s,endpoint=False,dtype=np.float64)
    ds = s[1] - s[0]

    rr,ss = np.meshgrid(r,s)
    rr_flat = rr.flatten()
    ss_flat = ss.flatten()
    d1r, d1s,d2r,d2s = create_derivative_operators(N_r, N_s, dr, ds)
    ddr = kron(eye(N_s), d1r) 
    dds = kron(d1s, eye(N_r))   
    ddr2 = kron(eye(N_s),d2r)
    dds2 = kron(d2s,eye(N_r))
    # drs = kron(d1s,d1r)
    # dr2s = kron(d1s,d2r)

    Laplace = ddr2 + dds2

    inner_radius = 1
    a_exp = 2*np.pi/s_max
    z_0 = 0
    #cut_angle = -np.pi/2   # or any desired angle in radians
    cut_angle = np.pi / N_s  # shifts grid by half-cell, keeping LE/TE midway between grid points
    z_comp = inner_radius*np.exp(a_exp*rr_flat + 1j*(a_exp*ss_flat + cut_angle)) + z_0
   # z_comp = inner_radius*np.exp(a_exp*rr_flat + 1j*a_exp*ss_flat)  + z_0
   # z_comp_streamfunction = inner_radius*np.exp(a_exp*rr_flat + 1j*a_exp*ss_flat) * np.exp(1j*angle_of_attack) + z_0
    z_comp_streamfunction = inner_radius*np.exp(a_exp*rr_flat + 1j*(a_exp*ss_flat + cut_angle)) * np.exp(1j*angle_of_attack) + z_0
    inner_boundary = np.arange(0, N_s * N_r, N_r, dtype=np.int64)
    # outer_boundary = np.arange(N_r - 1, N_s * N_r, N_r, dtype=np.int64)
    mapped_z = Theodorsen_series(z_comp, c0 = c0,a_coeffs = a_coeffs)
    airfoil_boundary = mapped_z[inner_boundary]
    x_coords = airfoil_boundary.real
    index_le = np.argmin(x_coords)
    index_te = np.argmax(x_coords)
    chord_length = abs(airfoil_boundary[index_te] - airfoil_boundary[index_le])
    print(chord_length)
    mapped_z = mapped_z/chord_length* np.exp(1j*angle_of_attack)
    #mapped_z = mapped_z/chord_length
    prejacobian = derivative_theodorsen(z_comp, a_coeffs=a_coeffs) * a_exp * z_comp / chord_length * np.exp(1j*angle_of_attack)
    
    #prejacobian = calculate_phi_prime(z_comp,k=k)*a_exp*z_comp/chord_length
    A = prejacobian.real
    B = prejacobian.imag
    # A_diag = diags(A, 0, format='csr')
    # B_diag = diags(B, 0, format='csr')
    detJ = A**2 + B**2
    jac_inv = diags(1.0/detJ, 0, format='csr')

    inner_boundary = np.arange(0, N_s * N_r, N_r, dtype=np.int64)
    # outer_boundary = np.arange(N_r - 1, N_s * N_r, N_r, dtype=np.int64)
    a1 = a_coeffs[0]
    L_with_jac = jac_inv @ Laplace
    if a1 == 0: 
        gamma = 0
    else: 
        w_TE  = np.exp(1j * t_TE)          # from WegmannFoil: f.t_TE
        W     = w_TE * np.exp(-1j*angle_of_attack)
        gamma = np.real(-2*np.pi*1j*(W - 1.0/W))
        # gamma = np.real(-2*np.pi*1j*((a1-z_0)*np.exp(-1j*angle_of_attack)-1/((a1-z_0)*np.exp(-1j*angle_of_attack))))

    #f = (z_comp - z_0 + 1/(z_comp-z_0)) - 1j*gamma/(2*np.pi) * np.log((z_comp-z_0))
    
    f = np.exp(-1j*0)*(z_comp_streamfunction - z_0 + np.exp(2*1j*0)/(z_comp_streamfunction-z_0)) - 1j*gamma/(2*np.pi) * np.log((z_comp_streamfunction-z_0)*np.exp(-1j*0))
    #psi = np.imag(f)
    #f_rotated = f * np.exp(1j*angle_of_attack)
    #f = (mapped_z + 1/(mapped_z)) - 1j*gamma/(2*np.pi) * np.log(mapped_z)
   
    psi = np.imag(f)
    #psi = np.imag(f)
    omega = -L_with_jac @ psi

    # outter_boundary_psi = boundary_condition_psi_r1(mapped_z, angle_of_attack=0)

    return detJ, dr, ds, mapped_z,ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega,A,B

def get_something(psi,omega,ddr,dds,Laplace,detJ,Re):

    dwdr = ddr @ omega
    dwds = dds @ omega
    dpsidr = ddr @ psi
    dpsids = dds @ psi
    rhs1 = -1/Re* Laplace@omega + (dpsids * dwdr - dpsidr * dwds)
    rhs2 = -Laplace@psi - detJ*omega
    # rhs3 = -omega - jac_inv@ddr2@psi
    return dwdr, dwds, dpsidr, dpsids, rhs1, rhs2

def first_derivative_operators(A_diag,B_diag,jac_inv,ddr,dds): 
    x_derivative = jac_inv@A_diag@ddr - jac_inv@B_diag@dds
    y_derivative = jac_inv@B_diag@ddr + jac_inv@A_diag@dds
    return x_derivative,y_derivative
def second_derivative_operators(A_diag, B_diag, jac_inv, ddr, dds, ddr2, dds2,drs):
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

def idx_psi_vec(i, j, N_r):
    return 2 * (j * N_r + i)

def idx_omega_vec(i, j, N_r, N_s):
    return 2 * (j * N_r + i) + 1

def assemble_newton_system_vectorized(psi, omega, dwdr, dwds, dpsidr, dpsids, detJ, 
                                      rhs1, rhs2, N_r, N_s, dr, ds, Re,B,A,angle_of_attack):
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
    
    # Build COO matrix and convert to CSR
    A_coo = coo_matrix((all_data, (all_rows, all_cols)), shape=(n_total, n_total))
    A_csr = A_coo.tocsc()
    
    return A_csr, b

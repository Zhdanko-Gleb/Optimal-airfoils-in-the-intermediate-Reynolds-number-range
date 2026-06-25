"""
Visualize a converged solution: streamfunction, velocity magnitude, surface
pressure difference (delta Cp), and vorticity. As a script, loads a saved
psi/omega solution and renders the 4-panel figure.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate
from setup_jouk import initialise, assemble_newton_system_vectorized, get_something
from forces_new import calculate_forces_mizumoto


def plot_everything(mapped_z, psi, omega, u_mag, p_surface, N_s, N_r, inner_boundary, path=None, Re=100):
    """Render the 2x2 diagnostic figure for one solution (streamfunction,
    velocity magnitude, upper/lower surface delta Cp, vorticity). Saves a PDF if
    `path` is given, otherwise shows interactively.
    """
    x = mapped_z[inner_boundary].real
    fig, ((ax2, ax4), (ax3, ax1)) = plt.subplots(2, 2, figsize=(12, 12))
    
    # Stream Function Plot
    levels = []
    base_levels = [1e-5,0.0001,0.0005,0.001,0.005,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.1,0.12,0.14]
    levels.extend([-level for level in base_levels[::-1]])
    levels.append(0)
    levels.extend(base_levels)

    surf1 = ax1.contour(mapped_z.real.reshape(N_s, N_r), 
                        mapped_z.imag.reshape(N_s, N_r), 
                        psi.reshape(N_s, N_r),
                        levels=levels,
                        cmap='brg',
                        linewidths=0.8,
                        extend='both',
                        alpha=0.8)
    # ax1.scatter(mapped_z[inner_boundary].real.reshape(N_s, N_r), 
    #                     mapped_z[ine].imag.reshape(N_s, N_r),color = 'black')
    airfoil_points = mapped_z[inner_boundary]
    ax1.plot(airfoil_points.real, airfoil_points.imag, 'k-', linewidth=2, label='Airfoil')
    ax1.set_title('Stream Function')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_xlim(-0.6, 1.2)
    ax1.set_ylim(-0.3, 0.3)
    ax1.set_aspect('equal')
    
    # Velocity Magnitude Plot
    surf2 = ax2.contourf(mapped_z.real.reshape(N_s, N_r), 
                         mapped_z.imag.reshape(N_s, N_r), 
                         u_mag.reshape(N_s, N_r),
                         levels=500,
                         cmap='jet', 
                         extend='both')
            
    ax2.set_title('Velocity Magnitude')
    ax2.set_xlim(-1,1.5)
    ax2.set_ylim(-0.7, 0.7)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_aspect('equal')
    
    # Pressure Distribution Plot (Modified with interpolation and difference)
    i_le = np.argmin(x)
    
    # Extract upper and lower surface pressures
    x_upper, p_upper = x[:i_le+1][::-1], p_surface[:i_le+1][::-1]
    x_lower, p_lower = x[i_le:], p_surface[i_le:]
    
    # Handle duplicate x values
    x_upper_unique, idx_upper = np.unique(x_upper, return_index=True)
    p_upper_unique = p_upper[idx_upper]
    x_lower_unique, idx_lower = np.unique(x_lower, return_index=True)
    p_lower_unique = p_lower[idx_lower]
    
    # Define common domain
    x_min = max(x_upper_unique.min(), x_lower_unique.min())
    x_max = min(x_upper_unique.max(), x_lower_unique.max())
    x_common = np.linspace(x_min, x_max, 200)
    
    # Interpolate both surfaces onto common domain
    interp_kind = 'cubic'
    
    try:
        f_upper = interpolate.interp1d(x_upper_unique, p_upper_unique, 
                                        kind=interp_kind, bounds_error=False, fill_value='extrapolate')
        f_lower = interpolate.interp1d(x_lower_unique, p_lower_unique, 
                                        kind=interp_kind, bounds_error=False, fill_value='extrapolate')
    except:
        f_upper = interpolate.interp1d(x_upper_unique, p_upper_unique, 
                                        kind='linear', bounds_error=False, fill_value='extrapolate')
        f_lower = interpolate.interp1d(x_lower_unique, p_lower_unique, 
                                        kind='linear', bounds_error=False, fill_value='extrapolate')
    
    # Calculate interpolated pressures and difference
    p_upper_interp = f_upper(x_common)
    p_lower_interp = f_lower(x_common)
    p_diff = -(p_lower_interp - p_upper_interp)
    p_diff = p_diff - p_diff[-1]
    
    # Plot pressure difference with fill
    ax3.plot(x_common, p_diff, 'k-', label='ΔCp = Lower - Upper', linewidth=2)
    ax3.fill_between(x_common, 0, p_diff, where=(p_diff > 0), 
                     alpha=0.3, color='green', label='Positive ΔCp')
    ax3.fill_between(x_common, 0, p_diff, where=(p_diff < 0), 
                     alpha=0.3, color='red', label='Negative ΔCp')
    ax3.set_xlabel('x/c')
    ax3.set_ylabel('ΔCp')
    ax3.set_title('Pressure Difference (Lower - Upper Surface)')
    ax3.axhline(y=0, color='gray', linestyle='-', alpha=0.5, linewidth=0.5)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    omega_data = omega.reshape(N_s, N_r)

    # Set limits to ±1% of maximum absolute value
    vort_max = np.abs(omega_data).max() * 0.1
    levels = np.linspace(-vort_max, vort_max, 100)

    surf4 = ax4.contourf(mapped_z.real.reshape(N_s, N_r), 
                        mapped_z.imag.reshape(N_s, N_r), 
                        omega_data,
                        levels=levels,
                        cmap='magma', 
                        extend='both')
                
    ax4.set_title('Vorticity')
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_xlim(-0.5, 0.8)
    ax4.set_ylim(-0.3, 0.3)
    ax4.set_aspect('equal')

    # Optional: Add colorbar
    #plt.colorbar(surf4, ax=ax4, label='Vorticity')
    
    if path:
        plt.savefig(f'{path}/pictures_{N_r}_{N_s}_{Re}.pdf', dpi=600)
    else: 
        plt.show()

r_max = 3.0
s_max = 3.29
N_r = 450
N_s = 600
Re = 2500
Re_looking = 3000


shift_x = 0
# shift_y = 0
A =  0.020000
shift_y = np.sqrt(A/(2-A))
k = np.sqrt(1-shift_y**2) - 1e-7
# shift_y = 0.3
# shift_x = -0.1
# k = 0.85
angle_of_attack = -0.113446 
Re = 3000
detJ, dr, ds, mapped_z,ddr, dds, Laplace, jac_inv, inner_boundary, psi, omega,A,B = initialise(
            N_r, N_s, Re, r_max, s_max, shift_x, shift_y, k, angle_of_attack)
# Example: load and plot a saved solution. EDIT these absolute np.load paths to
# your own Results_* folder before running.
psi = np.load(f'/Results_3000_450_600_0.9949365763261822_-0.113446_3.0/Re_3000/psi_solution_450_600_0_0.10050378152592121_0.9949365763261822_3000.npy')
omega = np.load(f'Results_3000_450_600_0.9949365763261822_-0.113446_3.0/Re_3000/omega_solution_450_600_0_0.10050378152592121_0.9949365763261822_3000.npy')
dpsidr = ddr @ psi
dpsids = dds @ psi
u_mag_squared = (dpsidr**2 + dpsids**2) / detJ  # Element-wise operations
u_mag = np.sqrt(u_mag_squared) 
c_d, c_l, p_surface,C_Dp,C_Lp,C_Df,C_Lf = calculate_forces_mizumoto(omega, ddr, dds, A, B, inner_boundary, N_r, N_s, Re, dr, ds)

plot_everything(mapped_z=mapped_z, psi=psi, omega=omega, u_mag=u_mag, p_surface=p_surface, N_s=N_s, N_r=N_r, inner_boundary = inner_boundary, path=None, Re=Re)


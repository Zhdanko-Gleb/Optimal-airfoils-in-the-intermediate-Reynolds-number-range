"""
Interactive CST airfoil explorer: the same Bernstein shape-function
parametrisation as parametrisation.py, wrapped in a Matplotlib slider GUI for
tuning coefficients by hand.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.special import comb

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

def generate_airfoil(coeffs_upper, coeffs_lower, n_points=300, z_te=0):
    """
    Generate full airfoil coordinates with separate upper and lower surfaces
    
    Parameters:
    coeffs_upper: coefficients a0-a8 for upper surface
    coeffs_lower: coefficients a0-a8 for lower surface
    n_points: number of points for each surface
    z_te: trailing-edge thickness (same magnitude, opposite sign)
    
    Returns:
    x_upper, y_upper, x_lower, y_lower: coordinates
    """
    # Generate x-coordinates (from LE to TE)
    x = np.linspace(0, 1, n_points)
    
    # Upper surface (positive z_te)
    z_upper = cst_surface(x, coeffs_upper, z_te)
    
    # Lower surface (negative z_te to close the TE)
    z_lower = cst_surface(x, coeffs_lower, z_te)
    
    return x, z_upper, x, z_lower

def save_coefficients(coeffs_upper, coeffs_lower, filename='coeffs_airfoil.txt'):
    """
    Save coefficients to a text file
    
    Parameters:
    coeffs_upper: list of upper surface coefficients
    coeffs_lower: list of lower surface coefficients
    filename: output filename
    """
    with open(filename, 'w') as f:
        f.write(f"coeffs_upper = {coeffs_upper}\n")
        f.write(f"coeffs_lower = {coeffs_lower}\n")
    
    print(f"Coefficients saved to {filename}")

# Update function for interactive plot
def update_plot(val=None):
    """Update the airfoil plot when sliders change"""
    # Get upper surface coefficients (a0 to a8)
    coeffs_upper = [slider.val for slider in sliders_upper]
    
    # Get lower surface coefficients (a0 to a8)
    coeffs_lower = [slider.val for slider in sliders_lower]
    
    # Get trailing edge thickness
    z_te = slider_te.val
    
    # Generate airfoil coordinates
    x_upper, y_upper, x_lower, y_lower = generate_airfoil(
        coeffs_upper, coeffs_lower, n_points=300, z_te=z_te
    )
    
    # Store current coefficients for saving
    current_coeffs = (coeffs_upper.copy(), coeffs_lower.copy())
    save_button.current_coeffs = current_coeffs
    
    # Clear and replot
    ax_plot.clear()
    
    # Plot upper surface
    ax_plot.plot(x_upper, y_upper, 'b-', linewidth=2, label='Upper surface')
    
    # Plot lower surface
    ax_plot.plot(x_lower, y_lower, 'r-', linewidth=2, label='Lower surface')
    
    # Fill the airfoil shape
    ax_plot.fill_between(x_upper, y_upper, y_lower, alpha=0.3, color='gray')
    
    # Plot chord line
    ax_plot.plot([0, 1], [0, 0], 'k--', alpha=0.5, linewidth=1, label='Chord line')
    
    # Calculate and display airfoil characteristics
    # Thickness = y_upper - y_lower
    thickness = y_upper - y_lower
    max_thickness = np.max(thickness)
    max_thickness_idx = np.argmax(thickness)
    max_thickness_pos = x_upper[max_thickness_idx]
    
    # Camber = (y_upper + y_lower) / 2
    camber = (y_upper + y_lower) / 2
    max_camber = np.max(camber)
    max_camber_idx = np.argmax(camber)
    max_camber_pos = x_upper[max_camber_idx]
    
    # Check TE gap
    te_gap = y_upper[-1] - y_lower[-1]
    
    # Format plot with fixed limits
    ax_plot.set_xlim(-0.1, 1.1)
    ax_plot.set_ylim(-0.3, 0.3)
    ax_plot.set_aspect('equal')
    ax_plot.grid(True, alpha=0.3)
    ax_plot.set_xlabel('x/c', fontsize=10)
    ax_plot.set_ylabel('z/c', fontsize=10)
    ax_plot.set_title(f'CST Airfoil - Max Thickness: {max_thickness*100:.2f}%c at x/c={max_thickness_pos:.3f}\n'
                      f'Max Camber: {max_camber*100:.2f}%c at x/c={max_camber_pos:.3f} | TE Gap: {te_gap:.6f}', 
                      fontsize=10)
    ax_plot.legend(loc='upper right', fontsize=9)
    
    fig.canvas.draw_idle()

def save_callback(event):
    """Callback function for save button"""
    if hasattr(save_button, 'current_coeffs'):
        coeffs_upper, coeffs_lower = save_button.current_coeffs
        # Round coefficients to 3 decimal places for cleaner output
        coeffs_upper_rounded = [round(c, 3) for c in coeffs_upper]
        coeffs_lower_rounded = [round(c, 3) for c in coeffs_lower]
        save_coefficients(coeffs_upper_rounded, coeffs_lower_rounded, 'coeffs_airfoil.txt')
    else:
        print("No coefficients available to save")

# Create figure
fig = plt.figure(figsize=(16, 9))

# Main plot
ax_plot = plt.axes([0.08, 0.45, 0.6, 0.5])

# Number of coefficients (9 coefficients a0 to a8)
n_coeffs = 9

# Coefficient bounds for realistic airfoils
coeff_bounds = [
    (-1, 1),   # a0 - leading edge
    (-1, 1), # a1
    (-1, 1),   # a2
    (-1, 1), # a3
    (-1, 1), # a4
    (-1, 1),   # a5
    (-1, 1), # a6
    (-1, 1), # a7
    (-1, 1), # a8
]

# Default values for a NACA 2412-like airfoil (cambered)
default_upper = [0.12, 0.08, 0.02, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0]
default_lower = [0.08, -0.05, -0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0]

# Create sliders for upper and lower surfaces
sliders_upper = []
sliders_lower = []

# Slider dimensions
slider_height = 0.022
slider_width = 0.35
slider_spacing = 0.03

# Position sliders in the bottom area
upper_start_x = 0.08
lower_start_x = 0.55
start_y = 0.38

# Add labels
fig.text(0.23, 0.41, 'UPPER SURFACE COEFFICIENTS (a0 to a8)', fontsize=10, fontweight='bold', ha='center', color='blue')
fig.text(0.70, 0.41, 'LOWER SURFACE COEFFICIENTS (a0 to a8)', fontsize=10, fontweight='bold', ha='center', color='red')

# Create sliders for each coefficient
for i in range(n_coeffs):
    # Upper surface slider
    ax_slider_u = plt.axes([upper_start_x, start_y - i*slider_spacing, slider_width, slider_height])
    slider_u = Slider(ax_slider_u, f'a{i}', coeff_bounds[i][0], coeff_bounds[i][1], 
                      valinit=default_upper[i], valfmt='%.3f')
    slider_u.on_changed(update_plot)
    sliders_upper.append(slider_u)
    
    # Lower surface slider
    ax_slider_l = plt.axes([lower_start_x, start_y - i*slider_spacing, slider_width, slider_height])
    slider_l = Slider(ax_slider_l, f'a{i}', coeff_bounds[i][0], coeff_bounds[i][1], 
                      valinit=default_lower[i], valfmt='%.3f')
    slider_l.on_changed(update_plot)
    sliders_lower.append(slider_l)

# Trailing edge thickness slider (single common parameter)
te_slider_y = start_y - n_coeffs*slider_spacing - 0.05

ax_te = plt.axes([0.08, te_slider_y, 0.82, slider_height])
slider_te = Slider(ax_te, 'Trailing Edge Thickness (z_te): +z_te to upper, -z_te to lower', 
                    -0.03, 0.03, valinit=0.0, valfmt='%.4f')
slider_te.on_changed(update_plot)

# Save button (instead of Reset and Random)
save_ax = plt.axes([0.35, te_slider_y - 0.07, 0.3, 0.05])
save_button = Button(save_ax, 'Save Coefficients to TXT File')
save_button.on_clicked(save_callback)

# Add note about save location
fig.text(0.35, te_slider_y - 0.13, 'Coefficients will be saved to: coeffs_airfoil.txt', 
         fontsize=8, color='gray', ha='center')

# Initial plot
update_plot()

plt.tight_layout()
plt.show()
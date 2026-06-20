import numpy as np
import matplotlib.pyplot as plt
from setup_jouk import initialise

# =====================================================================
# Data
# =====================================================================
epsilons = [1e-7, 1e-4, 1e-2, 5e-2]

data = {
    10:   dict(A=0.074615, aoa=0.516550,
               cl=[1.3362167989493496, 1.336018450544947,
                   1.3163966027588918, 1.237758640363153],
               cd=[1.9069990311671376, 1.9070554159773374,
                   1.912752072583736, 1.9379119073777975]),
    100:  dict(A=0.090455, aoa=0.289566,
               cl=[1.1301725495572266, 1.1299222185634965,
                   1.1051423783072483, 1.005734355668073],
               cd=[0.5187537935166284, 0.5187729902894136,
                   0.5207804081056702, 0.5309107190242865]),
    1000: dict(A=0.082000, aoa=0.149333,
               cl=[0.7849892119627793, 0.7846367308372847,
                   0.7503232986258638, 0.6225204156329479],
               cd=[0.13221276007363447, 0.1322173598466094,
                   0.13279989646242568, 0.13735598622181602]),
}

# Grid / map parameters (same as in your runs)
N_r, N_s = 100, 100
r_max, s_max = 3.2, 3.29
shift_x = 0

colors = {10: 'tab:blue', 100: 'tab:orange', 1000: 'tab:green'}

# =====================================================================
# Figure: 3 profiles on left, 2 summary plots on right
#   - Left column: airfoil profiles for each epsilon (3 rows, one per Re)
#   - Right column top: CL differences vs epsilon (log-log)
#   - Right column bottom: CD differences vs epsilon (log-log)
# =====================================================================
fig = plt.figure(figsize=(16, 12))

# Create a grid: 3 rows, 2 columns
# Left column: 3 profile plots (one per Re)
# Right column: 2 plots stacked (CL and CD summary)

# Left column - profiles
for row, (Re, d) in enumerate(data.items()):
    ax = plt.subplot(3, 2, 2*row + 1)  # positions: 1, 3, 5
    shift_y = np.sqrt(d['A'] / (2 - d['A']))
    
    # Plot airfoil profiles
    for eps in epsilons:
        k = np.sqrt(1 - shift_y**2) - eps
        res = initialise(N_r, N_s, Re, r_max, s_max, shift_x, shift_y,
                         k=k, angle_of_attack=-d['aoa'])
        mapped_z = res[3]
        inner_boundary = res[8]
        profile = mapped_z[inner_boundary]
        x = np.append(profile.real, profile.real[0])   # close the curve
        y = np.append(profile.imag, profile.imag[0])
        ax.plot(x, y, label=fr'$\epsilon = {eps:g}$')
    
    ax.set_title(fr'Profiles, $Re = {Re}$  '
                 fr'($A = {d["A"]:.3f}$, $\alpha = {np.degrees(d["aoa"]):.1f}^\circ$)')
    ax.set_xlabel('x/c')
    ax.set_ylabel('y/c')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)

# Right column top - CL differences (log-log)
axL = plt.subplot(3, 2, 2)  # position 2
eps_diff = np.array(epsilons[1:])   # [1e-4, 1e-2, 5e-2]

for Re, d in data.items():
    cl = np.array(d['cl'])
    axL.loglog(eps_diff, cl[0] - cl[1:], 'o-', color=colors[Re], label=fr'$Re = {Re}$')

ref = eps_diff**2 * (0.10 / 0.05**2)   # eps^2 line anchored near the data
axL.loglog(eps_diff, ref, 'k--', lw=1, label=r'$\propto \epsilon^2$')
axL.set_xlabel(r'$\epsilon$')
axL.set_ylabel(r'$C_l(\epsilon \to 0) - C_l(\epsilon)$')
axL.set_title(r'Lift coefficient difference')
axL.grid(True, which='both', ls='--', alpha=0.4)
axL.legend(loc='best')

# Right column bottom - CD differences (log-log)
axD = plt.subplot(3, 2, 4)  # position 4

for Re, d in data.items():
    cd = np.array(d['cd'])
    axD.loglog(eps_diff, cd[1:] - cd[0], 's-', color=colors[Re], label=fr'$Re = {Re}$')

axD.loglog(eps_diff, ref, 'k--', lw=1, label=r'$\propto \epsilon^2$')
axD.set_xlabel(r'$\epsilon$')
axD.set_ylabel(r'$C_d(\epsilon) - C_d(\epsilon \to 0)$')
axD.set_title(r'Drag coefficient difference')
axD.grid(True, which='both', ls='--', alpha=0.4)
axD.legend(loc='best')

# Position 6 is empty (bottom right corner)
# Hide the empty subplot
ax_empty = plt.subplot(3, 2, 6)
ax_empty.axis('off')

plt.tight_layout()
#plt.savefig('thickness_study_profiles_and_summary.png', dpi=200, bbox_inches='tight')
plt.show()
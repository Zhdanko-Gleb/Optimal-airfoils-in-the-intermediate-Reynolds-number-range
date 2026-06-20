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
# Figure 1: per-Re panels
#   left : airfoil profiles for each epsilon
#   right: differences from the zero-thickness reference (eps = 1e-7)
#          Delta_Cl = Cl(1e-7) - Cl(eps)   (lift loss,   positive)
#          Delta_Cd = Cd(eps) - Cd(1e-7)   (drag penalty, positive)
# =====================================================================
fig, axes = plt.subplots(3, 2, figsize=(14, 16))

for row, (Re, d) in enumerate(data.items()):
    ax1, ax2 = axes[row]
    shift_y = np.sqrt(d['A'] / (2 - d['A']))

    # ---- left panel: airfoil profiles ----
    for eps in epsilons:
        k = np.sqrt(1 - shift_y**2) - eps
        res = initialise(N_r, N_s, Re, r_max, s_max, shift_x, shift_y,
                         k=k, angle_of_attack=-d['aoa'])
        mapped_z = res[3]
        inner_boundary = res[8]
        profile = mapped_z[inner_boundary]
        x = np.append(profile.real, profile.real[0])   # close the curve
        y = np.append(profile.imag, profile.imag[0])
        ax1.plot(x, y, label=fr'$\epsilon = {eps:g}$')

    ax1.set_title(fr'Profiles, $Re = {Re}$  '
                  fr'($A = {d["A"]:.3f}$, $\alpha = {np.degrees(d["aoa"]):.1f}^\circ$)')
    ax1.set_xlabel('x/c')
    ax1.set_ylabel('y/c')
    ax1.set_aspect('equal', adjustable='box')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ---- right panel: coefficient differences vs epsilon ----
    cl = np.array(d['cl'])
    cd = np.array(d['cd'])
    dcl = cl[0] - cl          # zero at the reference point by construction
    dcd = cd - cd[0]

    ax2.semilogx(epsilons, dcl, 'b-o',
                 label=r'$C_l(\epsilon\!\to\!0) - C_l(\epsilon)$')
    ax2.semilogx(epsilons, dcd, 'r-s',
                 label=r'$C_d(\epsilon) - C_d(\epsilon\!\to\!0)$')
    ax2.axhline(0, color='k', lw=0.5)

    ax2.set_title(fr'Deviation from thin limit, $Re = {Re}$')
    ax2.set_xlabel(r'$\epsilon$')
    ax2.set_ylabel('difference')
    ax2.set_ylim(-0.01, 0.15)            # same scale on all rows
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, which='both', ls='--', alpha=0.4)

plt.tight_layout()
plt.savefig('thickness_study_all_Re.png', dpi=200, bbox_inches='tight')
plt.show()

# =====================================================================
# Figure 2: summary — same differences, all Re together, log-log,
#   with eps^2 reference. The eps = 1e-7 point (Delta = 0) is excluded.
# =====================================================================
eps_diff = np.array(epsilons[1:])   # [1e-4, 1e-2, 5e-2]

fig2, (axL, axD) = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

for Re, d in data.items():
    cl = np.array(d['cl'])
    cd = np.array(d['cd'])
    axL.loglog(eps_diff, cl[0] - cl[1:], 'o-', color=colors[Re], label=fr'$Re = {Re}$')
    axD.loglog(eps_diff, cd[1:] - cd[0], 's-', color=colors[Re], label=fr'$Re = {Re}$')

ref = eps_diff**2 * (0.10 / 0.05**2)   # eps^2 line anchored near the data
for ax in (axL, axD):
    ax.loglog(eps_diff, ref, 'k--', lw=1, label=r'$\propto \epsilon^2$')
    ax.set_xlabel(r'$\epsilon$')
    ax.grid(True, which='both', ls='--', alpha=0.4)
    ax.legend()

axL.set_ylabel('difference')
axL.set_title(r'$C_l(\epsilon \to 0) - C_l(\epsilon)$')
axD.set_title(r'$C_d(\epsilon) - C_d(\epsilon \to 0)$')

plt.tight_layout()
plt.savefig('thickness_differences_loglog.png', dpi=200, bbox_inches='tight')
plt.show()
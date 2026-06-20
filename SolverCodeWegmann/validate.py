"""Validation of wegmann_foil.py against analytically known maps."""
import numpy as np
from wegmann_foil import WegmannFoil
import matplotlib.pyplot as plt

def naca4(code, npts=121):
    """NACA 4-digit, cosine spacing, Selig order (TE->upper->LE->lower->TE)."""
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    tt = int(code[2:]) / 100.0
    beta = np.linspace(0, np.pi, npts)
    x = 0.5 * (1 + np.cos(beta))           # 1 -> 0
    yt = 5*tt*(0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3
               - 0.1036*x**4)              # closed TE coefficient
    yc = np.where(x < p, m/p**2*(2*p*x - x**2) if p > 0 else 0.0,
                  m/(1-p)**2*((1-2*p) + 2*p*x - x**2) if p > 0 else 0.0)
    dyc = np.where(x < p, 2*m/p**2*(p - x) if p > 0 else 0.0,
                   2*m/(1-p)**2*(p - x) if p > 0 else 0.0)
    th = np.arctan(dyc)
    xu, yu = x - yt*np.sin(th), yc + yt*np.cos(th)
    xl, yl = x + yt*np.sin(th), yc - yt*np.cos(th)
    X = np.r_[xu, xl[::-1][1:]]
    Y = np.r_[yu, yl[::-1][1:]]
    return np.column_stack([X, Y])

def joukowsky_airfoil(c, npts=401):
    """Exact Joukowsky airfoil from circle center c, radius R=|1-c| through 1.
    Returned in Selig-like order. Exact exterior map known: zeta = c + R w."""
    R = abs(1 - c)
    bTE = np.angle(1 - c)                   # zeta(beta)=c+R e^{i beta}; TE at bTE
    beta = bTE + np.linspace(0, 2*np.pi, npts, endpoint=False)
    zeta = c + R*np.exp(1j*beta)            # CCW from TE -> upper first
    z = zeta + 1/zeta
    # Selig order is TE -> upper -> LE -> lower; CCW from TE goes upper? check sign
    return np.column_stack([z.real, z.imag]), R, bTE


def plot_airfoil_comparison(airfoil_points, wegmann_obj, title="Airfoil Comparison", show_center=True, show_te_le=True):
    """
    Plot original airfoil and its mapped near-circle side by side.
    
    Parameters:
    -----------
    airfoil_points : ndarray
        Original airfoil points (Nx2)
    wegmann_obj : WegmannFoil
        The WegmannFoil object containing the mapping
    title : str
        Main title for the figure
    show_center : bool
        Whether to mark the center of the near-circle
    show_te_le : bool
        Whether to mark trailing and leading edges
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Original airfoil
    ax1.plot(airfoil_points[:, 0], airfoil_points[:, 1], 'b-', linewidth=1.5, label='Original')
    ax1.fill(airfoil_points[:, 0], airfoil_points[:, 1], alpha=0.3, color='blue')
    
    if show_te_le and len(airfoil_points) > 0:
        ax1.plot(airfoil_points[0, 0], airfoil_points[0, 1], 'ro', markersize=6, label='Trailing Edge')
        ax1.plot(airfoil_points[len(airfoil_points)//2, 0], 
                airfoil_points[len(airfoil_points)//2, 1], 'go', markersize=6, label='Leading Edge')
    
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title(f'{title}\nOriginal Airfoil')
    ax1.legend()
    
    # Mapped near-circle
    theta = np.linspace(0, 2*np.pi, 500)
    w_circle = np.exp(1j*theta)
    zeta_mapped = wegmann_obj.zeta_of_w(w_circle)
    
    ax2.plot(zeta_mapped.real, zeta_mapped.imag, 'r-', linewidth=1.5)
    
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('Re(zeta)')
    ax2.set_ylabel('Im(zeta)')
    ax2.set_title('Mapped Near-Circle in ζ-plane')
    ax2.legend()
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

print("="*70)
print("TEST 1: exact Joukowsky airfoil (cusped TE), kt_exponent=2")
print("="*70)
c = -0.08 + 0.06j
pts, R, bTE = joukowsky_airfoil(c)
f = WegmannFoil(pts, nPoints=256, kt_exponent=2.0, verbose=True)
plot_airfoil_comparison(pts, f, title="TEST 1: Joukowsky Airfoil")
# capacity check: original-frame capacity = (2/n)*m/|s| must equal R
cap = (2.0/f.n)*f.m/abs(f._affine_s)
print("capacity: computed %.10f  exact %.10f  rel.err %.2e"
      % (cap, R, abs(cap-R)/R))
# TE preimage angle: t_TE = bTE + arg(s)  (mod 2pi)
t_exact = (bTE + np.angle(f._affine_s)) % (2*np.pi)
t_have = f.t_TE % (2*np.pi)
err = min(abs(t_have-t_exact), 2*np.pi-abs(t_have-t_exact))
print("TE preimage angle: computed %.8f  exact %.8f  err %.2e"
      % (t_have, t_exact, err))
# boundary distance check: map fine circle, measure distance to exact airfoil
t_f = np.linspace(0, 2*np.pi, 4096, endpoint=False)
zb = f.to_original(f.z_of_w(np.exp(1j*t_f)))
beta_f = np.linspace(0, 2*np.pi, 8192, endpoint=False)
zex = (c + R*np.exp(1j*beta_f)); zex = zex + 1/zex
d = np.array([np.min(np.abs(zex - p)) for p in zb[::32]])
print("max boundary deviation from exact airfoil: %.2e (chord ~ 4)" % d.max())

print()
print("="*70)
print("TEST 2: NACA 0012, auto Karman-Trefftz exponent")
print("="*70)
f2 = WegmannFoil(naca4("0012"), nPoints=256, kt_exponent=None, verbose=True)
plot_airfoil_comparison(naca4("0012"), f2, title="TEST 2: Naca")
print("chord/4 = %.5f  vs capacity m_z = %.5f (flat-plate limit equal)"
      % (f2.chord/4, abs(f2.m1_z)))
print("symmetric foil: eta_t should be ~0:  %.3e rad" % f2.eta_t)

print()
print("="*70)
print("TEST 3: NACA 0012 with plain Joukowsky (n=2), corner left on near-circle")
print("="*70)
f3 = WegmannFoil(naca4("0012"), nPoints=256, kt_exponent=2.0, verbose=True)
plot_airfoil_comparison(naca4("0012"), f3, title="TEST 3: Naca")
print()
print("="*70)
print("TEST 4: heavily cambered NACA 9412 (stress test; check star-shapedness)")
print("="*70)
f4 = WegmannFoil(naca4("9412"), nPoints=256, kt_exponent=None, verbose=True)
plot_airfoil_comparison(naca4("9412"), f4, title="TEST 4: Naca")
print("zero-lift angle alpha_L0 = eta_t = %.3f deg  (thin-airfoil theory for NACA 9412: ~ -9.3 deg)" % np.degrees(f4.eta_t))

print()
print("="*70)
print("TEST 5: quadratic convergence record (Joukowsky foil rerun, tol 1e-13)")
print("="*70)
f5 = WegmannFoil(pts, nPoints=512, kt_exponent=2.0, tol=1e-13, verbose=True)
plot_airfoil_comparison(pts, f5, title="TEST 5: Naca")
print()
print("="*70)
print("TEST 6: smooth NON-star-shaped curve with exactly known exterior map")
print("        G(w) = w - 0.35/(w-0.5) - 0.24   (Theodorsen inapplicable)")
print("="*70)
def G6(w): return w - 0.35/(w - 0.5) - 0.24
s6 = np.linspace(0, 2*np.pi, 400, endpoint=False)
c6 = G6(np.exp(1j*s6))
ang6 = np.unwrap(np.angle(c6))
print("curve star-shaped wrt origin:", bool(np.all(np.diff(ang6) > 0)))
f6 = WegmannFoil.from_near_circle(c6, nPoints=512, verbose=True)
plot_airfoil_comparison(c6, f6, title="TEST 6: Naca")
print("capacity: computed %.10f  exact 1.0  err %.2e" % (f6.m, abs(f6.m-1)))
for r in (1.05, 1.3):
    wt = r*np.exp(1j*np.linspace(0, 2*np.pi, 733))
    print("max |g(w) - G_exact(w)| on |w|=%.2f :  %.2e"
          % (r, np.max(np.abs(f6.zeta_of_w(wt) - G6(wt)))))

print()
print("="*70)
print("TEST 7: near-cusped non-star-shaped curve (stress: graceful degradation)")
print("="*70)
import warnings as _w
b7 = np.array([ 0.46743615-0.15440082j, -0.08874332-0.08889317j,
                0.03402937+0.07350964j, -0.00295666-0.02641342j])
def G7(w): return w + sum(b7[k]/w**(k+1) for k in range(4))
s7 = np.linspace(0, 2*np.pi, 600, endpoint=False)
with _w.catch_warnings(record=True) as wlist:
    _w.simplefilter("always")
    f7 = WegmannFoil.from_near_circle(G7(np.exp(1j*s7)), nPoints=512,
                                      verbose=False)
    plot_airfoil_comparison(G7(np.exp(1j*s7)), f7, title="TEST 7: Naca")
print("warnings raised:", [str(x.message)[:60] for x in wlist])
print("capacity err: %.3f   reported analyticity residual: %.2e"
      % (abs(f7.m-1.0), f7.analyticity_residual))
wt = 1.15*np.exp(1j*np.linspace(0, 2*np.pi, 733))
print("map err on |w|=1.15: %.3f  (curve has a near-cusp, min|G'|=0.07;"
      % np.max(np.abs(f7.zeta_of_w(wt) - G7(wt))))
print("the solver must warn and report the residual honestly, not crash)")
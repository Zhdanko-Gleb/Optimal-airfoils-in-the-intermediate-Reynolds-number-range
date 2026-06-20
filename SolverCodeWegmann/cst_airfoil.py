"""
cst_airfoil.py -- CST airfoil geometry in CAMBER / HALF-THICKNESS form.

Why camber/thickness instead of (upper, lower) coefficients
-----------------------------------------------------------
With a shared class function C(x) = x^N1 (1-x)^N2 and equal Bernstein
degree on both surfaces, the vertical thickness is

    t(x) = z_u(x) - z_l(x) = 2 C(x) * sum_i d_i B_{i,n}(x) + x * dz_TE

Bernstein polynomials are non-negative and form a partition of unity on
[0, 1], therefore

    d_i >= d_min > 0  for all i   =>   t(x) >= 2 C(x) d_min > 0 on (0,1)

i.e. NO surface crossing, guaranteed by a pure BOX constraint -- exactly
what CMA-ES / BO handle natively.  (The condition is sufficient, not
necessary -- mildly conservative, which is what you want for an
optimizer that "likes to find bugs".)

Genome convention used by the optimizer:

    x = [ c_0 ... c_{n_c-1} | d_0 ... d_{n_d-1} ]

    z_u = C(x) * (S_c(x) + S_d(x)) + x * z_te / 2
    z_l = C(x) * (S_c(x) - S_d(x)) - x * z_te / 2

so S_c is the camber shape and S_d the half-thickness shape.

Conversion to/from the classical (upper, lower) CST coefficients:

    a_u = c + d,   a_l = c - d      (element-wise, equal degree)

NOTE on z_te: the Wegmann/Karman-Trefftz conformal map needs a CLOSED
Jordan curve, so keep z_te = 0 for that pipeline (default).
"""

import numpy as np
from scipy.special import comb


# ----------------------------------------------------------------------
# basis
# ----------------------------------------------------------------------
def bernstein_matrix(x, n):
    """(len(x), n+1) matrix of Bernstein polynomials B_{i,n}(x)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    i = np.arange(n + 1)
    return (comb(n, i)[None, :]
            * x[:, None] ** i[None, :]
            * (1.0 - x[:, None]) ** (n - i)[None, :])


def class_function(x, N1=0.5, N2=1.0):
    """C(x) = x^N1 (1-x)^N2.  N1=0.5 round LE; N1=1.0 sharp (wedge) LE."""
    return x ** N1 * (1.0 - x) ** N2


def cosine_x(n_points):
    """Cosine-clustered abscissa 0..1 (resolves the sqrt(x) LE)."""
    beta = np.linspace(0.0, np.pi, n_points)
    return 0.5 * (1.0 - np.cos(beta))


def split_genome(xvec, n_c, n_d):
    """Genome vector -> (c, d)."""
    xvec = np.asarray(xvec, dtype=float)
    return xvec[:n_c], xvec[n_c:n_c + n_d]


def from_upper_lower(a_upper, a_lower):
    """(a_u, a_l) -> (c, d).  Requires equal length."""
    a_u, a_l = np.asarray(a_upper, float), np.asarray(a_lower, float)
    return 0.5 * (a_u + a_l), 0.5 * (a_u - a_l)


def to_upper_lower(c, d):
    """(c, d) -> (a_u, a_l)."""
    c, d = np.asarray(c, float), np.asarray(d, float)
    return c + d, c - d


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------
def cst_surfaces(c, d, z_te=0.0, n_points=500, N1=0.5, N2=1.0):
    """Return x (LE->TE, cosine spaced), z_upper, z_lower."""
    c, d = np.asarray(c, float), np.asarray(d, float)
    x = cosine_x(n_points)
    C = class_function(x, N1, N2)
    Sc = bernstein_matrix(x, len(c) - 1) @ c
    Sd = bernstein_matrix(x, len(d) - 1) @ d
    zu = C * (Sc + Sd) + x * (0.5 * z_te)
    zl = C * (Sc - Sd) - x * (0.5 * z_te)
    return x, zu, zl


def cst_coordinates(c, d, z_te=0.0, n_points=500, N1=0.5, N2=1.0):
    """
    Selig-ordered coordinates: TE -> upper -> LE -> lower -> TE,
    identical convention (incl. repeated TE point for z_te = 0) to the
    NACA-style generate_airfoil() in run_map.py, so it drops straight
    into WegmannFoil.
    """
    x, zu, zl = cst_surfaces(c, d, z_te, n_points, N1, N2)
    X = np.r_[x[::-1], x[1:]]      # skip duplicated LE point
    Y = np.r_[zu[::-1], zl[1:]]
    return np.column_stack([X, Y])


def geometry_descriptors(c, d, z_te=0.0, n_points=801, N1=0.5, N2=1.0):
    """Scalar descriptors used for logging / tagging solver CSV rows."""
    x, zu, zl = cst_surfaces(c, d, z_te, n_points, N1, N2)
    t = zu - zl
    yc = 0.5 * (zu + zl)
    it = int(np.argmax(t))
    ic = int(np.argmax(np.abs(yc)))
    return dict(t_max=float(t[it]), x_t_max=float(x[it]),
                camber_max=float(yc[ic]), x_camber_max=float(x[ic]),
                t_min_interior=float(t[1:-1].min()))


# ----------------------------------------------------------------------
# feasibility
# ----------------------------------------------------------------------
def cst_violation(c, d, d_min=1.0e-3, t_cap=0.25, camber_cap=0.25,
                  z_te=0.0, n_check=601, N1=0.5, N2=1.0):
    """
    Scalar constraint violation, 0.0 == feasible.

    1) d_i >= d_min        -- exact no-crossing guarantee (box; should
                              never fire when CMA-ES bounds are active,
                              kept as a belt-and-braces safety net)
    2) numerical t(x) >= 0 -- redundant given (1), sampled safety net
    3) t_max <= t_cap, |camber| <= camber_cap -- keeps CMA-ES out of
       regions where the near-circle stops being Wegmann-friendly
    """
    c, d = np.asarray(c, float), np.asarray(d, float)
    v = float(np.maximum(d_min - d, 0.0).sum())

    x, zu, zl = cst_surfaces(c, d, z_te, n_check, N1, N2)
    t = zu - zl
    v += float(max(0.0, -t.min()))
    v += float(max(0.0, t.max() - t_cap))
    v += float(max(0.0, np.abs(0.5 * (zu + zl)).max() - camber_cap))
    return v


# ----------------------------------------------------------------------
# initial guess: least-squares CST fit of an existing airfoil
# ----------------------------------------------------------------------
def fit_cst_from_coordinates(coords, n_c=6, n_d=6, z_te=0.0,
                             N1=0.5, N2=1.0, n_fit=300):
    """
    Joint linear least-squares fit of (c, d) to Selig-ordered coords
    (TE -> upper -> LE -> lower -> TE).  No division by C(x) anywhere,
    so the LE/TE zeros of the class function cause no trouble.
    Returns (c, d, rms_error).
    """
    coords = np.asarray(coords, dtype=float)
    i_le = int(np.argmin(coords[:, 0]))
    up = coords[:i_le + 1][::-1]          # LE -> TE, x ascending
    lo = coords[i_le:]                    # LE -> TE, x ascending

    xg = cosine_x(n_fit)[1:-1]            # strictly interior
    zu = np.interp(xg, up[:, 0], up[:, 1]) - xg * (0.5 * z_te)
    zl = np.interp(xg, lo[:, 0], lo[:, 1]) + xg * (0.5 * z_te)

    C = class_function(xg, N1, N2)[:, None]
    Bc = C * bernstein_matrix(xg, n_c - 1)
    Bd = C * bernstein_matrix(xg, n_d - 1)
    A = np.vstack([np.hstack([Bc,  Bd]),
                   np.hstack([Bc, -Bd])])
    b = np.r_[zu, zl]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    rms = float(np.sqrt(np.mean((A @ sol - b) ** 2)))
    return sol[:n_c], sol[n_c:], rms
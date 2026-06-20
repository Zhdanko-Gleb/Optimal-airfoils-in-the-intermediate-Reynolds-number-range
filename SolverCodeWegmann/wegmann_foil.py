"""
wegmann_foil.py

Conformal map from the exterior of the unit circle onto the exterior of an
airfoil, computed with Wegmann's method instead of Theodorsen's.

Pipeline (same architecture as the classical Theodorsen procedure):

    w-plane (|w| > 1)  --g-->  zeta-plane (exterior of a smooth near-circle)
                       --KT->  z-plane  (exterior of the normalized airfoil)

  * KT is a Karman-Trefftz map  (z-2)/(z+2) = ((zeta-1)/(zeta+1))^n.
    With n = 2 it reduces EXACTLY to the standard Joukowsky map
    z = zeta + 1/zeta (the user-requested "z + k^2/z" with k absorbed by the
    affine normalization).  With n = 2 - tau/pi (tau = trailing-edge angle)
    the trailing-edge corner is removed exactly and the near-circle is smooth,
    which is what Wegmann's method formally requires.

  * g is the exterior conformal map computed by Wegmann's iteration:
        g(w) = m*w + c0 + c1/w + c2/w^2 + ...,   m = g'(inf) > 0 (capacity).
    Unlike Theodorsen's method, Wegmann's method does NOT require the
    near-circle to be star-shaped: the boundary enters only through an
    arbitrary (here: arclength-based periodic spline) parametrization
    eta(s).  Each iteration solves a linear Riemann-Hilbert problem with
    two FFT conjugations; the iteration is a Newton method and converges
    quadratically for smooth boundaries.

References
----------
[W78] Wegmann, R.: Ein Iterationsverfahren zur konformen Abbildung,
      Numerische Mathematik 30 (1978) 453-466.  (English translation:
      An iterative method for conformal mapping, J. Comput. Appl. Math.
      14 (1986) 7-18.)
[W84] Wegmann, R.: Convergence proofs and error estimates for an iterative
      method for conformal mapping, Numer. Math. 44 (1984) 435-461.
[W05] Wegmann, R.: Methods for numerical conformal mapping, in: Handbook of
      Complex Analysis: Geometric Function Theory, Vol. 2 (R. Kuehnau, ed.),
      Elsevier 2005, 351-477.  (Exterior maps, damping, comparison with
      Theodorsen.)
[H86] Henrici, P.: Applied and Computational Complex Analysis, Vol. III,
      Wiley 1986, ch. 16 (Theodorsen and Wegmann methods, conjugation
      operator, convergence conditions).
[G81] Gutknecht, M. H.: Numerical experiments on solving Theodorsen's
      integral equation for conformal maps..., SIAM J. Sci. Stat. Comput. 4
      (1983) 1-30. (Practical comparison Theodorsen vs Newton/Wegmann.)
[T31] Theodorsen, T.: Theory of Wing Sections of Arbitrary Shape,
      NACA TR-411, 1931.
[TG34] Theodorsen, T., Garrick, I. E.: General Potential Theory of Arbitrary
      Wing Sections, NACA TR-452, 1934.
[War45] Warschawski, S. E.: On Theodorsen's method of conformal mapping of
      nearly circular regions, Quart. Appl. Math. 3 (1945) 12-28.
      (epsilon-condition |d psi/d theta| < 1 for convergence of Theodorsen;
      star-shapedness requirement.)

Author's notes on robustness choices are inline.
"""

import warnings
import numpy as np
from scipy.interpolate import CubicSpline


# ----------------------------------------------------------------------
# Trigonometric conjugation operator (discrete Hilbert transform on the
# circle), computed exactly for trigonometric polynomials via FFT.
#
#   K[ sum a_k cos(kt) + b_k sin(kt) ] = sum a_k sin(kt) - b_k cos(kt)
#
# i.e. e^{ikt} -> -i sign(k) e^{ikt}.  For a function F analytic and bounded
# in |w| > 1 with boundary values U + iV:   V = -K U + const,  U = K V + const.
# (Opposite sign to the interior case; see [H86] sec. 14.2, [W05] sec. 2.)
# ----------------------------------------------------------------------
def conjugate_periodic(v):
    v = np.asarray(v, dtype=float)
    N = v.size
    V = np.fft.rfft(v)
    V[0] = 0.0
    V[1:] *= -1j
    if N % 2 == 0:
        V[-1] = 0.0          # Nyquist mode has no well-defined conjugate
    return np.fft.irfft(V, N)


class _FoldedCurveError(RuntimeError):
    """Raised when the trial boundary correspondence folds (tangent winding
    of eta'(S(t)) is no longer +1).  Caught by the damping loop."""


class WegmannFoil:
    """
    Exterior conformal map  z(w) :  {|w| > 1}  ->  exterior of an airfoil.

    Parameters
    ----------
    source : str or (M,2) array
        Selig-format .dat file (header line, TE -> upper -> LE -> lower -> TE)
        or an array of (x, y) points in the same ordering.
    nPoints : int
        Number of equidistant collocation points on the unit circle
        (power of two recommended; FFT-based conjugation).
    kt_exponent : float or None
        Exponent n of the Karman-Trefftz pre-map.
        n = 2.0      -> plain Joukowsky  z = zeta + 1/zeta  (user request);
        None (auto)  -> n = 2 - tau/pi with tau the measured TE angle, which
                        removes the TE corner exactly (recommended: the
                        near-circle is then smooth, as Wegmann's convergence
                        theory [W84] assumes).
    tol : float
        Convergence tolerance on the Newton update, max|S_{k+1} - S_k|.
    maxIter : int
        Iteration cap.
    verbose : bool
        Print iteration history and diagnostics.

    Main results (attributes)
    -------------------------
    m        : capacity g'(inf) of the near-circle map (= e^{psi_0} of the
               Theodorsen formulation);  psi0 = ln(m) is also stored.
    S        : boundary correspondence, eta(S(t)) = g(e^{it}) at t = phi grid.
    eta_t    : circle angle of the trailing-edge preimage (zero-lift
               direction; replaces the old `eta_t`).
    z1, z2, z3 : boundary point arrays in the airfoil / near-circle / circle
               planes, element-wise corresponding (compatibility with the
               Theodorsen implementation; z3 = m * e^{i phi}).
    chord    : chord length in the normalized z-plane.
    analyticity_residual : relative l2 weight of the Fourier modes that an
               exterior-analytic boundary function must not contain --
               a posteriori accuracy check of the computed map.

    Map evaluation
    --------------
    zeta_of_w(w), z_of_w(w), dz_dw(w)  for |w| >= 1 (vectorized),
    to_original(z), from_original(z)   affine frame conversion to the .dat
                                       coordinates.
    """

    # ------------------------------------------------------------------
    def __init__(self, source, nPoints=256, kt_exponent=None,
                 tol=1e-9, maxIter=60, verbose=True):
        self.verbose = bool(verbose)
        self.nPoints = int(nPoints)
        if self.nPoints % 2:
            raise ValueError("nPoints must be even (FFT conjugation).")
        self.tol = float(tol)
        self.maxIter = int(maxIter)

        raw = self._load(source)
        self._normalize(raw)                 # -> self.zraw (TE at 2, sing. pt -2 inside nose)
        self._choose_exponent(kt_exponent)   # -> self.n, self.tau
        self._premap()                       # -> near-circle nodes self.zeta_nodes
        self._build_spline()                 # -> eta(s), eta'(s)
        self._solve_wegmann()                # -> S, m, boundary arrays
        self._postprocess()                  # -> Laurent coefficients, eta_t, diagnostics

    # ------------------------------------------------------------------
    # 1. Input
    # ------------------------------------------------------------------
    @staticmethod
    def _load(source):
        if isinstance(source, str):
            pts = []
            with open(source, "r") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    try:
                        x, y = float(parts[0]), float(parts[1])
                    except ValueError:
                        continue            # header / text lines
                    pts.append((x, y))
            arr = np.asarray(pts, dtype=float)
        else:
            arr = np.asarray(source, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < 10:
            raise ValueError("Could not parse airfoil coordinates.")
        z = arr[:, 0] + 1j * arr[:, 1]
        # Only Selig point ordering (single loop TE->upper->LE->lower) is
        # supported; Lednicer two-block files must be converted first.
        # Remove consecutive duplicates.
        keep = np.ones(z.size, dtype=bool)
        keep[1:] = np.abs(np.diff(z)) > 1e-12
        return z[keep]

    # ------------------------------------------------------------------
    # 2. Affine normalization (the step that was buggy in the Theodorsen code)
    #
    # Classical rule [T31, TG34; Abbott & v. Doenhoff sec. 4.4]: place the
    # trailing edge at z = +2 and scale/rotate so that the rear critical
    # point of the pre-map sits at the TE while the front critical point
    # z = -2 lies INSIDE the nose, midway between the leading-edge point and
    # the center of leading-edge curvature.  This is done with ONE complex
    # affine map z' = s*(z - p*) - 2;  no second "chord = 4" rescaling --
    # that would push the singular point z = -2 onto the boundary.
    # ------------------------------------------------------------------
    def _normalize(self, z):
        chord_scale = np.max(np.abs(z - z[0]))

        # --- trailing-edge handling -----------------------------------
        # The map needs the singular point z = +2 placed AT the TE.  Three
        # input situations are distinguished:
        #   (a) blunt TE: first/last points are the TE gap corners ->
        #       collapse to the midpoint (with a warning);
        #   (b) exactly duplicated closing point -> drop it;
        #   (c) closed loop (possibly with the small residual gap of pure
        #       sampling) -> keep all nodes unchanged.
        # In cases (b)/(c) the TE node is then DETECTED as the sharpest
        # corner near the chord ends and rotated to index 0, instead of
        # trusting the input to start at the TE.  Programmatic generators
        # (e.g. a Joukowsky circle sampled from beta = 0) often do not
        # start at the TE; planting z = +2 on a smooth boundary point
        # wrecks the pre-map.  Displacing the TE node (the old midpoint
        # collapse for small gaps) is equally harmful for cusped TEs and
        # is no longer done.
        gap = abs(z[0] - z[-1])
        if gap > 5e-3 * chord_scale:                       # (a) blunt
            warnings.warn("Open trailing edge (gap = %.3g chord) collapsed "
                          "to its midpoint; the mapped geometry differs "
                          "from the input near the TE." % (gap / chord_scale))
            zTE = 0.5 * (z[0] + z[-1])
            z = z.copy()
            z[0] = zTE
            z = z[:-1]
        else:
            if gap < 1e-9 * chord_scale:                   # (b) duplicate
                z = z[:-1]
            # (c) keep nodes; detect TE and rotate it to index 0
            jTE = self._te_index(z)
            if jTE != 0:
                z = np.roll(z, -jTE)
                if self.verbose:
                    print("note: input did not start at the trailing edge; "
                          "rotated so the sharpest corner (node %d) is the "
                          "TE." % jTE)
            zTE = z[0]

        # Enforce counterclockwise traversal BEFORE the inverse pre-map.
        # The branch continuation pins its starting sheet from the first
        # node after the TE; for cambered cusped TEs the upper- and lower-
        # surface principal arguments lie on the SAME side of +-pi, so the
        # orientation must be known, not guessed from the principal value.
        zc = np.r_[z, z[:1]]
        area = 0.5 * np.sum((np.conj(zc[:-1]) * zc[1:]).imag)
        if area < 0:
            z = np.r_[z[:1], z[1:][::-1]]

        # Leading edge = point farthest from the TE (robust to droop/rotation,
        # unlike argmin(Re z)).
        iLE = int(np.argmax(np.abs(z - zTE)))
        lo = max(iLE - 3, 0)
        hi = min(iLE + 4, z.size)
        center, R = self._circle_fit(z[lo:hi])
        zLE = z[iLE]
        u_hat = (center - zLE)
        u_hat /= abs(u_hat)
        p_star = zLE + 0.5 * R * u_hat     # midway nose <-> center of curvature

        s = 4.0 / (zTE - p_star)           # complex: scales AND aligns TE-p* axis
        self._affine_s = s
        self._affine_b = -s * p_star - 2.0
        self.zraw = s * z + self._affine_b # TE -> exactly +2, p* -> -2
        self.LEradius = abs(s) * R
        self.iLE = iLE
        self.iTE = 0
        self.chord = float(self.zraw[0].real - np.min(self.zraw.real))

    @staticmethod
    def _te_index(z):
        """Index of the trailing edge in a closed node loop: the node with
        the largest turning angle among nodes lying near the two chord
        (diameter) endpoints.  For any sharp or cusped TE the turn there
        approaches pi - tau, far above every smooth-surface node; restricting
        candidates to the chord ends avoids mistaking a coarsely sampled
        leading edge for the TE."""
        i0 = int(np.argmax(np.abs(z - z.mean())))
        i1 = int(np.argmax(np.abs(z - z[i0])))
        chord = abs(z[i1] - z[i0])
        v1 = z - np.roll(z, 1)
        v2 = np.roll(z, -1) - z
        with np.errstate(divide='ignore', invalid='ignore'):
            turn = np.abs(np.angle(v2 / v1))
        d = np.minimum(np.abs(z - z[i0]), np.abs(z - z[i1]))
        cand = np.where(d < 0.05 * chord)[0]
        if cand.size == 0:
            cand = np.array([i0, i1])
        return int(cand[np.argmax(turn[cand])])

    @staticmethod
    def _circle_fit(zw):
        """Algebraic (Kasa) least-squares circle through >=3 points."""
        x, y = zw.real, zw.imag
        A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
        b = x * x + y * y
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        a, bb, c = sol
        return a + 1j * bb, float(np.sqrt(max(c + a * a + bb * bb, 0.0)))

    def to_original(self, z):
        """Normalized z-plane -> original .dat coordinates."""
        return (np.asarray(z, complex) - self._affine_b) / self._affine_s

    def from_original(self, z):
        return self._affine_s * np.asarray(z, complex) + self._affine_b

    # ------------------------------------------------------------------
    # 3. Karman-Trefftz pre-map (n = 2 -> Joukowsky)
    # ------------------------------------------------------------------
    def _choose_exponent(self, kt_exponent):
        v_up = self.zraw[1] - self.zraw[0]
        v_lo = self.zraw[-1] - self.zraw[0]
        self.tau = abs(float(np.angle(v_lo / v_up)))   # TE included angle (estimate)
        if kt_exponent is None:
            self.n = 2.0 - self.tau / np.pi
        else:
            self.n = float(kt_exponent)
            if abs(self.n - 2.0) < 1e-14 and self.tau > 0.02 and self.verbose:
                print("note: plain Joukowsky (n=2) with finite TE angle "
                      "tau = %.2f deg leaves a corner of %.2f deg on the "
                      "near-circle; kt_exponent=None removes it exactly."
                      % (np.degrees(self.tau), np.degrees(self.tau) / 2))

    def _kt_inverse_boundary(self, z):
        """zeta(z) along the closed boundary polyline (TE = z[0] = 2 first).

        IMPORTANT: a fixed-branch closed form is NOT safe here.  For cambered
        airfoils the boundary crosses the real segment (-2, 2) (the lower
        surface rises above the chord line), which is exactly the branch cut
        of any single-valued determination of ((z-2)/(z+2))^{1/n}.  The
        inverse must therefore be continued analytically ALONG the curve.
        This is done robustly by unwrapping arg[(z-2)/(z+2)] along the node
        sequence; the absolute branch is pinned by the principal value at the
        first node after the TE (correct for both Selig orientations, since
        adjacent-to-TE points have zeta ~ 1 + 2*lambda with the right sign
        of Im(lambda) automatically)."""
        z = np.asarray(z, complex)
        r = (z - 2.0) / (z + 2.0)            # r[0] = 0 at the TE
        if np.min(np.abs(r[1:])) == 0.0 or np.min(np.abs(z[1:] + 2.0)) < 1e-12:
            raise ValueError("boundary touches a critical point z = +/-2 "
                             "away from the TE; check the normalization.")
        a = np.unwrap(np.angle(r[1:]))
        # branch pinning: the input is counterclockwise (enforced in
        # _normalize), so node 1 leaves the TE along the UPPER surface and
        # its continued argument lies in (0, 2*pi); lift the principal
        # value there if necessary.
        if a[0] < 0.0:
            a = a + 2.0 * np.pi
        lam = np.zeros_like(z)
        lam[1:] = np.abs(r[1:]) ** (1.0 / self.n) * np.exp(1j * a / self.n)
        zeta = (1.0 + lam) / (1.0 - lam)
        zeta[0] = 1.0 + 0.0j
        # branch-slip guard: the near-circle node spacing must stay regular
        d = np.abs(np.diff(np.r_[zeta, zeta[:1]]))
        if d.max() > 50.0 * np.median(d):
            warnings.warn("suspicious jump in the near-circle nodes "
                          "(possible branch slip or self-intersecting input).")
        return zeta

    def _kt_forward(self, zeta):
        """z(zeta).  For n = 2 this is the exact branch-free polynomial form
        z = zeta + 1/zeta.  For non-integer n the principal power is used; it
        is the correct analytic continuation from infinity as long as the
        evaluation point is not separated from infinity by the cut
        zeta in (-1, 1) -- true for the whole exterior of any sane
        near-circle.  (Boundary z-values in the solver do NOT use this
        routine; they come from a branch-free spline correspondence.)"""
        zeta = np.asarray(zeta, complex)
        if abs(self.n - 2.0) < 1e-14:
            return zeta + 1.0 / zeta
        lam = (zeta - 1.0) / (zeta + 1.0)
        out = np.full_like(zeta, 2.0)
        msk = lam != 0
        mu = np.exp(self.n * np.log(lam[msk]))
        out[msk] = 2.0 * (1.0 + mu) / (1.0 - mu)
        return out

    def _kt_derivative(self, zeta):
        """dz/dzeta.  Vanishes at zeta = 1 for n > 1 (TE corner formation).
        Same branch caveat as _kt_forward for non-integer n."""
        zeta = np.asarray(zeta, complex)
        if abs(self.n - 2.0) < 1e-14:
            return 1.0 - 1.0 / zeta ** 2
        lam = (zeta - 1.0) / (zeta + 1.0)
        out = np.zeros_like(zeta)
        msk = lam != 0
        l = lam[msk]
        mu = np.exp(self.n * np.log(l))
        out[msk] = 8.0 * self.n * mu / (l * (1.0 - mu) ** 2 * (zeta[msk] + 1.0) ** 2)
        return out

    def _premap(self):
        zeta = self._kt_inverse_boundary(self.zraw)
        # orientation was enforced (CCW) in _normalize and the conformal
        # pre-map preserves it; verify via the shoelace area as a
        # consistency check on the branch continuation.
        zc = np.r_[zeta, zeta[:1]]
        area = 0.5 * np.sum((np.conj(zc[:-1]) * zc[1:]).imag)
        if area < 0:
            warnings.warn("near-circle came out clockwise despite CCW input "
                          "(branch continuation inconsistency); results are "
                          "unreliable.")
        self.zeta_nodes = zeta
        # star-shapedness diagnostic (the condition Theodorsen needs)
        ang = np.unwrap(np.angle(zeta))
        self.starlike = bool(np.all(np.diff(ang) > 0))

    # ------------------------------------------------------------------
    # 4. Boundary representation: periodic cubic spline eta(s), s in [0,2pi),
    #    parametrized by normalized cumulative chord length, s=0 at the TE.
    #    This replaces the polar representation rho(theta) -- the step that
    #    restricted Theodorsen to star-shaped near-circles.
    # ------------------------------------------------------------------
    def _build_spline(self):
        zeta = self.zeta_nodes
        zc = np.r_[zeta, zeta[:1]]
        dl = np.abs(np.diff(zc))
        s = np.r_[0.0, np.cumsum(dl)]
        s *= 2.0 * np.pi / s[-1]
        self._sx = CubicSpline(s, zc.real, bc_type="periodic", extrapolate="periodic")
        self._sy = CubicSpline(s, zc.imag, bc_type="periodic", extrapolate="periodic")
        self._dsx = self._sx.derivative()
        self._dsy = self._sy.derivative()
        self._s_nodes = s[:-1]
        # branch-free representation of the airfoil boundary over the SAME
        # parameter (used to obtain z-plane boundary values without ever
        # evaluating a multivalued forward map)
        zzc = np.r_[self.zraw, self.zraw[:1]]
        self._zx = CubicSpline(s, zzc.real, bc_type="periodic", extrapolate="periodic")
        self._zy = CubicSpline(s, zzc.imag, bc_type="periodic", extrapolate="periodic")
        self._M_in = zeta.size              # bandwidth supported by the data

    # ------------------------------------------------------------------
    # 4b. Band-limited trigonometric representation of the boundary.
    #
    # The Wegmann step divides by q = exp(K theta + i theta); the conjugate
    # K theta reaches amplitudes of several units for strongly non-circular
    # curves, so exp(K theta) amplifies any high-frequency noise in the
    # boundary representation.  A cubic spline has only algebraically
    # decaying Fourier tails (jumps in the third derivative at every node),
    # which the exponential amplifies into O(1e-3) errors in the update u.
    # The cure -- standard for FFT-based conformal mapping methods
    # ([W05] sec. 6, [H86] ch. 13: trigonometric interpolation) -- is to
    # resample the arclength spline on a uniform grid, take the FFT, and
    # apply a smooth spectral filter cut at the bandwidth actually supported
    # by the input data.  For smooth curves this representation converges
    # exponentially and keeps q clean.
    # ------------------------------------------------------------------
    def _set_grid(self, Nint):
        self._t = np.linspace(0.0, 2.0 * np.pi, Nint, endpoint=False)
        ss = self._t
        kcut = min(Nint // 2 - 1, max(16, int(0.4 * self._M_in)))
        k = np.fft.fftfreq(Nint, d=1.0 / Nint)
        filt = np.exp(-36.0 * (np.abs(k) / kcut) ** 10)

        E = np.fft.fft(self._sx(ss) + 1j * self._sy(ss)) / Nint * filt
        Z = np.fft.fft(self._zx(ss) + 1j * self._zy(ss)) / Nint * filt
        kc = int(kcut)
        self._kcut = kc
        # coefficient arrays: apos[j] ~ e^{ijs} (j=0..kc), aneg[j] ~ e^{-i(j+1)s}
        self._apos = E[:kc + 1].copy()
        self._aneg = E[-1:-kc - 1:-1].copy()
        self._zpos = Z[:kc + 1].copy()
        self._zneg = Z[-1:-kc - 1:-1].copy()
        self._C0, self._C1 = E[0], E[1]          # dominant circle (homotopy)
        self._hcache = {}                        # homotopy coefficient cache

    @staticmethod
    def _horner(coef, x):
        out = np.full_like(x, coef[-1])
        for c in coef[-2::-1]:
            out = out * x + c
        return out

    def _eta(self, s):
        s = np.asarray(s, dtype=float)
        if hasattr(self, "_apos"):
            w = np.exp(1j * s)
            iw = np.conj(w)
            return (self._horner(self._apos, w)
                    + iw * self._horner(self._aneg, iw))
        return self._sx(s) + 1j * self._sy(s)

    def _eta_prime(self, s):
        s = np.asarray(s, dtype=float)
        if hasattr(self, "_apos"):
            w = np.exp(1j * s)
            iw = np.conj(w)
            kp = np.arange(self._apos.size) * self._apos
            kn = np.arange(1, self._aneg.size + 1) * self._aneg
            return 1j * (self._horner(kp, w)
                         - iw * self._horner(kn, iw))
        return self._dsx(s) + 1j * self._dsy(s)

    def _z_curve(self, s):
        """Airfoil-plane boundary point at curve parameter s (branch-free)."""
        s = np.asarray(s, dtype=float)
        if hasattr(self, "_zpos"):
            w = np.exp(1j * s)
            iw = np.conj(w)
            return (self._horner(self._zpos, w)
                    + iw * self._horner(self._zneg, iw))
        return self._zx(s) + 1j * self._zy(s)

    # ------------------------------------------------------------------
    # 5. Wegmann iteration (exterior version)
    #
    # Seek the boundary correspondence S(t) with  g(e^{it}) = eta(S(t)),
    # g(w) = m w + O(1) analytic in |w| > 1, m > 0.  Linearizing
    # eta(S+u) ~ eta(S) + eta'(S) u  gives, per step, the linear
    # Riemann-Hilbert problem:  find exterior-analytic h(w) = m w + O(1)
    # and REAL u(t) with
    #         h(e^{it}) = gamma(t) + delta(t) u(t),
    #         gamma = eta(S),  delta = eta'(S).
    #
    # Solution by canonical factorization ([W78] sec. 2, [W05] sec. 12,
    # [H86] sec. 16.10), adapted to the exterior conjugation sign:
    #   theta(t) = arg delta(t) - t - pi/2   (continuous, 2pi-periodic,
    #              because arg(eta'(S(t))) winds once for a CCW Jordan curve)
    #   p = K theta,  q = e^{p + i theta}        (then delta/(i e^{it} q) > 0)
    #   A(t) = Re[ gamma e^{-it} / q ]
    #   Phi  = A + i(-K A + beta0)                (exterior conjugate)
    #   with Phi(inf) = mean(A) + i beta0 = m e^{-i mean(theta)}  =>
    #        beta0 = -mean(A) tan(mean theta),  m = mean(A)/cos(mean theta)
    #   h = e^{it} q Phi,    u = Re[(h - gamma)/delta]   (Im part is 0 by
    #                                                     construction)
    # Then S <- S + lambda u with residual-monotone damping (damped Newton;
    # lambda = 1 asymptotically -> quadratic convergence [W84]).
    # ------------------------------------------------------------------
    def _curve_coefs(self, tau):
        """Trig coefficients of the homotopy curve.  Mode k of the boundary
        (l_k = its distance from the circle modes {0, +1}: l = k-1 for
        k >= 1, l = |k| for k <= 0) is weighted by the smooth low-pass
        filter exp(-36 (l/K)^10) with bandwidth K(tau) = (4 kcut)^tau.
        tau = 0 gives the dominant circle C0 + C1 e^{is} (mapped exactly in
        one step); tau = 1 gives the full curve.  Every mode is switched on
        over a comparable tau-width (no stiff endpoint), and at any tau the
        not-yet-active spectrum is exponentially suppressed, so each
        continuation increment injects only a smooth, small defect and the
        Newton updates cannot fold the correspondence.  (Both a flat linear
        blend and power-law weights tau^l were tried and fail: the former
        injects the high-frequency tail at every step, the latter moves
        high-l weights at rate ~l near tau = 1.)"""
        if tau >= 1.0:
            return self._apos, self._aneg
        key = round(float(tau), 12)
        c = self._hcache.get(key)
        if c is None:
            K = np.exp(tau * np.log(4.0 * self._kcut))
            jp = np.maximum(np.arange(self._apos.size) - 1, 0)
            jn = np.arange(1, self._aneg.size + 1)
            with np.errstate(over='ignore', under='ignore'):
                Wp = np.exp(-36.0 * np.minimum((jp / K) ** 10, 700.0))
                Wn = np.exp(-36.0 * np.minimum((jn / K) ** 10, 700.0))
            c = (self._apos * Wp, self._aneg * Wn)
            self._hcache[key] = c
        return c

    def _curve(self, S, tau=1.0):
        """Boundary point and tangent of the homotopy curve at parameter S."""
        ap, an = self._curve_coefs(tau)
        w = np.exp(1j * np.asarray(S, dtype=float))
        iw = np.conj(w)
        eta = self._horner(ap, w) + iw * self._horner(an, iw)
        kp = np.arange(ap.size) * ap
        kn = np.arange(1, an.size + 1) * an
        dd = 1j * (self._horner(kp, w) - iw * self._horner(kn, iw))
        return eta, dd

    def _defect(self, S, tau=1.0):
        """Affine-fixed Newton merit: l2 norm of the Fourier modes of
        eta_tau(S(t)) that an exterior-analytic function m*w + O(1) with
        m real cannot contain (e^{ikt}, k >= 2, and Im of the k = 1 mode).
        The Wegmann update u is the exact Newton direction for this
        residual, so it is a valid line-search merit (unlike max|u|,
        whose Jacobian-weighted norm changes along the step)."""
        g, _ = self._curve(S, tau)
        N = g.size
        Gf = np.fft.fft(g) / N
        bad = np.r_[Gf[2:N // 2 + 1], [1j * Gf[1].imag]]
        return float(np.linalg.norm(bad))

    def _step(self, S, tau=1.0):
        t = self._t
        gamma, delta = self._curve(S, tau)
        if np.min(np.abs(delta)) < 1e-13:
            raise _FoldedCurveError("vanishing tangent")

        ang = np.angle(-1j * delta * np.exp(-1j * t))
        th = np.unwrap(np.r_[ang, ang[:1]])
        if abs(th[-1] - th[0]) > 0.45 * 2 * np.pi:
            raise _FoldedCurveError("tangent winding != 1 (folded correspondence)")
        theta = th[:-1]

        p = conjugate_periodic(theta)
        q = np.exp(p + 1j * theta)

        A = (gamma * np.exp(-1j * t) / q).real
        tbar = theta.mean()
        a0 = A.mean()
        if abs(np.cos(tbar)) < 0.1:
            raise _FoldedCurveError("degenerate normalization (cos(mean theta) ~ 0)")
        m = a0 / np.cos(tbar)
        if m <= 0:
            raise _FoldedCurveError("negative capacity (orientation/branch broken)")
        beta0 = -a0 * np.tan(tbar)
        Phi = A + 1j * (-conjugate_periodic(A) + beta0)

        h = np.exp(1j * t) * q * Phi
        u = ((h - gamma) / delta).real
        return u, m

    @staticmethod
    def _monotone(S):
        return np.all(np.diff(S) > 0.0) and (S[0] + 2 * np.pi - S[-1]) > 0.0

    def _newton(self, S, tau, tol, maxit):
        """Damped Newton at fixed homotopy level tau.
        Returns (S, m, res, status) with status in:
          'tol'   - update norm below tol,
          'floor' - line search cannot improve the analyticity defect any
                    further (discrete-representation floor) while the update
                    is already small: converged answer of the discrete problem,
          'stall' - no progress while the update is still large (level failed).
        """
        try:
            u, m = self._step(S, tau)
        except _FoldedCurveError:
            return S, None, np.inf, 'stall'
        res = float(np.max(np.abs(u)))
        d0 = self._defect(S, tau)
        for _ in range(maxit):
            if res < tol:
                return S, m, res, 'tol'
            lam, ok = 1.0, False
            while lam >= 2.0 ** -16:
                S_try = S + lam * u
                if self._monotone(S_try):
                    d_try = self._defect(S_try, tau)
                    if d_try <= d0 * (1.0 - 0.1 * lam):
                        ok = True
                        break
                lam *= 0.5
            if not ok:
                return S, m, res, ('floor' if res < 1e-3 else 'stall')
            S, d0 = S_try, d_try
            try:
                u, m = self._step(S, tau)
            except _FoldedCurveError:
                return S, m, res, 'stall'
            res = float(np.max(np.abs(u)))
            self.history.append(res)
            if self.verbose:
                print("  tau=%5.3f  lam=%7.5f  max|u|=%.3e  defect=%.3e"
                      % (tau, lam, res, d0))
        return S, m, res, ('floor' if res < 1e-3 else 'stall')

    def _solve_level(self, S0):
        """Full solve on the current grid: direct damped Newton, with
        homotopy continuation from the dominant circle as fallback.
        Returns (S, m, res, status, hom_failed)."""
        S, m, res, status = self._newton(S0, 1.0, self.tol, self.maxIter)
        if status != 'stall':
            return S, m, res, status, False
        if self.verbose:
            print("direct iteration stalled (residual %.3e); "
                  "switching to homotopy continuation" % res)
        # Globalization: family eta_tau = (1-tau)*(dominant circle) + tau*eta.
        # The solver is exact on circles, so tau = 0 converges in one step;
        # warm-started continuation walks into the (small) Newton basin of
        # the target curve.  Adaptive step control; robust-over-fast.
        S = self._t.copy()
        tau, dtau = 0.0, 0.25
        while tau < 1.0:
            tau_try = min(1.0, tau + dtau)
            tol_lvl = self.tol if tau_try >= 1.0 else max(self.tol, 1e-7)
            S_new, m_new, res, status = self._newton(
                S, tau_try, tol_lvl, self.maxIter)
            if status in ('tol', 'floor'):
                S, m, tau = S_new, m_new, tau_try
                dtau = min(1.4 * dtau, 0.5)
            else:
                dtau *= 0.5
                if dtau < 1e-3:
                    return S, m, res, status, True
        return S, m, res, status, False

    def _solve_wegmann(self):
        """Outer driver: solve, verify a posteriori consistency, and refine
        the internal collocation grid if the factorization conditioning
        (the exp(K theta) amplification) demands it."""
        N_CAP = 8192
        Nint = self.nPoints
        S_prev = t_prev = None
        while True:
            self._set_grid(Nint)
            t = self._t
            if S_prev is None:
                S0 = t.copy()
            else:                      # warm start: interpolate S - t
                S0 = t + np.interp(t, t_prev, S_prev - t_prev,
                                   period=2.0 * np.pi)
            if self.verbose:
                print("Wegmann iteration  (N = %d, KT exponent n = %.6f, "
                      "near-circle %sstar-shaped)" %
                      (Nint, self.n, "" if self.starlike else "NOT "))
            self.history = []
            S, m, res, status, hom_failed = self._solve_level(S0)

            # a posteriori consistency: at a genuine solution the update
            # residual must be commensurate with the analyticity defect of
            # the boundary values; a large ratio means the linear solves are
            # resolution-limited (aliasing in exp(K theta)) -> refine grid.
            dfc = self._defect(S, 1.0)
            _, dl = self._curve(S, 1.0)
            dmed = float(np.median(np.abs(dl)))
            consistent = res <= max(10.0 * self.tol, 300.0 * dfc / dmed)
            ok = (not hom_failed) and (
                status == 'tol' or (status == 'floor' and consistent))
            if ok or 2 * Nint > N_CAP:
                break
            S_prev, t_prev = S, t
            Nint *= 2
            if self.verbose:
                print("solution not consistent at this resolution "
                      "(res %.2e, defect %.2e); refining internal grid "
                      "to N = %d" % (res, dfc, Nint))

        if not ok:
            warnings.warn("Wegmann iteration did not fully converge "
                          "(final residual %.3e at N = %d); results "
                          "carry that accuracy." % (res, Nint))
        elif self.verbose:
            if status == 'floor':
                print("converged to the floor of the discrete boundary "
                      "representation; final residual %.3e" % res)
            else:
                print("converged; final residual %.3e" % res)

        self.nPoints = Nint                      # final (possibly refined)
        self.S = S
        self.m = float(m)
        self.psi0 = float(np.log(self.m))
        self.residual = float(res)
        self.phi = self._t                       # compatibility naming

    # ------------------------------------------------------------------
    # 6. Post-processing: boundary arrays, Laurent coefficients, diagnostics
    # ------------------------------------------------------------------
    def _postprocess(self):
        N = self.nPoints
        t = self._t
        gamma = self._eta(self.S)                # near-circle boundary points
        self.z2 = gamma
        self.z3 = self.m * np.exp(1j * t)        # Theodorsen-style circle
        self.z1 = self._z_curve(self.S)          # airfoil boundary (branch-free)
        self.theta = np.unwrap(np.angle(gamma))  # polar angle (diagnostic only)
        self.eta = self.S - t                    # analogue of Theodorsen's eta(phi)

        # Laurent coefficients of g(w) = m1*w + sum_{k>=0} c[k] w^{-k}
        G = np.fft.fft(gamma) / N
        self.m1 = G[1]                           # ~ self.m, imag ~ 0
        kmax = N // 2 - 1
        self.c = np.r_[G[0], G[N - np.arange(1, kmax + 1)]]
        bad = G[2:N // 2]                        # modes forbidden by analyticity
        self.analyticity_residual = float(
            np.linalg.norm(bad) / np.linalg.norm(G))

        # same for the composed map z(w) (airfoil plane)
        Z = np.fft.fft(self.z1) / N
        self.m1_z = Z[1]
        self.d = np.r_[Z[0], Z[N - np.arange(1, kmax + 1)]]
        self.analyticity_residual_z = float(
            np.linalg.norm(Z[2:N // 2]) / np.linalg.norm(Z))

        # trailing-edge preimage angle (zero-lift direction).  S is monotone;
        # the TE has curve parameter s = 0 (mod 2pi).
        Sg = np.r_[self.S, self.S[0] + 2 * np.pi]
        tg = np.r_[t, 2 * np.pi]
        k0 = 2 * np.pi * np.ceil(Sg[0] / (2 * np.pi) - 1e-12)
        t_te = float(np.interp(k0, Sg, tg)) % (2 * np.pi)
        self.t_TE = t_te
        self.eta_t = t_te if t_te <= np.pi else t_te - 2 * np.pi

        if self.verbose:
            print("capacity m = g'(inf) = %.8f   (psi0 = %.8f)" % (self.m, self.psi0))
            print("analyticity residual (zeta-map) = %.2e ;  (z-map) = %.2e"
                  % (self.analyticity_residual, self.analyticity_residual_z))
            print("TE preimage angle eta_t = %.6f rad = %.4f deg"
                  % (self.eta_t, np.degrees(self.eta_t)))

    # ------------------------------------------------------------------
    # 7. Map evaluation for |w| >= 1
    # ------------------------------------------------------------------
    def zeta_of_w(self, w):
        w = np.asarray(w, dtype=complex)
        iw = 1.0 / w
        out = self.m1 * w + self.c[0]
        p = np.ones_like(w)
        for ck in self.c[1:]:
            p = p * iw
            out = out + ck * p
        return out

    def dzeta_dw(self, w):
        w = np.asarray(w, dtype=complex)
        iw = 1.0 / w
        out = self.m1 * np.ones_like(w)
        p = iw.copy()
        for k, ck in enumerate(self.c[1:], start=1):
            p = p * iw                       # w^{-k-1}
            out = out - k * ck * p
        return out

    def z_of_w(self, w):
        """Full map.  For n = 2 the exact branch-free chain z = g + 1/g is
        used; for general n the map z(w) is evaluated from its own Laurent
        series (coefficients self.d), which is unconditionally single-valued
        in |w| > 1."""
        if abs(self.n - 2.0) < 1e-14:
            g = self.zeta_of_w(w)
            return g + 1.0 / g
        w = np.asarray(w, dtype=complex)
        iw = 1.0 / w
        out = self.m1_z * w + self.d[0]
        p = np.ones_like(w)
        for dk in self.d[1:]:
            p = p * iw
            out = out + dk * p
        return out

    def dz_dw(self, w):
        if abs(self.n - 2.0) < 1e-14:
            g = self.zeta_of_w(w)
            return (1.0 - 1.0 / g ** 2) * self.dzeta_dw(w)
        w = np.asarray(w, dtype=complex)
        iw = 1.0 / w
        out = self.m1_z * np.ones_like(w)
        p = iw.copy()
        for k, dk in enumerate(self.d[1:], start=1):
            p = p * iw
            out = out - k * dk * p
        return out

    # ------------------------------------------------------------------
    def full_laurent_coefficients(self, nCoeffs=50, frame='normalized'):
        """Laurent coefficients of the exterior map z(w) from |w| > 1.

        Two equivalent conventions are returned:

        (1) unit-circle form (domain |w| >= 1):
                z(w) = A1*w + A0 + sum_{n>=1} A_neg[n-1] * w^(-n)
            A_n = 0 for n >= 2 exactly (simple pole at infinity); the
            residual content of those FFT bins is reported separately as
            self.analyticity_residual_z and is the a posteriori accuracy
            of the computed map.

        (2) unit-leading-coefficient form (the old Theodorsen
            post-processing convention, a[n] = A_{-(n+1)} * A1^(n+1)):
                z(W) = W + c0 + sum_{n>=0} a[n] * W^(-(n+1))
            valid on |W| >= |A1|, obtained by the substitution W = A1*w.
            |A1| is the conformal radius (capacity) of the airfoil; here
            A1 is kept complex, so any frame rotation is exact rather
            than dropped.

        frame = 'normalized': coefficients in the working frame
                (TE at z = +2, singular point at z = -2, chord ~ 4);
        frame = 'original'  : coefficients in the coordinates of the
                input .dat/array (z_orig = (z_norm - b)/s applied to the
                series term by term).

        Returns dict with keys 'A1', 'A0', 'A_neg', 'c0', 'a',
        'capacity', 'noise_level'.
        """
        nC = int(min(nCoeffs, self.d.size - 1))
        A1 = complex(self.m1_z)
        A0 = complex(self.d[0])
        A_neg = self.d[1:nC + 1].copy()
        if frame == 'original':
            s, b = self._affine_s, self._affine_b
            A1 = A1 / s
            A0 = (A0 - b) / s
            A_neg = A_neg / s
        elif frame != 'normalized':
            raise ValueError("frame must be 'normalized' or 'original'")
        a = A_neg * A1 ** np.arange(1, nC + 1)
        # 'monic' convention: divide the whole series by A1 so that
        #     z(w)/A1 = w + c0_m + sum_{n>=1} a_m[n-1] * w^(-n),  |w| >= 1
        # has leading coefficient exactly 1.  The image is the airfoil
        # scaled (and, in the 'original' frame, rotated) by 1/A1; with the
        # domain fixed to the unit circle this rescaling is the only way to
        # have a unit leading coefficient, because the true coefficient of
        # w is the conformal radius of the airfoil and is not free.
        c0_m = A0 / A1
        a_m = A_neg / A1
        return {'A1': A1, 'A0': A0, 'A_neg': A_neg,
                'c0': A0, 'a': a,
                'c0_monic': c0_m, 'a_monic': a_m,
                'capacity': abs(A1),
                'noise_level': self.analyticity_residual_z}

    # ------------------------------------------------------------------
    @classmethod
    def from_near_circle(cls, points, nPoints=256, tol=1e-9, maxIter=60,
                         verbose=True):
        """Compute the exterior map g: {|w|>1} -> exterior of an arbitrary
        smooth Jordan curve given by points (complex array or (M,2) array),
        skipping the airfoil normalization and the Karman-Trefftz pre-map.
        Use this if you produce the near-circle with your own pre-map.
        The curve does NOT need to be star-shaped."""
        self = cls.__new__(cls)
        self.verbose = bool(verbose)
        self.nPoints = int(nPoints)
        if self.nPoints % 2:
            raise ValueError("nPoints must be even (FFT conjugation).")
        self.tol = float(tol)
        self.maxIter = int(maxIter)
        pts = np.asarray(points)
        z = pts[:, 0] + 1j * pts[:, 1] if (pts.ndim == 2) else pts.astype(complex)
        keep = np.ones(z.size, dtype=bool)
        keep[1:] = np.abs(np.diff(z)) > 1e-13
        z = z[keep]
        if abs(z[0] - z[-1]) < 1e-12 * np.max(np.abs(z - z.mean())):
            z = z[:-1]
        self.n, self.tau = 2.0, 0.0
        self._affine_s, self._affine_b = 1.0 + 0j, 0.0 + 0j
        self.zraw = z                      # identity "z-plane" = curve plane
        self.chord = float(np.max(z.real) - np.min(z.real))
        zc = np.r_[z, z[:1]]
        area = 0.5 * np.sum((np.conj(zc[:-1]) * zc[1:]).imag)
        if area < 0:
            z = np.r_[z[:1], z[1:][::-1]]
            self.zraw = z
        self.zeta_nodes = z
        ang = np.unwrap(np.angle(z))
        self.starlike = bool(np.all(np.diff(ang) > 0))
        self._build_spline()
        self._solve_wegmann()
        self._postprocess()
        return self

    # ------------------------------------------------------------------
    def plot(self):
        import matplotlib.pyplot as plt
        t_f = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
        zb = self.z_of_w(np.exp(1j * t_f))
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        a = ax[0, 0]
        a.plot(np.r_[self.zraw.real, self.zraw[0].real],
               np.r_[self.zraw.imag, self.zraw[0].imag], 'k.', ms=3,
               label='input nodes')
        a.plot(zb.real, zb.imag, 'b-', lw=0.8, label='z(e^{it})')
        a.set_aspect('equal'); a.grid(True); a.legend(); a.set_title('airfoil plane')
        a = ax[0, 1]
        zf = self.zeta_of_w(np.exp(1j * t_f))
        a.plot(np.r_[self.zeta_nodes.real, self.zeta_nodes[0].real],
               np.r_[self.zeta_nodes.imag, self.zeta_nodes[0].imag], 'k.', ms=3)
        a.plot(zf.real, zf.imag, 'b-', lw=0.8)
        th = np.linspace(0, 2 * np.pi, 400)
        a.plot(np.cos(th), np.sin(th), 'g--', lw=0.6, label='|zeta|=1')
        a.set_aspect('equal'); a.grid(True); a.legend(); a.set_title('near-circle plane')
        a = ax[1, 0]
        a.plot(self.phi, self.eta, 'r-')
        a.grid(True); a.set_xlabel('t'); a.set_ylabel('S(t) - t')
        a.set_title('boundary correspondence')
        a = ax[1, 1]
        a.semilogy(range(len(self.history)), self.history, 'ko-')
        a.grid(True); a.set_xlabel('iteration'); a.set_ylabel('max|u|')
        a.set_title('Wegmann convergence')
        fig.tight_layout()
        plt.show()
        return fig
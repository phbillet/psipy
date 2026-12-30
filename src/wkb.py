"""
Copyright 2026 Philippe Billet assisted by LLMs in free mode: chatGPT, Qwen,
Deepseek, Gemini, Claude, le chat Mistral.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

wkb.py — Multidimensional WKB approximation with caustic corrections

Overview
--------
The `wkb` module provides an implementation of the Wentzel–Kramers–Brillouin
(WKB) method for constructing asymptotic solutions of

    P(x, –iε∇) u(x) = 0,   ε → 0,

where `P(x, ξ)` is the principal symbol of the operator.  The solution is a
sum over rays (bicharacteristics):

    u(x) ≈ Σ_j A_j(x) e^{i S_j(x)/ε},

with `S` solving the eikonal equation `P(x, ∇S) = 0` and the amplitudes `A_j`
determined by transport equations along the rays.

Key features
------------
* Automatic dimension detection (1D and 2D, same calling interface).
* Ray tracing of Hamilton's equations together with the variational system
  (J, K) = (∂x/∂q, ∂ξ/∂q) used for caustic detection.
* Multi-order amplitude transport (a₀, a₁, a₂, a₃, …).
* Caustic detection and correction: Maslov phase shifts (π/2 per caustic) and
  uniform Airy (fold) / Pearcey (cusp) patches.
* Interpolation onto regular grids (`interp1d` in 1D, `griddata` in 2D).
* Visualisation: phase portraits, amplitude decomposition, caustic analysis,
  ray plots, comparison of WKB orders.
* Initial-data generators: line segments, circles, point sources.

Contract with `caustics.py`
---------------------------
`RayCausticDetector.detect()` returns the **raw geometric event stream**: one
`CausticEvent` per transverse zero of det(J), per ray.  It knows neither the
symbol, nor the query domain, nor which events belong to the same focus.

`wkb.py` therefore adapts that stream into **physical caustics** before any
correction is applied (`_physical_caustics`):

1. refine position/momentum at the interpolated crossing time;
2. reject rays that are off the characteristic set {p(x₀, ξ₀) = 0}
   (p is conserved by the flow, so the test is exact at t = 0);
3. reject crossings outside the query domain;
4. merge crossings closer than the Airy scale ε^(2/3) into a single focus;
5. tag each focus 'A2' — a transverse zero of det(J) *is* a fold.

Without this adapter, N rays focusing at the same point produce N "caustics",
the Maslov phase accumulates N·π/2, and the Airy patch is applied N times.

Mathematical background
-----------------------
Inserting u = e^{iS/ε}(a₀ + εa₁ + ε²a₂ + …) into P(x, –iε∇)u = 0 gives

    ε⁰ : P(x, ∇S) = 0                                (eikonal)
    ε¹ : (∂P/∂ξ)·∇a₀ + ½(∇_ξ·∇_x P) a₀ = 0           (transport)

solved along the rays

    dx/dt = ∂P/∂ξ,   dξ/dt = –∂P/∂x,   dS/dt = ξ·∂P/∂ξ – P.

The stability matrix J = ∂x(t)/∂q obeys the coupled variational system

    dJ/dt =  P_ξξ K + P_ξx J,
    dK/dt = –P_xx J – P_ξx K,      J(0) = I,  K(0) = ∂ξ₀/∂q,

(not dJ/dt = P_ξx J alone, which would give J ≡ 1 for P = ξ² ± x).
det(J) = 0 signals a caustic; the uniform replacement there is Airy (fold)
or Pearcey (cusp).

References
----------
.. [1] Maslov, V. P. & Fedoriuk, M. V.  *Semi-Classical Approximation in
       Quantum Mechanics*, Reidel, 1981.
.. [2] Duistermaat, J. J.  "Oscillatory integrals, Lagrange immersions and
       unfolding of singularities", Comm. Pure Appl. Math. 27, 207–281, 1974.
.. [3] Berry, M. V. & Howls, C. J.  "High orders of the Weyl expansion for
       quantum billiards", Phys. Rev. E 50(5), 3577–3595, 1994.
.. [4] Ludwig, D.  "Uniform asymptotic expansions at a caustic",
       Comm. Pure Appl. Math. 19, 215–250, 1966.
.. [5] Kravtsov, Yu. A. & Orlov, Yu. I.  *Caustics, Catastrophes and Wave
       Fields*, Springer, 1999.
"""

from imports import *
from caustics import *
import numpy.typing as npt
import warnings


# ======================================================================
# ENHANCED WKB WITH CAUSTIC CORRECTIONS
# ======================================================================

# Half-width of the uniform patches, in the natural caustic units.
# The fold layer has thickness ε^(2/3); a window of 2 units covers the
# transition and is blended to zero at its edge, so the far field is left
# exactly equal to the standard WKB solution.
_AIRY_WINDOW = 2.0        # in units of ε^(2/3)
_PEARCEY_WINDOW = 2.0     # in units of ε^(1/2)


def wkb_approximation(
    symbol: Expr,
    initial_phase: Dict[str, Any],
    order: int = 1,
    domain: Optional[Union[Tuple[float, float],
                           Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    resolution: Union[int, Tuple[int, ...]] = 50,
    epsilon: float = 0.1,
    dimension: Optional[int] = None,
    caustic_correction: str = 'auto',
    caustic_threshold: float = 1e-3
) -> Dict[str, Any]:
    """
    Compute multidimensional WKB approximation (1D or 2D).

        u(x) ≈ exp(iS/ε) · [a₀ + ε·a₁ + ε²·a₂ + ...]

    Automatically detects dimension from initial_phase or uses `dimension`.

    Parameters
    ----------
    symbol : sympy.Expr
        Principal symbol p(x, ξ) for 1D or p(x, y, ξ, η) for 2D.
    initial_phase : dict
        Initial data on a curve/point:
        1D: keys 'x', 'S', 'p_x', optionally 'a' (dict or array);
        2D: keys 'x', 'y', 'S', 'p_x', 'p_y', optionally 'a'.
    order : int, default=1
        WKB order (0, 1, 2, 3, …).
    domain : tuple or None, default=None
        1D: (x_min, x_max); 2D: ((x_min, x_max), (y_min, y_max)).
        If None, inferred from the ray extent.
    resolution : int or tuple, default=50
        Grid resolution (single int or (nx, ny) for 2D).
    epsilon : float, default=0.1
        Semiclassical parameter.
    dimension : int or None, default=None
        Force dimension (1 or 2).  If None, auto-detect.
    caustic_correction : {'auto', 'maslov', 'airy', 'none'}, default='auto'
        Correction applied near the detected caustics.
    caustic_threshold : float, default=1e-3
        Forwarded to `RayCausticDetector`.  The geometric detector locates
        crossings from sign changes of det(J), so this value is only a
        compatibility knob; the physical selection is done by
        `_physical_caustics` (on-shell, in-domain, merged).

    Returns
    -------
    dict
        WKB solution with keys adapted to the dimension, plus
        'caustics' (physical, merged), 'caustic_events' (raw crossings),
        'u_standard' and 'maslov_phases' when a correction was applied.

    Examples
    --------
    >>> from sympy import symbols, sqrt
    >>> x, xi = symbols('x xi', real=True)
    >>> symbol = xi**2 + x**2
    >>> x0 = np.linspace(-2, 2, 20)
    >>> initial = {'x': x0, 'p_x': np.ones(20),
    ...            'S': 0.5*x0**2, 'a': np.exp(-x0**2)}
    >>> result = wkb_approximation(symbol, initial, order=2,
    ...                            epsilon=0.05, resolution=100)
    >>> plt.plot(result['x'], np.abs(result['u']))

    >>> x, y, xi, eta = symbols('x y xi eta', real=True)
    >>> theta = np.linspace(0, 2*np.pi, 30, endpoint=False)
    >>> initial = {'x': 0.5*np.cos(theta), 'y': 0.5*np.sin(theta),
    ...            'p_x': np.cos(theta), 'p_y': np.sin(theta),
    ...            'S': np.zeros(30), 'a': np.ones(30)}
    >>> result = wkb_approximation(xi**2 + eta**2 - 1.0, initial,
    ...                            order=1, epsilon=0.1, resolution=(80, 80))
    >>> plt.pcolormesh(result['x'], result['y'], np.abs(result['u']))
    """
    base_solution = _compute_base_wkb(symbol, initial_phase, order, domain,
                                      resolution, epsilon, dimension)

    # ------------------------------------------------------------------
    # Detect caustics: raw det(J) crossings -> physical, merged foci
    # ------------------------------------------------------------------
    caustics, raw_events = _physical_caustics(
        base_solution, epsilon, det_threshold=caustic_threshold
    )
    base_solution['caustic_events'] = raw_events

    if len(caustics) == 0:
        print("No caustics detected - using standard WKB")
        base_solution['caustic_correction'] = 'none'
        base_solution['caustics'] = []
        return base_solution

    print(f"\nApplying caustic corrections (mode: {caustic_correction})...")

    if base_solution['dimension'] == 1:
        corrected_solution = _apply_1d_caustic_corrections(
            base_solution, caustics, epsilon, caustic_correction
        )
    else:
        corrected_solution = _apply_2d_caustic_corrections(
            base_solution, caustics, epsilon, caustic_correction
        )

    corrected_solution['caustics'] = caustics
    corrected_solution['caustic_correction'] = caustic_correction
    print("Caustic corrections applied successfully")
    return corrected_solution


# ======================================================================
# ADAPTER: raw det(J) crossings  ->  physical caustics
# ======================================================================

def _caustic_in_domain(position: np.ndarray, domain, dimension: int) -> bool:
    """
    Test whether a caustic position lies inside the query domain.

    Parameters
    ----------
    position : ndarray, shape (dimension,)
        Interpolated caustic position.
    domain : tuple or None
        (lo, hi) in 1D, ((lo, hi), (lo, hi)) in 2D.
    dimension : int
        1 or 2.

    Returns
    -------
    bool
        True if the point is inside the domain (or if domain is None).
    """
    if domain is None:
        return True
    if dimension == 1:
        lo, hi = domain
        return bool(lo <= position[0] <= hi)
    return all(lo <= position[k] <= hi for k, (lo, hi) in enumerate(domain))


def _merge_scale(base_solution: Dict[str, Any], epsilon: float) -> float:
    """
    Distance below which two crossings are the same physical caustic.

    Parameters
    ----------
    base_solution : dict
        Output of `_compute_base_wkb`.
    epsilon : float
        Semiclassical parameter.

    Returns
    -------
    float
        max(ε^(2/3), grid spacing).  Two folds closer than the thickness of
        the Airy layer cannot be resolved by the grid and must be corrected
        once, not twice.
    """
    x = np.asarray(base_solution['x'])
    if base_solution['dimension'] == 1:
        h = abs(float(x[1] - x[0])) if x.size > 1 else 1.0
    else:
        y = np.asarray(base_solution['y'])
        hx = abs(float(x[1, 0] - x[0, 0])) if x.shape[0] > 1 else 1.0
        hy = abs(float(y[0, 1] - y[0, 0])) if y.shape[1] > 1 else 1.0
        h = max(hx, hy)
    return max(epsilon**(2.0/3.0), h)


def _crossing_sign(ray: Dict, dimension: int, t_cross: float) -> int:
    """
    Sign of d(det J)/dt at a crossing, read symmetrically around t_cross.

    Parameters
    ----------
    ray : dict
        Traced ray containing 't' and the stability entries.
    dimension : int
        1 or 2.
    t_cross : float
        Interpolated crossing time.

    Returns
    -------
    int
        +1 or -1 (never 0: a transverse crossing has a definite sign).

    Notes
    -----
    Reading `det_J[idx+1] - det_J[idx]` is unreliable when the detector has
    stepped over numerically-zero samples; sampling one step on either side
    of t_cross is robust.
    """
    t = np.asarray(ray['t'], dtype=float)
    if dimension == 1:
        J = np.asarray(ray['J'], dtype=float)
    else:
        J = (np.asarray(ray['J11'], dtype=float) * np.asarray(ray['J22'], dtype=float)
             - np.asarray(ray['J12'], dtype=float) * np.asarray(ray['J21'], dtype=float))
    h = (t[1] - t[0]) if t.size > 1 else 1.0
    a = np.interp(max(t_cross - h, t[0]), t, J)
    b = np.interp(min(t_cross + h, t[-1]), t, J)
    s = int(np.sign(b - a))
    return s if s != 0 else 1


def _physical_caustics(
    base_solution: Dict[str, Any],
    epsilon: float,
    det_threshold: float = 1e-3,
    cluster_tol: Optional[float] = None
) -> Tuple[List[Any], List[Any]]:
    """
    Turn the detector's raw per-ray crossings into physical caustics.

    Parameters
    ----------
    base_solution : dict
        Output of `_compute_base_wkb` (needs 'rays', 'domain', 'dimension',
        and optionally 'symbol', 'spatial_symbols', 'momentum_symbols').
    epsilon : float
        Semiclassical parameter (sets the merging scale).
    det_threshold : float, default=1e-3
        Forwarded to `RayCausticDetector`.
    cluster_tol : float or None, default=None
        Merging distance; None uses `max(ε^(2/3), grid spacing)`.

    Returns
    -------
    caustics : list of CausticEvent
        One event per physical focus: refined position, on-shell, inside the
        domain, merged, tagged 'A2' (a transverse zero of det J is a fold).
    raw_events : list of CausticEvent
        The unmodified detector output, kept for diagnostics.

    Notes
    -----
    A WKB ray must lie on the characteristic set {p = 0}.  Off-shell rays
    still focus, but at points that have nothing to do with the eikonal
    solution (for p = ξ² – x a ray with ξ₀² ≠ x₀ focuses at 2|x₀|, not at 0).
    Since p is conserved along the flow, the test is done on the exact
    initial sample, where it carries no interpolation error.

    If *no* ray is on-shell the whole bundle is kept: the caller is then
    using a general ray family rather than a WKB characteristic bundle, and
    silently returning nothing would be worse than a warning.
    """
    dim = base_solution['dimension']
    rays = base_solution['rays']
    domain = base_solution['domain']

    detector = RayCausticDetector(rays, dim, det_threshold=det_threshold)
    raw_events = detector.detect()
    if not raw_events:
        return [], []

    # ---- on-shell mask, evaluated on the exact initial data -------------
    symbol = base_solution.get('symbol', None)
    x_syms = base_solution.get('spatial_symbols', None)
    p_syms = base_solution.get('momentum_symbols', None)
    p_func = None
    if symbol is not None and x_syms and p_syms:
        try:
            p_func = lambdify(tuple(x_syms) + tuple(p_syms), symbol, 'numpy')
        except Exception:
            p_func = None

    on_shell = np.ones(len(rays), dtype=bool)
    if p_func is not None:
        for i, ray in enumerate(rays):
            try:
                if dim == 1:
                    args = (float(ray['x'][0]), float(ray['xi'][0]))
                else:
                    args = (float(ray['x'][0]), float(ray['y'][0]),
                            float(ray['xi'][0]), float(ray['eta'][0]))
                p0 = float(p_func(*args))
                scale = 1.0 + sum(abs(a) for a in args)
                on_shell[i] = abs(p0) <= 1e-8 * scale
            except Exception:
                on_shell[i] = True
        if not np.any(on_shell):
            warnings.warn("No ray satisfies p(x0, xi0) = 0; keeping the whole "
                          "bundle (non-characteristic initial data).", UserWarning)
            on_shell[:] = True

    # ---- refine, filter --------------------------------------------------
    events: List[Any] = []
    for ev in raw_events:
        i = ev.ray_idx
        if not on_shell[i]:
            continue
        ray = rays[i]
        t = np.asarray(ray['t'], dtype=float)
        tc = float(np.clip(ev.time, t[0], t[-1]))
        if dim == 1:
            pos = np.array([np.interp(tc, t, ray['x'])])
            mom = np.array([np.interp(tc, t, ray['xi'])])
        else:
            pos = np.array([np.interp(tc, t, ray['x']),
                            np.interp(tc, t, ray['y'])])
            mom = np.array([np.interp(tc, t, ray['xi']),
                            np.interp(tc, t, ray['eta'])])
        if not _caustic_in_domain(pos, domain, dim):
            continue
        events.append(CausticEvent(
            ray_idx=i,
            time=tc,
            time_idx=ev.time_idx,
            position=pos,
            momentum=mom,
            det_J=0.0,
            sign_change=_crossing_sign(ray, dim, tc),
            maslov_contribution=1,
            arnold_type="A2",       # transverse zero of det J = fold
        ))

    if not events:
        return [], raw_events

    # ---- merge coincident crossings into one focus -----------------------
    if cluster_tol is None:
        cluster_tol = _merge_scale(base_solution, epsilon)

    events.sort(key=lambda e: tuple(float(v) for v in e.position))
    clusters: List[List[Any]] = []
    for e in events:
        if clusters:
            centroid = np.mean([q.position for q in clusters[-1]], axis=0)
            if np.linalg.norm(e.position - centroid) <= cluster_tol:
                clusters[-1].append(e)
                continue
        clusters.append([e])

    caustics: List[Any] = []
    for c in clusters:
        caustics.append(CausticEvent(
            ray_idx=c[0].ray_idx,
            time=float(np.mean([e.time for e in c])),
            time_idx=c[0].time_idx,
            position=np.mean([e.position for e in c], axis=0),
            momentum=np.mean([e.momentum for e in c], axis=0),
            det_J=0.0,
            sign_change=c[0].sign_change,
            maslov_contribution=1,
            arnold_type="A2",
        ))

    n_raw = sum(1 for e in raw_events if on_shell[e.ray_idx])
    print(f"Caustics: {len(raw_events)} ray crossings -> "
          f"{n_raw} on-shell -> {len(caustics)} physical focus/foci")
    return caustics, raw_events


def _fold_orientation_1d(base_solution: Dict[str, Any],
                         caustic: Any, half: float) -> float:
    """
    Sign s such that z = s·(x – x_c)/ε^(2/3) oscillates on the lit side.

    Parameters
    ----------
    base_solution : dict
        Output of `_compute_base_wkb`.
    caustic : CausticEvent
        Physical caustic (position and momentum at the focus).
    half : float
        Half-width of the Airy window.

    Returns
    -------
    float
        +1 or -1.  Ai(z) oscillates for z < 0 and decays for z > 0, so the
        classically allowed side must map to z < 0.

    Notes
    -----
    Near a turning point p ≈ ½p_ξξ ξ² + p_x (x – x_c), hence
    ξ² = –2 p_x (x – x_c)/p_ξξ is real exactly when
    sign(p_x·p_ξξ)·(x – x_c) < 0.  If the symbol is unavailable or
    degenerate, the lit side is taken to be the one carrying more ray
    samples.
    """
    symbol = base_solution.get('symbol', None)
    x_syms = base_solution.get('spatial_symbols', None)
    p_syms = base_solution.get('momentum_symbols', None)

    if symbol is not None and x_syms and p_syms:
        try:
            subs = {x_syms[0]: float(caustic.position[0]),
                    p_syms[0]: float(caustic.momentum[0])}
            p_x = float(diff(symbol, x_syms[0]).subs(subs))
            p_xixi = float(diff(symbol, p_syms[0], 2).subs(subs))
            if abs(p_x) > 1e-12 and abs(p_xixi) > 1e-12:
                return float(np.sign(p_x * p_xixi))
        except Exception:
            pass

    xc = float(caustic.position[0])
    left = right = 0
    for ray in base_solution['rays']:
        xr = np.asarray(ray['x'], dtype=float)
        left += int(np.count_nonzero((xr > xc - half) & (xr < xc)))
        right += int(np.count_nonzero((xr > xc) & (xr < xc + half)))
    return 1.0 if left >= right else -1.0


def _apply_1d_caustic_corrections(
    base_solution: Dict[str, Any],
    caustics: List[Any],
    epsilon: float,
    mode: str
) -> Dict[str, Any]:
    """
    Apply caustic corrections in 1D (Maslov phase + local Airy patch).

    Parameters
    ----------
    base_solution : dict
        Output of `_compute_base_wkb`.
    caustics : list of CausticEvent
        Physical caustics, already filtered and merged.
    epsilon : float
        Semiclassical parameter.
    mode : {'none', 'maslov', 'airy', 'auto'}
        Correction to apply.

    Returns
    -------
    dict
        Copy of `base_solution` with 'u', 'u_standard', 'maslov_phases'.

    Notes
    -----
    * Maslov: one π/2 per *physical* caustic, not per ray crossing.
    * Airy: the patch lives in |x – x_c| < 2ε^(2/3), is oriented so that it
      oscillates on the lit side and decays on the shadow side, is matched
      to the WKB envelope at the lit edge (which reproduces the correct
      ε^(–1/6) enhancement at the focus), and is blended with a raised
      cosine that vanishes at the window edge.  Consequently the solution
      far from the caustic is *identical* to the standard WKB solution.
    """
    x = base_solution['x']
    S = base_solution['S']
    a_total = base_solution['a_total']

    u_corrected = np.copy(base_solution['u'])

    maslov_phases = np.zeros_like(x, dtype=float)
    for caustic in caustics:
        maslov_phases[x > caustic.position[0]] += np.pi / 2

    if mode == 'none':
        print("No caustic correction applied (mode: none)")
    elif mode in ('maslov', 'auto'):
        u_corrected = a_total * np.exp(1j * (S / epsilon + maslov_phases))
        print(f"Applied Maslov correction: {len(caustics)} caustic(s)")

    if mode in ('airy', 'auto'):
        scale_z = epsilon**(2.0/3.0)
        half = _AIRY_WINDOW * scale_z
        # envelope of Ai(-Z) for Z >> 1 is π^(-1/2) Z^(-1/4)
        env_edge = np.pi**(-0.5) * _AIRY_WINDOW**(-0.25)
        amax = float(np.max(np.abs(a_total))) if a_total.size else 1.0

        for caustic in caustics:
            xc = float(caustic.position[0])
            s = _fold_orientation_1d(base_solution, caustic, half)
            d = x - xc
            mask = np.abs(d) < half
            if not np.any(mask):
                continue

            Ai = airy(s * d[mask] / scale_z)[0]

            i_edge = int(np.argmin(np.abs(x - (xc - s * half))))
            a_edge = float(np.abs(a_total[i_edge]))
            if a_edge < 1e-8 * max(amax, 1.0):
                a_edge = amax if amax > 0 else 1.0
            amp = a_edge / env_edge

            patch = amp * Ai * np.exp(1j * (S[mask] / epsilon + maslov_phases[mask]))
            w = 0.5 * (1.0 + np.cos(np.pi * d[mask] / half))   # 1 centre, 0 edge
            u_corrected[mask] = (1.0 - w) * u_corrected[mask] + w * patch

        print(f"Applied Airy corrections near {len(caustics)} fold caustic(s)")

    result = base_solution.copy()
    result['u'] = u_corrected
    result['u_standard'] = base_solution['u']
    result['maslov_phases'] = maslov_phases
    return result


def _fold_normal_2d(base_solution: Dict[str, Any],
                    caustic: Any) -> Tuple[float, float]:
    """
    Unit normal to a 2D fold caustic at the event.

    Parameters
    ----------
    base_solution : dict
        Output of `_compute_base_wkb`.
    caustic : CausticEvent
        Physical caustic; `ray_idx` and `time_idx` locate the ray sample.

    Returns
    -------
    (nx, ny) : tuple of float
        Unit vector normal to the caustic.

    Notes
    -----
    The caustic is the envelope of the rays, so the ray direction
    ẋ = ∂p/∂ξ is tangent to it; the normal is its perpendicular.  The Airy
    argument must be measured along that normal, not along the radial
    distance to the caustic point.
    """
    ray = base_solution['rays'][caustic.ray_idx]
    t = np.asarray(ray['t'], dtype=float)
    k = int(np.clip(caustic.time_idx, 1, len(t) - 2))
    dt = t[k + 1] - t[k - 1]
    if dt <= 0:
        return 1.0, 0.0
    vx = (float(ray['x'][k + 1]) - float(ray['x'][k - 1])) / dt
    vy = (float(ray['y'][k + 1]) - float(ray['y'][k - 1])) / dt
    n = np.hypot(vx, vy)
    if n < 1e-12:
        return 1.0, 0.0
    return -vy / n, vx / n


def _apply_2d_caustic_corrections(
    base_solution: Dict[str, Any],
    caustics: List[Any],
    epsilon: float,
    mode: str
) -> Dict[str, Any]:
    """
    Apply caustic corrections in 2D (Airy for folds, Pearcey for cusps).

    Parameters
    ----------
    base_solution : dict
        Output of `_compute_base_wkb`.
    caustics : list of CausticEvent
        Physical caustics with `arnold_type` in {'A2', 'A3'}.
    epsilon : float
        Semiclassical parameter.
    mode : {'none', 'maslov', 'airy', 'auto'}
        Correction to apply.

    Returns
    -------
    dict
        Copy of `base_solution` with 'u', 'u_standard', 'maslov_phases'.

    Notes
    -----
    The geometric detector only produces transverse zeros of det(J), i.e.
    folds ('A2').  The Pearcey branch is used when a caller supplies events
    tagged 'A3' (e.g. from `detect_catastrophes`).  Both patches are local
    and blended to zero at the window edge, leaving the far field equal to
    the standard WKB solution.
    """
    X = base_solution['x']
    Y = base_solution['y']
    S = base_solution['S']
    a_total = base_solution['a_total']

    u_corrected = np.copy(base_solution['u'])
    maslov_phases = np.zeros_like(X, dtype=float)

    result = base_solution.copy()
    result['u_standard'] = base_solution['u']

    if mode == 'none':
        print("No caustic correction applied (mode: none)")
        result['u'] = u_corrected
        result['maslov_phases'] = maslov_phases
        return result

    n_fold = n_cusp = 0
    env_edge = np.pi**(-0.5) * _AIRY_WINDOW**(-0.25)
    amax = float(np.max(np.abs(a_total))) if a_total.size else 1.0

    for caustic in caustics:
        xc, yc = float(caustic.position[0]), float(caustic.position[1])
        ctype = getattr(caustic, 'arnold_type', 'A2')
        nx, ny = _fold_normal_2d(base_solution, caustic)
        tx, ty = -ny, nx

        half = (_PEARCEY_WINDOW * epsilon**0.5 if ctype == 'A3'
                else _AIRY_WINDOW * epsilon**(2.0/3.0))

        dx, dy = X - xc, Y - yc
        r = np.hypot(dx, dy)
        mask = r < half
        if not np.any(mask):
            continue

        zeta = dx * nx + dy * ny          # normal displacement
        tau = dx * tx + dy * ty           # tangential displacement

        # lit side = the side carrying more ray samples
        side = 0.0
        for ray in base_solution['rays']:
            rx = np.asarray(ray['x'], dtype=float) - xc
            ry = np.asarray(ray['y'], dtype=float) - yc
            m = np.hypot(rx, ry) < half
            side += float(np.sum(np.sign(rx[m] * nx + ry[m] * ny)))
        s = -1.0 if side > 0 else 1.0

        if mode in ('maslov', 'auto'):
            maslov_phases[s * (dx * nx + dy * ny) > 0] += np.pi / 2

        if ctype == 'A3':
            P = CausticFunctions.pearcey_grid(
                s * zeta[mask] / epsilon**0.5,
                tau[mask] / epsilon**0.75
            )
            ring = r[mask] > 0.8 * half
            num = np.sqrt(np.mean(np.abs(a_total[mask][ring])**2)) if np.any(ring) else amax
            den = np.sqrt(np.mean(np.abs(P[ring])**2)) if np.any(ring) else 1.0
            amp = num / max(den, 1e-12)
            patch = amp * P * np.exp(1j * S[mask] / epsilon)
            n_cusp += 1
        else:
            Ai = airy(s * zeta[mask] / epsilon**(2.0/3.0))[0]
            xe, ye = xc - s * half * nx, yc - s * half * ny
            ix = int(np.argmin(np.abs(X[:, 0] - xe)))
            iy = int(np.argmin(np.abs(Y[0, :] - ye)))
            a_edge = float(np.abs(a_total[ix, iy]))
            if a_edge < 1e-8 * max(amax, 1.0):
                a_edge = amax if amax > 0 else 1.0
            patch = (a_edge / env_edge) * Ai * np.exp(1j * S[mask] / epsilon)
            n_fold += 1

        w = 0.5 * (1.0 + np.cos(np.pi * r[mask] / half))
        u_corrected[mask] = (1.0 - w) * u_corrected[mask] + w * patch

    if mode in ('maslov', 'auto'):
        # re-apply the phase everywhere, then let the patches override locally
        base_phase = a_total * np.exp(1j * (S / epsilon + maslov_phases))
        keep = np.ones_like(X, dtype=bool)
        for caustic in caustics:
            xc, yc = float(caustic.position[0]), float(caustic.position[1])
            half = (_PEARCEY_WINDOW * epsilon**0.5
                    if getattr(caustic, 'arnold_type', 'A2') == 'A3'
                    else _AIRY_WINDOW * epsilon**(2.0/3.0))
            keep &= np.hypot(X - xc, Y - yc) >= half
        u_corrected[keep] = base_phase[keep]
        print(f"Applied Maslov correction: {len(caustics)} caustic(s)")

    print(f"Applied corrections to {len(caustics)} caustic(s)")
    print(f"  Fold (Airy): {n_fold}")
    print(f"  Cusp (Pearcey): {n_cusp}")

    result['u'] = u_corrected
    result['maslov_phases'] = maslov_phases
    return result


# ======================================================================
# BASE WKB SOLUTION
# ======================================================================

def _compute_base_wkb(
    symbol: Expr,
    initial_phase: Dict[str, Any],
    order: int = 1,
    domain: Optional[Union[Tuple[float, float],
                           Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    resolution: Union[int, Tuple[int, ...]] = 50,
    epsilon: float = 0.1,
    dimension: Optional[int] = None
) -> Dict[str, Any]:
    """
    Compute the multidimensional WKB approximation without caustic correction.

    Constructs an asymptotic solution of a pseudo-differential equation as an
    oscillatory phase multiplied by a slowly varying amplitude:

        u(x, ε) = exp(iS(x)/ε) · Σₖ₌₀ⁿ εᵏ aₖ(x)

    where S is the eikonal, aₖ are transport amplitudes and ε is the small
    parameter.  Bicharacteristic rays are traced with Hamilton's equations
    and the transport equations are solved along them.

    Supports 1D and 2D spatial domains and multi-order corrections (0…3+).

    The variational system is co-integrated with each ray:

        dJ/dt =  P_ξξ K + P_ξx J,      J(0) = I,
        dK/dt = –P_xx J – P_ξx K,      K(0) = ∂ξ₀/∂q,

    with J = ∂x(t)/∂q and K = ∂ξ(t)/∂q.  det(J) → 0 signals a caustic; the
    ray dict exposes J11 (and J12, J21, J22 in 2D) for `RayCausticDetector`.
    Note that dJ/dt = P_ξx·J alone is *not* the variational equation: for
    P = ξ² ± x it would give J ≡ 1 and no caustic would ever be found.

    Mathematical framework
    ----------------------
    1. Eikonal equation (phase):        p(x, ∇S(x)) = 0
    2. Transport equations (amplitude):
           ∇ₓp·∇a₀ + ½ a₀ ∇_ξ·∇ₓp = 0   (order 0), and higher orders.
    3. Rays:  dx/dt = ∂p/∂ξ,  dξ/dt = –∂p/∂x,  dS/dt = ξ·∂p/∂ξ – p.

    Parameters
    ----------
    symbol : sympy.Expr
        Principal symbol p(x, ξ) in 1D or p(x, y, ξ, η) in 2D.  Examples:
        Schrödinger ξ² + V(x), wave ξ² + η² – ω², Helmholtz ξ² – k²(x).
    initial_phase : dict
        Required keys (1D): 'x', 'p_x', 'S';  (2D): 'x', 'y', 'p_x', 'p_y', 'S'.
        Optional 'a': array (interpreted as a₀) or dict {0: a₀, 1: a₁, …}.
        Missing orders default to zero (a₀ defaults to ones if 'a' absent).
    order : int, default=1
        Maximum order of the asymptotic expansion.
    domain : tuple or None, default=None
        (x_min, x_max) in 1D, ((x_min, x_max), (y_min, y_max)) in 2D.
        If None, determined from the ray extent with a 10% margin.
    resolution : int or tuple, default=50
        Grid resolution; int or (nx, ny) in 2D.
    epsilon : float, default=0.1
        Semiclassical parameter; accurate for ε → 0 (typical 0.01–0.5).
    dimension : int or None, default=None
        1 or 2; if None, auto-detected from the presence of 'y' and 'p_y'.

    Returns
    -------
    dict
        'u', 'S', 'a' (dict of orders), 'a_total', 'x' [, 'y'],
        'rays' (list of dicts with 't', 'x', ['y'], 'xi', ['eta'], 'S',
        'a0'…, 'J11'…, 'J'), 'n_rays', 'dimension', 'order', 'epsilon',
        'domain', and the symbolic data 'symbol', 'spatial_symbols',
        'momentum_symbols' used downstream by the caustic adapter.

    Raises
    ------
    ValueError
        If dimension is not 1 or 2, required keys are missing, or array
        lengths are inconsistent.
    RuntimeError
        If all rays fail to integrate.

    Notes
    -----
    * Validity: asymptotic in ε → 0; near caustics the raw ansatz diverges
      and must be corrected (see `wkb_approximation`).
    * Turning points are handled by the local Airy patch of
      `_apply_1d_caustic_corrections`.
    * Interpolation from discrete rays onto a regular grid is single-valued:
      where several ray arrivals share the same x, the grid keeps one
      branch.  A true multi-branch sum requires the uniform approximation.
    * Numerics: `solve_ivp` (RK45, rtol=1e-6, atol=1e-9), t ∈ [0, 5],
      100 samples per ray, all rays integrated in one vectorised batch.
    * Complexity: O(n_rays × n_steps × n_derivatives) for tracing,
      O(n_rays × n_steps × resolution^dim) for interpolation.

    References
    ----------
    .. [1] Maslov, V. P. & Fedoriuk, M. V. (1981). *Semi-Classical
           Approximation in Quantum Mechanics*. Springer.
    .. [2] Ralston, J. (1982). "Gaussian beams and the propagation of
           singularities". Studies in PDE, MAA Studies in Mathematics 23.
    .. [3] Hörmander, L. (1985). *The Analysis of Linear Partial
           Differential Operators III*. Springer.

    See Also
    --------
    scipy.integrate.solve_ivp : ODE solver used for ray tracing.
    scipy.interpolate.griddata : 2D scattered interpolation.
    """
    # ==================================================================
    # DETECT DIMENSION
    # ==================================================================
    if dimension is None:
        has_y = 'y' in initial_phase and 'p_y' in initial_phase
        dimension = 2 if has_y else 1
    if dimension not in [1, 2]:
        raise ValueError(f"Dimension must be 1 or 2, got {dimension}")

    print(f"WKB approximation in {dimension}D (order {order})")

    # ==================================================================
    # SETUP SYMBOLIC VARIABLES
    # ==================================================================
    if dimension == 1:
        x = symbols('x', real=True)
        xi = symbols('xi', real=True)
        spatial_vars = [x]
        momentum_vars = [xi]
        spatial_symbols = (x,)
        momentum_symbols = (xi,)
        all_vars = (x, xi)
    else:
        x, y = symbols('x y', real=True)
        xi, eta = symbols('xi eta', real=True)
        spatial_vars = [x, y]
        momentum_vars = [xi, eta]
        spatial_symbols = (x, y)
        momentum_symbols = (xi, eta)
        all_vars = (x, y, xi, eta)

    # ==================================================================
    # VALIDATE AND EXTRACT INITIAL DATA
    # ==================================================================
    required_keys_1d = ['x', 'S', 'p_x']
    required_keys_2d = ['x', 'y', 'S', 'p_x', 'p_y']
    required_keys = required_keys_2d if dimension == 2 else required_keys_1d
    if not all(k in initial_phase for k in required_keys):
        raise ValueError(f"initial_phase must contain: {required_keys}")

    x_init = np.asarray(initial_phase['x'])
    n_rays = len(x_init)
    if dimension == 2:
        y_init = np.asarray(initial_phase['y'])
        if len(y_init) != n_rays:
            raise ValueError("x and y must have same length")

    S_init = np.asarray(initial_phase['S'])
    px_init = np.asarray(initial_phase['p_x'])
    if dimension == 2:
        py_init = np.asarray(initial_phase['p_y'])

    a_init = {}
    if 'a' in initial_phase:
        if isinstance(initial_phase['a'], dict):
            for k, v in initial_phase['a'].items():
                a_init[k] = np.asarray(v)
        else:
            a_init[0] = np.asarray(initial_phase['a'])
    else:
        a_init[0] = np.ones(n_rays)

    for k in range(order + 1):
        if k not in a_init:
            a_init[k] = np.zeros(n_rays)

    # ==================================================================
    # COMPUTE SYMBOLIC DERIVATIVES
    # ==================================================================
    print("Computing symbolic derivatives...")
    derivatives = {}

    # First derivatives (Hamilton equations)
    for mom_var in momentum_vars:
        derivatives[f'dp_d{mom_var.name}'] = diff(symbol, mom_var)
    for space_var in spatial_vars:
        derivatives[f'dp_d{space_var.name}'] = diff(symbol, space_var)

    # Second derivatives (transport equations)
    for mom_var in momentum_vars:
        derivatives[f'd2p_d{mom_var.name}2'] = diff(symbol, mom_var, 2)
    for space_var in spatial_vars:
        for mom_var in momentum_vars:
            derivatives[f'd2p_d{mom_var.name}d{space_var.name}'] = \
                diff(diff(symbol, mom_var), space_var)
    if len(momentum_vars) == 2:
        derivatives['d2p_dxideta'] = diff(diff(symbol, momentum_vars[0]),
                                          momentum_vars[1])

    # ----------------------------------------------------------------
    # STABILITY MATRIX: variational equations of the Hamiltonian flow
    #
    # J = dx(t)/dq, K = dxi(t)/dq, q parametrising the initial curve:
    #
    #   dJ/dt =  (d2p/dxi2) K + (d2p/dxi/dx) J
    #   dK/dt = -(d2p/dx2)  J - (d2p/dxi/dx) K
    #
    # Only the POSITION block J is needed for caustic detection, but K
    # must be integrated too so that J evolves through the p_xixi·K term.
    # ----------------------------------------------------------------
    for space_var in spatial_vars:
        derivatives[f'd2p_d{space_var.name}2'] = diff(symbol, space_var, 2)

    if dimension == 2:
        derivatives['d2p_dxidy'] = diff(diff(symbol, xi), y)
        derivatives['d2p_detadx'] = diff(diff(symbol, eta), x)
        derivatives['d2p_dxy'] = diff(diff(symbol, x), y)

    # Third derivatives (higher-order corrections)
    if order >= 2:
        for mom_var in momentum_vars:
            derivatives[f'd3p_d{mom_var.name}3'] = diff(symbol, mom_var, 3)
        if dimension == 2:
            derivatives['d3p_dxi2deta'] = diff(diff(symbol, xi, 2), eta)
            derivatives['d3p_dxideta2'] = diff(diff(symbol, xi), eta, 2)
            derivatives['d3p_dxi2dx'] = diff(diff(symbol, xi, 2), x)
            derivatives['d3p_deta2dy'] = diff(diff(symbol, eta, 2), y)

    print(f"Lambdifying {len(derivatives)} derivatives...")
    funcs = {}
    for name, expr in derivatives.items():
        funcs[name] = lambdify(all_vars, expr, 'numpy')
    funcs['p'] = lambdify(all_vars, symbol, 'numpy')

    # ==================================================================
    # HELPER FUNCTIONS FOR DERIVATIVES EVALUATION
    # ==================================================================
    def eval_func(name, *args):
        """Safely evaluate a derivative, handling dimension differences."""
        if name in funcs:
            return funcs[name](*args)
        return 0.0

    def compute_geometric_spreading(*args):
        """Divergence of the momentum gradient: p_xixi (1D) or p_xixi+p_etaeta (2D)."""
        if dimension == 1:
            return eval_func('d2p_dxi2', *args)
        return eval_func('d2p_dxi2', *args) + eval_func('d2p_deta2', *args)

    def compute_spatial_momentum_coupling(*args):
        """∇_x·∇_ξ p: p_xidx (1D) or p_xidx + p_etady (2D)."""
        if dimension == 1:
            return eval_func('d2p_dxidx', *args)
        return eval_func('d2p_dxidx', *args) + eval_func('d2p_detady', *args)

    # ==================================================================
    # STATE VECTOR LAYOUT
    # ==================================================================
    #
    # 1D: [x, xi, S, J11, K11, a0, a1, ...]
    #      0   1  2   3    4    5   6
    #
    # 2D: [x, y, xi, eta, S, J11,J12,J21,J22, K11,K12,K21,K22, a0, a1, ...]
    #      0  1   2   3   4   5   6   7   8    9  10  11  12   13  14
    #
    # Jij = dx_i(t)/dq_j,  Kij = dxi_i(t)/dq_j
    # ==================================================================
    if dimension == 1:
        idx_x, idx_xi, idx_S = 0, 1, 2
        idx_J11 = 3
        idx_K11 = 4
        idx_a_start = 5
    else:
        idx_x, idx_y, idx_xi, idx_eta, idx_S = 0, 1, 2, 3, 4
        idx_J11, idx_J12, idx_J21, idx_J22 = 5, 6, 7, 8
        idx_K11, idx_K12, idx_K21, idx_K22 = 9, 10, 11, 12
        idx_a_start = 13

    idx_a = {k: idx_a_start + k for k in range(order + 1)}

    # ==================================================================
    # RAY TRACING — vectorised batch integration
    # ==================================================================
    print(f"Ray tracing {n_rays} rays (vectorised batch)...")
    tmax = 5.0
    n_steps_per_ray = 100

    if dimension == 1:
        ns = idx_a_start + order + 1
        Z0 = np.zeros((n_rays, ns))
        Z0[:, idx_x] = x_init
        Z0[:, idx_xi] = px_init
        Z0[:, idx_S] = S_init
        Z0[:, idx_J11] = 1.0
        if n_rays > 1:
            dpx = np.empty(n_rays)
            dx_ = np.empty(n_rays)
            dpx[1:-1] = px_init[2:] - px_init[:-2]
            dx_[1:-1] = x_init[2:] - x_init[:-2]
            dpx[0] = px_init[1] - px_init[0]
            dx_[0] = x_init[1] - x_init[0]
            dpx[-1] = px_init[-1] - px_init[-2]
            dx_[-1] = x_init[-1] - x_init[-2]
            with np.errstate(invalid='ignore', divide='ignore'):
                Z0[:, idx_K11] = np.where(dx_ != 0, dpx / dx_, 0.0)
        for k in range(order + 1):
            Z0[:, idx_a[k]] = a_init[k]
    else:
        ns = idx_a_start + order + 1
        Z0 = np.zeros((n_rays, ns))
        Z0[:, idx_x] = x_init
        Z0[:, idx_y] = y_init
        Z0[:, idx_xi] = px_init
        Z0[:, idx_eta] = py_init
        Z0[:, idx_S] = S_init
        Z0[:, idx_J11] = 1.0
        Z0[:, idx_J22] = 1.0
        if n_rays > 1:
            dpx0 = np.empty(n_rays); dpy0 = np.empty(n_rays)
            dx0 = np.empty(n_rays);  dy0 = np.empty(n_rays)
            for arr_in, arr_out in [(px_init, dpx0), (py_init, dpy0),
                                    (x_init, dx0), (y_init, dy0)]:
                arr_out[1:-1] = arr_in[2:] - arr_in[:-2]
                arr_out[0] = arr_in[1] - arr_in[0]
                arr_out[-1] = arr_in[-1] - arr_in[-2]
            arc = np.hypot(dx0, dy0)
            m = arc > 1e-14
            Z0[m, idx_K11] = dpx0[m] / arc[m]
            Z0[m, idx_K21] = dpy0[m] / arc[m]
        for k in range(order + 1):
            Z0[:, idx_a[k]] = a_init[k]

    # ------------------------------------------------------------------
    # Vectorised ODE right-hand side
    # ------------------------------------------------------------------
    def ray_ode_batch(t, z_flat):
        Z = z_flat.reshape(n_rays, ns)

        if dimension == 1:
            xv = Z[:, idx_x]; xiv = Z[:, idx_xi]
            args_ = (xv, xiv)

            dxdt = eval_func('dp_dxi', *args_)
            dxidt = -eval_func('dp_dx', *args_)
            dSdt = xiv * dxdt - eval_func('p', *args_)

            pxixi = eval_func('d2p_dxi2', *args_)
            pxxi = eval_func('d2p_dxidx', *args_)
            pxx = eval_func('d2p_dx2', *args_)

            Jv = Z[:, idx_J11]; Kv = Z[:, idx_K11]
            dJdt = pxixi * Kv + pxxi * Jv
            dKdt = -pxx * Jv - pxxi * Kv

            geom = pxixi
            coupling = pxxi

            dZ = np.empty_like(Z)
            dZ[:, idx_x] = dxdt
            dZ[:, idx_xi] = dxidt
            dZ[:, idx_S] = dSdt
            dZ[:, idx_J11] = dJdt
            dZ[:, idx_K11] = dKdt

            a0v = Z[:, idx_a[0]]
            dZ[:, idx_a[0]] = -0.5 * a0v * geom
            if order >= 1:
                a1v = Z[:, idx_a[1]]
                dZ[:, idx_a[1]] = -0.5 * a1v * geom - 0.5 * a0v * coupling
            if order >= 2:
                a2v = Z[:, idx_a[2]]
                d3 = eval_func('d3p_dxi3', *args_)
                dZ[:, idx_a[2]] = (-0.5 * a2v * geom - 0.125 * a0v * d3 * dxidt
                                   - 0.25 * Z[:, idx_a[1]] * coupling)
            if order >= 3:
                a3v = Z[:, idx_a[3]]
                d3 = eval_func('d3p_dxi3', *args_)
                dZ[:, idx_a[3]] = -0.5 * a3v * geom - 0.1 * Z[:, idx_a[1]] * d3 * dxidt

        else:
            xv = Z[:, idx_x];   yv = Z[:, idx_y]
            xiv = Z[:, idx_xi]; etav = Z[:, idx_eta]
            args_ = (xv, yv, xiv, etav)

            dxdt = eval_func('dp_dxi', *args_)
            dydt = eval_func('dp_deta', *args_)
            dxidt = -eval_func('dp_dx', *args_)
            detadt = -eval_func('dp_dy', *args_)
            dSdt = xiv * dxdt + etav * dydt - eval_func('p', *args_)

            pxx = eval_func('d2p_dx2', *args_)
            pyy = eval_func('d2p_dy2', *args_)
            pxy = eval_func('d2p_dxy', *args_)
            pxix = eval_func('d2p_dxidx', *args_)
            pxiy = eval_func('d2p_dxidy', *args_)
            petax = eval_func('d2p_detadx', *args_)
            petay = eval_func('d2p_detady', *args_)
            pxixi = eval_func('d2p_dxi2', *args_)
            petapeta = eval_func('d2p_deta2', *args_)
            pxipeta = eval_func('d2p_dxideta', *args_)

            J11 = Z[:, idx_J11]; J12 = Z[:, idx_J12]
            J21 = Z[:, idx_J21]; J22 = Z[:, idx_J22]
            K11 = Z[:, idx_K11]; K12 = Z[:, idx_K12]
            K21 = Z[:, idx_K21]; K22 = Z[:, idx_K22]

            dZ = np.empty_like(Z)
            dZ[:, idx_x] = dxdt;   dZ[:, idx_y] = dydt
            dZ[:, idx_xi] = dxidt; dZ[:, idx_eta] = detadt
            dZ[:, idx_S] = dSdt

            dZ[:, idx_J11] = pxixi*K11 + pxipeta*K21 + pxix*J11 + pxiy*J21
            dZ[:, idx_J12] = pxixi*K12 + pxipeta*K22 + pxix*J12 + pxiy*J22
            dZ[:, idx_J21] = pxipeta*K11 + petapeta*K21 + petax*J11 + petay*J21
            dZ[:, idx_J22] = pxipeta*K12 + petapeta*K22 + petax*J12 + petay*J22

            dZ[:, idx_K11] = -(pxx*J11 + pxy*J21) - (pxix*K11 + petax*K21)
            dZ[:, idx_K12] = -(pxx*J12 + pxy*J22) - (pxix*K12 + petax*K22)
            dZ[:, idx_K21] = -(pxy*J11 + pyy*J21) - (pxiy*K11 + petay*K21)
            dZ[:, idx_K22] = -(pxy*J12 + pyy*J22) - (pxiy*K12 + petay*K22)

            geom = pxixi + petapeta
            coupling = pxix + petay

            a0v = Z[:, idx_a[0]]
            dZ[:, idx_a[0]] = -0.5 * a0v * geom
            if order >= 1:
                a1v = Z[:, idx_a[1]]
                cross = eval_func('d2p_dxideta', *args_)
                dZ[:, idx_a[1]] = (-0.5 * a1v * geom - 0.5 * a0v * coupling
                                   - 0.25 * a0v * cross * (dxidt + detadt))
            if order >= 2:
                a2v = Z[:, idx_a[2]]
                d3xi = eval_func('d3p_dxi3', *args_)
                d3eta = eval_func('d3p_deta3', *args_)
                d3mix1 = eval_func('d3p_dxi2deta', *args_)
                d3mix2 = eval_func('d3p_dxideta2', *args_)
                correction = (d3xi * dxidt + d3eta * detadt
                              + d3mix1 * (dxidt + detadt)
                              + d3mix2 * (dxidt + detadt))
                dZ[:, idx_a[2]] = (-0.5 * a2v * geom - 0.125 * a0v * correction
                                   - 0.25 * Z[:, idx_a[1]] * coupling)
            if order >= 3:
                a3v = Z[:, idx_a[3]]
                d3t = eval_func('d3p_dxi3', *args_) + eval_func('d3p_deta3', *args_)
                dZ[:, idx_a[3]] = (-0.5 * a3v * geom
                                   - 0.1 * Z[:, idx_a[1]] * d3t * (dxidt + detadt))

        return dZ.ravel()

    # ------------------------------------------------------------------
    # Single solve_ivp integrating all rays at once
    # ------------------------------------------------------------------
    sol = solve_ivp(
        ray_ode_batch,
        (0, tmax),
        Z0.ravel(),
        method='RK45',
        t_eval=np.linspace(0, tmax, n_steps_per_ray),
        rtol=1e-6,
        atol=1e-9
    )
    if not sol.success:
        print(f"Warning: batch ray integration: {sol.message}")

    Y = sol.y.reshape(n_rays, ns, -1)
    rays = []
    for i in range(n_rays):
        rd = {'t': sol.t}
        if dimension == 1:
            rd['x'] = Y[i, idx_x, :]
            rd['xi'] = Y[i, idx_xi, :]
            rd['S'] = Y[i, idx_S, :]
            J11 = Y[i, idx_J11, :]
            rd['J11'] = J11
            rd['J'] = J11
        else:
            rd['x'] = Y[i, idx_x, :];   rd['y'] = Y[i, idx_y, :]
            rd['xi'] = Y[i, idx_xi, :]; rd['eta'] = Y[i, idx_eta, :]
            rd['S'] = Y[i, idx_S, :]
            J11 = Y[i, idx_J11, :]; J12 = Y[i, idx_J12, :]
            J21 = Y[i, idx_J21, :]; J22 = Y[i, idx_J22, :]
            rd['J11'] = J11; rd['J12'] = J12
            rd['J21'] = J21; rd['J22'] = J22
            rd['J'] = J11 * J22 - J12 * J21
        for k in range(order + 1):
            rd[f'a{k}'] = Y[i, idx_a[k], :]
        rays.append(rd)

    print(f"Successfully traced {len(rays)} rays")

    # ==================================================================
    # INTERPOLATION ONTO REGULAR GRID
    # ==================================================================
    print("Interpolating solution onto grid...")

    if domain is None:
        x_all = np.concatenate([ray['x'] for ray in rays])
        x_min, x_max = x_all.min(), x_all.max()
        margin = 0.1 * (x_max - x_min)
        if dimension == 1:
            domain = (x_min - margin, x_max + margin)
        else:
            y_all = np.concatenate([ray['y'] for ray in rays])
            y_min, y_max = y_all.min(), y_all.max()
            margin_y = 0.1 * (y_max - y_min)
            domain = ((x_min - margin, x_max + margin),
                      (y_min - margin_y, y_max + margin_y))

    if dimension == 1:
        if isinstance(resolution, tuple):
            resolution = resolution[0]
        x_grid = np.linspace(domain[0], domain[1], resolution)

        x_points = np.concatenate([ray['x'] for ray in rays])
        S_points = np.concatenate([ray['S'] for ray in rays])
        a_points = {k: np.concatenate([ray[f'a{k}'] for ray in rays])
                    for k in range(order + 1)}

        sort_idx = np.argsort(x_points)
        x_points = x_points[sort_idx]
        S_points = S_points[sort_idx]
        for k in range(order + 1):
            a_points[k] = a_points[k][sort_idx]

        S_grid = interp1d(x_points, S_points, kind='linear',
                          bounds_error=False, fill_value=0.0)(x_grid)
        a_grids = {}
        for k in range(order + 1):
            a_grids[k] = interp1d(x_points, a_points[k], kind='linear',
                                  bounds_error=False, fill_value=0.0)(x_grid)
        grid_coords = {'x': x_grid}

    else:
        if isinstance(resolution, int):
            nx = ny = resolution
        else:
            nx, ny = resolution
        (x_min, x_max), (y_min, y_max) = domain
        x_grid = np.linspace(x_min, x_max, nx)
        y_grid = np.linspace(y_min, y_max, ny)
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid, indexing='ij')

        x_points = []; y_points = []; S_points = []
        a_points = {k: [] for k in range(order + 1)}
        for ray in rays:
            x_points.extend(ray['x'])
            y_points.extend(ray['y'])
            S_points.extend(ray['S'])
            for k in range(order + 1):
                a_points[k].extend(ray[f'a{k}'])
        points = np.column_stack([x_points, y_points])

        if np.std(y_points) < 1e-12:
            S_grid = np.interp(X_grid[:, 0], x_points, S_points)
            S_grid = np.tile(S_grid[:, None], (1, Y_grid.shape[1]))
        else:
            S_grid = griddata(points, S_points, (X_grid, Y_grid),
                              method='linear', fill_value=0.0, rescale=True)
        S_grid = np.nan_to_num(S_grid, nan=0.0)

        # Independent amplitude interpolations — run in parallel with threads.
        a_grids = {}

        def _interp_order(k):
            arr = griddata(points, a_points[k], (X_grid, Y_grid),
                           method='linear', fill_value=0.0)
            return k, np.nan_to_num(arr, nan=0.0)

        with ThreadPoolExecutor() as _pool:
            for k, arr in _pool.map(_interp_order, range(order + 1)):
                a_grids[k] = arr

        grid_coords = {'x': X_grid, 'y': Y_grid}

    # ==================================================================
    # CONSTRUCT WKB SOLUTION
    # ==================================================================
    phase_factor = np.exp(1j * S_grid / epsilon)

    a_total = np.zeros_like(a_grids[0], dtype=complex)
    epsilon_power = 1.0
    for k in range(order + 1):
        a_total += epsilon_power * a_grids[k]
        epsilon_power *= epsilon
        print(f"  Order {k}: max|a_{k}| = {np.max(np.abs(a_grids[k])):.6f}")

    u_grid = phase_factor * a_total
    print(f"\nWKB solution computed (order {order}, dim={dimension})")
    print(f"Max |u| = {np.max(np.abs(u_grid)):.6f}")

    # ==================================================================
    # RETURN RESULTS
    # ==================================================================
    result = {
        'dimension': dimension,
        'order': order,
        'epsilon': epsilon,
        'domain': domain,
        'S': S_grid,
        'a': a_grids,
        'a_total': a_total,
        'u': u_grid,
        'rays': rays,
        'n_rays': len(rays),
        'symbol': symbol,
        'spatial_symbols': spatial_symbols,
        'momentum_symbols': momentum_symbols,
    }
    result.update(grid_coords)
    return result


# ======================================================================
# ORDER COMPARISON
# ======================================================================

def compare_orders(
    symbol: Expr,
    initial_phase: Dict[str, Any],
    max_order: int = 3,
    **kwargs: Any
) -> Tuple[Dict[int, Dict[str, Any]], plt.Figure]:
    """
    Compute and compare WKB solutions of increasing order.

    Parameters
    ----------
    symbol : sympy.Expr
        Principal symbol.
    initial_phase : dict
        Initial ray data (see `_compute_base_wkb`).
    max_order : int, default=3
        Highest order to compute (0 … max_order).
    **kwargs
        Forwarded to `wkb_approximation`.

    Returns
    -------
    solutions : dict of int -> dict
        WKB solution for each order.
    fig : matplotlib.figure.Figure
        Comparison figure.
    """
    solutions = {}
    for order in range(max_order + 1):
        print(f"\n{'='*60}\nComputing order {order}\n{'='*60}")
        solutions[order] = wkb_approximation(symbol, initial_phase,
                                             order=order, **kwargs)

    dim = 1 if solutions[0]['x'].ndim == 1 else 2
    n_orders = max_order + 1

    if dim == 1:
        fig, axes = plt.subplots(n_orders, 1, figsize=(12, 3 * n_orders))
        if n_orders == 1:
            axes = [axes]
        for order, ax in enumerate(axes):
            sol = solutions[order]
            x = sol['x']; u = sol['u']
            ax.plot(x, np.real(u), 'b-', label='Re(u)', linewidth=2)
            ax.plot(x, np.imag(u), 'r--', label='Im(u)', linewidth=2)
            ax.plot(x, np.abs(u), 'g:', label='|u|', linewidth=2)
            ax.set_xlabel('x'); ax.set_ylabel('u')
            ax.set_title(f'Order {order} (ε={sol["epsilon"]:.3f})')
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.text(0.02, 0.98, f'max|u| = {np.max(np.abs(u)):.4f}',
                    transform=ax.transAxes, va='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    else:
        fig, axes = plt.subplots(2, n_orders, figsize=(5 * n_orders, 9))
        if n_orders == 1:
            axes = axes.reshape(2, 1)
        for order in range(n_orders):
            sol = solutions[order]
            X, Y = sol['x'], sol['y']
            u = sol['u']
            im1 = axes[0, order].contourf(X, Y, np.abs(u), levels=30, cmap='viridis')
            axes[0, order].set_title(f'Order {order}: |u|')
            axes[0, order].set_aspect('equal')
            plt.colorbar(im1, ax=axes[0, order])
            im2 = axes[1, order].contourf(X, Y, np.real(u), levels=30, cmap='RdBu_r')
            axes[1, order].set_title(f'Order {order}: Re(u)')
            axes[1, order].set_aspect('equal')
            plt.colorbar(im2, ax=axes[1, order])
            if 'rays' in sol:
                for ray in sol['rays'][::max(1, len(sol['rays']) // 15)]:
                    axes[0, order].plot(ray['x'], ray['y'], 'k-', alpha=0.2, lw=0.5)
                    axes[1, order].plot(ray['x'], ray['y'], 'k-', alpha=0.2, lw=0.5)

    plt.tight_layout()

    print("\n" + "=" * 60 + "\nCONVERGENCE ANALYSIS\n" + "=" * 60)
    if dim == 1:
        idx = len(solutions[0]['x']) // 2
        xc = float(solutions[0]['x'][idx])
        print(f"\nAt x = {xc:.3f}:")
        for order in range(n_orders):
            u_val = complex(solutions[order]['u'][idx])
            print(f"  Order {order}: u = {u_val:.6f}, |u| = {abs(u_val):.6f}")
    else:
        nx, ny = solutions[0]['x'].shape
        ix, iy = nx // 2, ny // 2
        xc = float(solutions[0]['x'][ix, iy])
        yc = float(solutions[0]['y'][ix, iy])
        print(f"\nAt (x,y) = ({xc:.3f}, {yc:.3f}):")
        for order in range(n_orders):
            u_val = complex(solutions[order]['u'][ix, iy])
            print(f"  Order {order}: u = {u_val:.6f}, |u| = {abs(u_val):.6f}")

    print("\nRelative differences between orders:")
    for order in range(1, n_orders):
        u_prev = solutions[order - 1]['u']
        u_curr = solutions[order]['u']
        diff_norm = np.linalg.norm(u_curr - u_prev) / (np.linalg.norm(u_prev) + 1e-10)
        print(f"  ||u_{order} - u_{order-1}|| / ||u_{order-1}|| = {diff_norm:.6e}")

    return solutions, fig


# ======================================================================
# PHASE SPACE
# ======================================================================

def plot_phase_space(
    solution: Dict[str, Any],
    time_slice: Optional[float] = None
) -> plt.Figure:
    """
    Plot phase-space (position-momentum) trajectories.

    Parameters
    ----------
    solution : dict
        Output from `wkb_approximation`.
    time_slice : float or None, default=None
        Time at which to mark the rays (None = final time).

    Returns
    -------
    matplotlib.figure.Figure
        Phase portrait and phase evolution.
    """
    dim = solution['dimension']
    rays = solution['rays']

    if time_slice is None:
        time_idx = -1
    else:
        time_idx = np.argmin(np.abs(rays[0]['t'] - time_slice))

    if dim == 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        for ray in rays:
            x = ray['x']; xi = ray['xi']
            ax1.plot(x, xi, 'b-', alpha=0.5, linewidth=1)
            ax1.plot(x[0], xi[0], 'go', markersize=6)
            ax1.plot(x[time_idx], xi[time_idx], 'ro', markersize=4)
        ax1.set_xlabel('x (position)', fontsize=12)
        ax1.set_ylabel('ξ (momentum)', fontsize=12)
        ax1.set_title('Phase Space Trajectories', fontsize=13)
        ax1.grid(True, alpha=0.3)

        for i, ray in enumerate(rays[::max(1, len(rays) // 10)]):
            ax2.plot(ray['t'], ray['S'], alpha=0.7, label=f'Ray {i}')
        ax2.set_xlabel('t (time)', fontsize=12)
        ax2.set_ylabel('S (phase)', fontsize=12)
        ax2.set_title('Phase Evolution', fontsize=13)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='best', fontsize=8)

    else:
        fig = plt.figure(figsize=(16, 5))
        ax1 = fig.add_subplot(131, projection='3d')
        for ray in rays[::max(1, len(rays) // 20)]:
            p_mag = np.sqrt(ray['xi']**2 + ray['eta']**2)
            ax1.plot(ray['x'], ray['y'], p_mag, alpha=0.6, linewidth=1)
        ax1.set_xlabel('x'); ax1.set_ylabel('y'); ax1.set_zlabel('|p|')
        ax1.set_title('Phase Space (x, y, |p|)')

        ax2 = fig.add_subplot(132)
        for ray in rays:
            ax2.plot(ray['xi'], ray['eta'], 'b-', alpha=0.4, linewidth=0.8)
            ax2.plot(ray['xi'][0], ray['eta'][0], 'go', markersize=4)
            ax2.plot(ray['xi'][time_idx], ray['eta'][time_idx], 'ro', markersize=3)
        ax2.set_xlabel('ξ', fontsize=12)
        ax2.set_ylabel('η', fontsize=12)
        ax2.set_title('Momentum Space', fontsize=13)
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(133)
        for ray in rays[::max(1, len(rays) // 15)]:
            ax3.plot(ray['t'], ray['S'], alpha=0.6)
        ax3.set_xlabel('t (time)', fontsize=12)
        ax3.set_ylabel('S (phase)', fontsize=12)
        ax3.set_title('Phase Evolution', fontsize=13)
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ======================================================================
# ADVANCED: Amplitude decomposition
# ======================================================================

def plot_amplitude_decomposition(solution: Dict[str, Any]) -> plt.Figure:
    """
    Plot individual amplitude orders aₖ and their εᵏ-weighted contributions.

    Parameters
    ----------
    solution : dict
        Output from `wkb_approximation`.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per order plus the total amplitude.
    """
    dim = solution['dimension']
    order = solution['order']
    eps = solution['epsilon']

    if dim == 1:
        fig, axes = plt.subplots(order + 2, 1, figsize=(12, 3 * (order + 2)))
        if order == 0:
            axes = [axes]
        else:
            axes = axes.flatten()
        x = solution['x']

        for k in range(order + 1):
            ak = solution['a'][k]
            weight = eps**k
            axes[k].plot(x, ak, 'b-', linewidth=2, label=f'$a_{k}$')
            axes[k].plot(x, weight * ak, 'r--', linewidth=2,
                         label=f'$\\varepsilon^{k} a_{k}$')
            axes[k].set_xlabel('x')
            axes[k].set_ylabel(f'$a_{k}$')
            axes[k].set_title(f'Amplitude order {k} (weight = ε^{k} = {weight:.4f})')
            axes[k].grid(True, alpha=0.3)
            axes[k].legend()

        axes[order + 1].plot(x, np.real(solution['a_total']), 'b-',
                             linewidth=2, label='Re($a_{total}$)')
        axes[order + 1].plot(x, np.imag(solution['a_total']), 'r--',
                             linewidth=2, label='Im($a_{total}$)')
        axes[order + 1].plot(x, np.abs(solution['a_total']), 'g:',
                             linewidth=2, label='$|a_{total}|$')
        axes[order + 1].set_xlabel('x')
        axes[order + 1].set_ylabel('Total amplitude')
        axes[order + 1].set_title('Total Amplitude (sum of all orders)')
        axes[order + 1].grid(True, alpha=0.3)
        axes[order + 1].legend()

    else:
        fig, axes = plt.subplots(2, order + 2, figsize=(5 * (order + 2), 9))
        if order == 0:
            axes = axes.reshape(2, 1)
        X, Y = solution['x'], solution['y']

        for k in range(order + 1):
            ak = solution['a'][k]
            weight = eps**k
            im1 = axes[0, k].contourf(X, Y, ak, levels=30, cmap='viridis')
            axes[0, k].set_title(f'$a_{k}$')
            axes[0, k].set_xlabel('x'); axes[0, k].set_ylabel('y')
            axes[0, k].set_aspect('equal')
            plt.colorbar(im1, ax=axes[0, k])
            im2 = axes[1, k].contourf(X, Y, weight * ak, levels=30, cmap='viridis')
            axes[1, k].set_title(f'$\\varepsilon^{k} a_{k}$ (ε={eps:.3f})')
            axes[1, k].set_xlabel('x'); axes[1, k].set_ylabel('y')
            axes[1, k].set_aspect('equal')
            plt.colorbar(im2, ax=axes[1, k])

        im3 = axes[0, order + 1].contourf(X, Y, np.abs(solution['a_total']),
                                          levels=30, cmap='viridis')
        axes[0, order + 1].set_title('$|a_{total}|$')
        axes[0, order + 1].set_xlabel('x'); axes[0, order + 1].set_ylabel('y')
        axes[0, order + 1].set_aspect('equal')
        plt.colorbar(im3, ax=axes[0, order + 1])

        im4 = axes[1, order + 1].contourf(X, Y, np.real(solution['a_total']),
                                          levels=30, cmap='RdBu_r')
        axes[1, order + 1].set_title('Re($a_{total}$)')
        axes[1, order + 1].set_xlabel('x'); axes[1, order + 1].set_ylabel('y')
        axes[1, order + 1].set_aspect('equal')
        plt.colorbar(im4, ax=axes[1, order + 1])

    plt.tight_layout()
    return fig


# ======================================================================
# VISUALIZATION WITH CAUSTIC HIGHLIGHTING
# ======================================================================

def plot_with_caustics(
    solution: Dict[str, Any],
    component: str = 'abs',
    highlight_caustics: bool = True
) -> plt.Figure:
    """
    Plot the WKB solution with caustics highlighted.

    Parameters
    ----------
    solution : dict
        Output of `wkb_approximation`.
    component : {'abs', 'real', 'imag', 'phase'}, default='abs'
        Component of u to visualise.
    highlight_caustics : bool, default=True
        Whether to mark the caustic locations.

    Returns
    -------
    matplotlib.figure.Figure
        Solution panel, plus a standard-vs-corrected comparison when
        available.
    """
    def _select_component(u, component):
        if component == 'real':
            return np.real(u), 'RdBu_r'
        elif component == 'imag':
            return np.imag(u), 'RdBu_r'
        elif component == 'abs':
            return np.abs(u), 'viridis'
        elif component == 'phase':
            return np.angle(u), 'twilight'
        raise ValueError("component must be one of: real, imag, abs, phase")

    def _plot_caustics_1d(ax, caustics, x, data):
        if not highlight_caustics or len(caustics) == 0:
            return
        added = False
        for c in caustics:
            xc = c.position[0]
            ax.axvline(xc, color='red', linestyle='--', linewidth=2,
                       alpha=0.7, label='Caustic' if not added else None)
            ax.plot(xc, data[np.argmin(np.abs(x - xc))], 'ro', markersize=8)
            added = True

    def _plot_caustics_2d(ax, caustics):
        if not highlight_caustics or len(caustics) == 0:
            return
        type_seen = set()
        for c in caustics:
            x_c, y_c = c.position[0], c.position[1]
            t = getattr(c, 'arnold_type', 'A2')
            marker = 'o' if t == 'A2' else 's'
            color = 'red' if t == 'A2' else 'orange'
            label = None
            if t not in type_seen:
                label = f"{'Fold' if t == 'A2' else 'Cusp'} ({t})"
                type_seen.add(t)
            ax.plot(x_c, y_c, marker, color=color, markersize=10,
                    markeredgecolor='white', markeredgewidth=1.5, label=label)

    dim = solution['dimension']
    u = solution['u']
    caustics = solution.get('caustics', [])
    data, cmap = _select_component(u, component)

    if dim == 1:
        fig, axes = plt.subplots(2 if 'u_standard' in solution else 1,
                                 1, figsize=(12, 6))
        if not isinstance(axes, np.ndarray):
            axes = [axes]
        x = solution['x']

        ax = axes[0]
        ax.plot(x, data, 'b-', linewidth=2, label=component)
        ax.set_xlabel('x')
        ax.set_ylabel(f'{component}(u)')
        ax.set_title(f'WKB with Caustic Corrections '
                     f'({solution.get("caustic_correction", "none")})')
        ax.grid(True, alpha=0.3)
        _plot_caustics_1d(ax, caustics, x, data)
        ax.legend()

        if 'u_standard' in solution:
            ax2 = axes[1]
            data_std, _ = _select_component(solution['u_standard'], component)
            ax2.plot(x, data_std, 'r--', linewidth=2, alpha=0.7, label='Standard WKB')
            ax2.plot(x, data, 'b-', linewidth=2, label='Corrected')
            ax2.set_xlabel('x')
            ax2.set_ylabel(f'{component}(u)')
            ax2.set_title('Comparison: Standard vs Corrected')
            ax2.grid(True, alpha=0.3)
            _plot_caustics_1d(ax2, caustics, x, data)
            ax2.legend()

        plt.tight_layout()
        return fig

    fig, axes = plt.subplots(1, 2 if 'u_standard' in solution else 1,
                             figsize=(16, 6))
    if not isinstance(axes, np.ndarray):
        axes = [axes]
    X = solution['x']; Y = solution['y']
    idx = 0

    if 'u_standard' in solution:
        data_std, _ = _select_component(solution['u_standard'], component)
        im = axes[0].contourf(X, Y, data_std, 30, cmap=cmap)
        axes[0].set_title("Standard WKB")
        axes[0].set_aspect('equal')
        axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
        fig.colorbar(im, ax=axes[0])
        idx = 1

    im2 = axes[idx].contourf(X, Y, data, 30, cmap=cmap)
    axes[idx].set_title(f"With Caustic Corrections "
                        f"({solution.get('caustic_correction', 'none')})")
    axes[idx].set_aspect('equal')
    axes[idx].set_xlabel('x'); axes[idx].set_ylabel('y')
    fig.colorbar(im2, ax=axes[idx])
    _plot_caustics_2d(axes[idx], caustics)

    if 'rays' in solution:
        rays = solution['rays']
        step = max(1, len(rays) // 20)
        for r in rays[::step]:
            axes[idx].plot(r['x'], r['y'], 'k-', linewidth=0.6, alpha=0.25)
    axes[idx].legend(loc='upper right')

    plt.tight_layout()
    return fig


def plot_caustic_analysis(solution: Dict[str, Any]) -> Optional[plt.Figure]:
    """
    Detailed analysis plot of the caustics and their correction.

    Parameters
    ----------
    solution : dict
        Output of `wkb_approximation`.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when no caustic was detected.
    """
    caustics = solution.get('caustics', [])
    if len(caustics) == 0:
        print("No caustics to analyze")
        return None

    dim = solution['dimension']

    if dim == 1:
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        x = solution['x']

        axes[0].plot(x, np.abs(solution['u']), 'b-', linewidth=2, label='|u| corrected')
        if 'u_standard' in solution:
            axes[0].plot(x, np.abs(solution['u_standard']), 'r--',
                         linewidth=2, alpha=0.7, label='|u| standard')
        for caustic in caustics:
            x_c = caustic.position[0]
            axes[0].axvline(x_c, color='red', linestyle=':', alpha=0.5)
            axes[0].text(x_c, axes[0].get_ylim()[1] * 0.9,
                         f"Caustic\n{caustic.arnold_type}",
                         ha='center', fontsize=9,
                         bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        axes[0].set_ylabel('|u|', fontsize=12)
        axes[0].set_title('Amplitude with Caustic Locations')
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(x, solution['S'], 'g-', linewidth=2, label='Phase S')
        if 'maslov_phases' in solution:
            axes[1].plot(x, solution['maslov_phases'], 'orange', linewidth=2,
                         linestyle='--', label='Maslov correction')
        for caustic in caustics:
            axes[1].axvline(caustic.position[0], color='red', linestyle=':', alpha=0.5)
        axes[1].set_ylabel('Phase', fontsize=12)
        axes[1].set_title('Phase and Maslov Index')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        if 'u_standard' in solution:
            error = np.abs(solution['u'] - solution['u_standard'])
            axes[2].plot(x, error, 'purple', linewidth=2)
            axes[2].set_xlabel('x', fontsize=12)
            axes[2].set_ylabel('|u_corrected - u_standard|', fontsize=12)
            axes[2].set_title('Correction Magnitude')
            axes[2].set_yscale('log')
            axes[2].grid(True, alpha=0.3)
            for caustic in caustics:
                axes[2].axvline(caustic.position[0], color='red',
                                linestyle=':', alpha=0.5)

    else:
        n_caustics = len(caustics)
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        X, Y = solution['x'], solution['y']

        ax_main = fig.add_subplot(gs[0:2, 0:2])
        im = ax_main.contourf(X, Y, np.abs(solution['u']), levels=30, cmap='viridis')
        plt.colorbar(im, ax=ax_main, label='|u|')
        if 'rays' in solution:
            for ray in solution['rays'][::max(1, len(solution['rays']) // 30)]:
                ax_main.plot(ray['x'], ray['y'], 'k-', alpha=0.15, linewidth=0.5)

        fold_caustics = []; cusp_caustics = []
        for caustic in caustics:
            x_c, y_c = caustic.position[0], caustic.position[1]
            if caustic.arnold_type == 'A2':
                fold_caustics.append((x_c, y_c))
                ax_main.plot(x_c, y_c, 'ro', markersize=12,
                             markeredgecolor='white', markeredgewidth=2)
            else:
                cusp_caustics.append((x_c, y_c))
                ax_main.plot(x_c, y_c, 'ys', markersize=12,
                             markeredgecolor='white', markeredgewidth=2)
        ax_main.set_xlabel('x', fontsize=11)
        ax_main.set_ylabel('y', fontsize=11)
        ax_main.set_title(f'Solution with {n_caustics} Caustics', fontsize=13)
        ax_main.set_aspect('equal')
        ax_main.legend(handles=[
            Patch(facecolor='red', label=f'Fold (A2): {len(fold_caustics)}'),
            Patch(facecolor='yellow', label=f'Cusp (A3): {len(cusp_caustics)}')
        ], loc='upper right')

        ax_phase = fig.add_subplot(gs[0, 2])
        im_phase = ax_phase.contourf(X, Y, solution['S'], levels=30, cmap='twilight')
        plt.colorbar(im_phase, ax=ax_phase, label='Phase S')
        ax_phase.set_title('Phase'); ax_phase.set_aspect('equal')

        if 'u_standard' in solution:
            ax_error = fig.add_subplot(gs[1, 2])
            error = np.abs(solution['u'] - solution['u_standard'])
            im_error = ax_error.contourf(X, Y, np.log10(error + 1e-10),
                                         levels=30, cmap='hot')
            plt.colorbar(im_error, ax=ax_error, label='log10(error)')
            ax_error.set_title('Correction Effect'); ax_error.set_aspect('equal')

        ax_stats = fig.add_subplot(gs[2, :])
        ax_stats.axis('off')
        stats_text = "Caustic Statistics:\n"
        stats_text += f"  Total caustics: {n_caustics}\n"
        stats_text += f"  Fold caustics (A2): {len(fold_caustics)}\n"
        stats_text += f"  Cusp caustics (A3): {len(cusp_caustics)}\n"
        stats_text += f"  Raw ray crossings: {len(solution.get('caustic_events', []))}\n"
        stats_text += f"  Correction method: {solution.get('caustic_correction', 'none')}\n"
        stats_text += f"  Epsilon: {solution['epsilon']:.4f}\n"
        if 'u_standard' in solution:
            err = np.abs(solution['u'] - solution['u_standard'])
            stats_text += f"  Max correction: {np.max(err):.4e}\n"
            stats_text += f"  Mean correction: {np.mean(err):.4e}\n"
        ax_stats.text(0.1, 0.5, stats_text, fontsize=11,
                      verticalalignment='center', fontfamily='monospace',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    return fig


# ======================================================================
# INITIAL DATA GENERATORS
# ======================================================================

def create_initial_data_line(
    x_range: Tuple[float, float],
    n_points: int = 20,
    direction: Tuple[float, float] = (1, 0),
    y_intercept: float = 0.0
) -> Dict[str, npt.NDArray[np.float64]]:
    """
    Create initial data for WKB on a line segment.

    Parameters
    ----------
    x_range : tuple of float
        (x_min, x_max) range of the line.
    n_points : int, default=20
        Number of points on the line.
    direction : tuple of float, default=(1, 0)
        Ray direction (ξ₀, η₀); normalised internally.
    y_intercept : float, default=0.0
        y-coordinate of the line.

    Returns
    -------
    dict
        Initial data for `wkb_approximation`.

    Examples
    --------
    >>> ic = create_initial_data_line((-1, 1), n_points=20,
    ...                               direction=(0, 1), y_intercept=0)
    """
    x_init = np.linspace(x_range[0], x_range[1], n_points)
    y_init = np.full(n_points, y_intercept)
    S_init = np.zeros(n_points)
    dir_norm = np.sqrt(direction[0]**2 + direction[1]**2)
    px_init = np.full(n_points, direction[0] / dir_norm)
    py_init = np.full(n_points, direction[1] / dir_norm)
    return {'x': x_init, 'y': y_init, 'S': S_init,
            'p_x': px_init, 'p_y': py_init}


def create_initial_data_circle(
    radius: float = 1.0,
    n_points: int = 30,
    outward: bool = True
) -> Dict[str, npt.NDArray[np.float64]]:
    """
    Create initial data for WKB on a circle.

    Parameters
    ----------
    radius : float, default=1.0
        Radius of the circle.
    n_points : int, default=30
        Number of points on the circle.
    outward : bool, default=True
        If True rays point outward, otherwise inward.

    Returns
    -------
    dict
        Initial data for `wkb_approximation`.

    Examples
    --------
    >>> ic = create_initial_data_circle(radius=1.0, n_points=30, outward=True)
    """
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x_init = radius * np.cos(theta)
    y_init = radius * np.sin(theta)
    S_init = np.zeros(n_points)
    if outward:
        px_init = np.cos(theta); py_init = np.sin(theta)
    else:
        px_init = -np.cos(theta); py_init = -np.sin(theta)
    return {'x': x_init, 'y': y_init, 'S': S_init,
            'p_x': px_init, 'p_y': py_init}


def create_initial_data_point_source(
    x0: float = 0.0,
    y0: float = 0.0,
    n_rays: int = 20
) -> Dict[str, npt.NDArray[np.float64]]:
    """
    Create initial data for WKB from a point source.

    Parameters
    ----------
    x0, y0 : float, default=0.0
        Source location.
    n_rays : int, default=20
        Number of rays emanating from the source.

    Returns
    -------
    dict
        Initial data for `wkb_approximation`.

    Examples
    --------
    >>> ic = create_initial_data_point_source(0, 0, n_rays=24)
    """
    theta = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    return {'x': np.full(n_rays, x0), 'y': np.full(n_rays, y0),
            'S': np.zeros(n_rays),
            'p_x': np.cos(theta), 'p_y': np.sin(theta)}


# ======================================================================
# RAY VISUALISATION
# ======================================================================

def visualize_wkb_rays(
    wkb_result: Dict[str, Any],
    plot_type: str = 'phase',
    n_rays_plot: Optional[int] = None
) -> None:
    """
    Visualise a 2D WKB solution together with its rays.

    Parameters
    ----------
    wkb_result : dict
        Output of `wkb_approximation` (dimension 2).
    plot_type : {'phase', 'amplitude', 'real', 'rays'}, default='phase'
        Field to display.
    n_rays_plot : int or None, default=None
        Number of rays to overlay (None = up to 20).

    Returns
    -------
    None
        The figure is displayed.
    """
    if wkb_result['dimension'] != 2:
        raise ValueError("visualize_wkb_rays expects a 2D solution; "
                         "use plot_with_caustics in 1D.")

    fig, ax = plt.subplots(figsize=(10, 8))
    X = wkb_result['x']; Y = wkb_result['y']

    if plot_type == 'phase':
        im = ax.contourf(X, Y, wkb_result['S'], levels=30, cmap='twilight')
        plt.colorbar(im, ax=ax, label='Phase S(x,y)')
        ax.set_title('WKB Phase Function')
    elif plot_type == 'amplitude':
        a0 = wkb_result['a'][0]          # 'a' is a dict of orders
        im = ax.contourf(X, Y, np.abs(a0), levels=30, cmap='viridis')
        plt.colorbar(im, ax=ax, label='|a₀(x,y)|')
        ax.set_title('WKB Amplitude')
    elif plot_type == 'real':
        im = ax.contourf(X, Y, np.real(wkb_result['u']), levels=30, cmap='RdBu')
        plt.colorbar(im, ax=ax, label='Re(u)')
        ax.set_title('WKB Solution - Real Part')
    elif plot_type == 'rays':
        ax.contour(X, Y, wkb_result['S'], levels=20, colors='gray', alpha=0.3)
        ax.set_title('WKB Rays')
    else:
        raise ValueError("plot_type must be 'phase', 'amplitude', 'real' or 'rays'")

    if 'rays' in wkb_result and plot_type in ('phase', 'amplitude', 'rays'):
        rays = wkb_result['rays']
        n_total = len(rays)
        if n_rays_plot is None:
            n_rays_plot = min(n_total, 20)
        ray_indices = np.linspace(0, n_total - 1, n_rays_plot, dtype=int)
        for idx in ray_indices:
            ray = rays[idx]
            ax.plot(ray['x'], ray['y'], 'r-', alpha=0.5, linewidth=1)
            ax.plot(ray['x'][0], ray['y'][0], 'go', markersize=4)

    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
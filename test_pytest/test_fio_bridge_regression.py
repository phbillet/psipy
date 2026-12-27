"""Bridge psiop <-> asymptotic : comparaison avec la valeur EXACTE de (P_h u)(x), h = 1/lambda,
pour u = a(y) exp(i lambda S(y)) et un symbole polynomial en xi (reference symbolique, sans discretisation)."""
import warnings
import numpy as np
from sympy import symbols, Symbol, Rational, exp, diff, I, lambdify
from psiop import PseudoDifferentialOperator as Op
from fio_bridge import PsiOpFIOBridge
from caustics import CausticFunctions as CF

warnings.filterwarnings("ignore")
lam = Symbol('lam', positive=True)
from sympy import Poly as _Poly, binomial as sympy_binom, sqrt, sin, Integer
sympy_poly = lambda expr, *gens: _Poly(expr.expand(), *gens).terms()


def _ratio_ok(errs, rate=0.30):
    return all(e2 < rate*e1 for e1, e2 in zip(errs, errs[1:]))      # ~ 1/lambda^2


def test_bridge_1d_error_is_order_lambda_minus_2():
    x, xi, y = symbols('x xi', real=True)[0], symbols('x xi', real=True)[1], Symbol('y', real=True)
    p = 1 + Rational(3, 10)*x + xi**2 + Rational(4, 10)*x*xi        # left (Kohn-Nirenberg) quantization
    S, a = y**2/2 + y**3/12, exp(-y**2/8)*(1 + y/4)
    u, h = a*exp(I*lam*S), 1/lam
    Pu = (1 + Rational(3, 10)*y)*u - h**2*diff(u, y, 2) + Rational(4, 10)*y*(-I*h)*diff(u, y)
    exact = lambdify((y, lam), Pu, 'numpy')
    errs = []
    for L in (20, 40, 80):
        br = PsiOpFIOBridge(Op(p, [x]), lam=float(L), n_guesses=60, xi_range=(-6, 6), y_range=(-8, 8))
        r = br.evaluate_at(0.3, S, a)
        assert r.n_critical_points == 1                              # no duplicated critical point
        errs.append(abs(r.value - exact(0.3, L))/abs(exact(0.3, L)))
    assert errs[-1] < 1e-4 and _ratio_ok(errs)


def test_bridge_2d_normalisation_and_rate():
    x1, x2, k1, k2 = symbols('x1 x2 xi1 xi2', real=True)
    y1, y2 = symbols('y1 y2', real=True)
    p = 1 + Rational(3, 10)*x1 + k1**2 + k2**2 + Rational(4, 10)*x2*k1
    S = (y1**2 + y2**2)/2 + Rational(1, 10)*y1*y2 + y1**3/12
    a = exp(-(y1**2 + y2**2)/8)*(1 + y1/4)
    u, h = a*exp(I*lam*S), 1/lam
    Pu = ((1 + Rational(3, 10)*y1)*u - h**2*(diff(u, y1, 2) + diff(u, y2, 2))
          + Rational(4, 10)*y2*(-I*h)*diff(u, y1))
    exact = lambdify((y1, y2, lam), Pu, 'numpy')
    errs = []
    for L in (10, 20, 40):
        br = PsiOpFIOBridge(Op(p, [x1, x2]), lam=float(L), n_guesses=80, xi_range=(-5, 5), y_range=(-6, 6))
        r = br.evaluate_at((0.3, -0.4), S, a)
        assert r.n_critical_points == 1
        ex = exact(0.3, -0.4, L)
        errs.append(abs(r.value - ex)/abs(ex))
    assert errs[-1] < 1e-3 and _ratio_ok(errs)


def test_fold_uniform_scaling():
    from scipy.special import airy
    for eps in (1e-2, 1e-3):
        model = np.sqrt(2*np.pi)*eps**(-1/6)*airy(0.0)[0]            # (2 pi eps)^(-1/2) * int e^{i(t^3/3)/eps}
        got = CF.fold_uniform(np.array([0.0]), 0.0, eps, 1.0, 0.0, 2.0)[0]
        assert abs(abs(got)/abs(model) - 1) < 1e-6


def test_pearcey_is_not_aliased():
    t = np.linspace(-8, 8, 4_000_001)
    for (x, y) in [(0, 0), (-2, 0), (1, 3)]:
        ref = np.trapezoid(np.exp(1j*(t**4 + x*t**2 + y*t)), t)
        assert abs(CF.pearcey(x, y) - ref)/abs(ref) < 5e-3


def test_fast_paths_agree_with_full_search():
    """closed-form critical point and Newton+Jacobian search give the same values as the
    original multi-start L-BFGS-B search (which is ~100-300x slower)."""
    import caustics
    x, xi = symbols('x xi', real=True)
    y = Symbol('y', real=True)
    p = 1 + Rational(3, 10)*x + xi**2 + Rational(4, 10)*x*xi
    S, a = y**2/2 + y**3/12, exp(-y**2/8)*(1 + y/4)
    G = np.linspace(-1.5, 1.5, 12)
    kw = dict(lam=60.0, n_guesses=40, xi_range=(-6, 6), y_range=(-8, 8))

    def no_jac(an, gs):
        return caustics.find_critical_points_numerical(
            grad_func=an.func_grad, initial_guesses=gs, tolerance=an.tolerance, domain=an.domain)

    ref_br = PsiOpFIOBridge(Op(p, [x]), fast_path=False, **kw)
    ref_br._find_critical_points = no_jac
    ref = ref_br.evaluate_grid(G, S, a, n_workers=1)
    newton = PsiOpFIOBridge(Op(p, [x]), fast_path=False, **kw).evaluate_grid(G, S, a, n_workers=1)
    fast = PsiOpFIOBridge(Op(p, [x]), fast_path=True, **kw).evaluate_grid(G, S, a, n_workers=1)
    scale = np.max(abs(ref))
    assert np.max(abs(newton - ref)) < 1e-10*scale
    assert np.max(abs(fast - ref)) < 1e-10*scale


def test_bridge_complex_phase():
    """Gaussian-beam phase (Im S >= 0): the critical point is complex.  Previously the bridge
    cast it to float and returned a wrong value (error ~1) without any warning."""
    x, xi = symbols('x xi', real=True)
    y = Symbol('y', real=True)
    p = 1 + Rational(3, 10)*x + xi**2 + Rational(4, 10)*x*xi
    S = y/2 + (Rational(1, 2) + I/2)*y**2 + y**3/12
    a = 1 + y/4 + y**2/8
    u, h = a*exp(I*lam*S), 1/lam
    Pu = (1 + Rational(3, 10)*y)*u - h**2*diff(u, y, 2) + Rational(4, 10)*y*(-I*h)*diff(u, y)
    exact = lambdify((y, lam), Pu, 'numpy')
    xs = np.linspace(-1.2, 1.2, 5)
    errs = []
    for L in (40, 80):
        br = PsiOpFIOBridge(Op(p, [x]), lam=float(L), n_guesses=40, xi_range=(-6, 6), y_range=(-8, 8))
        v = np.array([br.evaluate_at(float(xv), S, a).value for xv in xs])
        ex = exact(xs, L)
        errs.append(np.sqrt(np.mean(abs(v - ex)**2)/np.mean(abs(ex)**2)))
    assert errs[1] < 2e-4 and errs[1] < 0.35*errs[0]          # O(lambda^-2)


# ----------------------------------------------------------------------------- Part III
def test_expansion_orders_and_exactness():
    """psiop_on_wkb_expansion: exact for polynomial symbols, gains one power of lambda per order otherwise."""
    from fio_bridge import psiop_on_wkb_expansion
    x, xi = symbols('x xi', real=True); y = Symbol('y', real=True)
    # polynomial symbol: finite sum, exact (Weyl and Kohn-Nirenberg)
    p = 1 + x**2/2 + xi**2 + Rational(4, 10)*x*xi + Rational(3, 10)*x**2*xi
    S, a = y**2/2 + y**3/12, exp(-y**2/4)*(1 + y/4)
    xs = np.linspace(-1.2, 1.2, 7)
    for quant, tag in (('weyl', 'weyl'), ('kohn-nirenberg', 'kn')):
        u, h = a*exp(I*lam*S), 1/lam
        D = lambda k, f: f if k == 0 else D(k - 1, -I*h*diff(f, y))
        tot = 0
        for (j, k), c in sympy_poly(p, x, xi):
            tot += c*(y**j*D(k, u) if tag == 'kn' else sum(sympy_binom(j, l)*y**l*D(k, y**(j-l)*u) for l in range(j+1))/2**j)
        ex = lambdify((y, lam), tot, 'numpy')
        f = psiop_on_wkb_expansion(p, [x], [xi], S, a, [y], lam, 2, quantization=quant)
        assert np.max(abs(f(xs, 50.0) - ex(xs, 50.0))) < 1e-12*np.max(abs(ex(xs, 50.0)))
    # non-polynomial symbol: order m gains lambda^-(m+1)  (reference: spectral evaluation)
    p3 = sqrt(1 + xi**2)*(1 + Rational(1, 5)*sin(x)); S3, a3 = y**2/2, exp(-y**2/2)*(1 + y/4); x3 = np.linspace(-1.5, 1.5, 5)
    def spectral(L, half=7.0):
        N = 1 << int(np.ceil(np.log2(33*L))); g = np.linspace(-half, half, N, endpoint=False); k = 2*np.pi*np.fft.fftfreq(N, g[1]-g[0])
        uh = np.fft.fft(lambdify(y, a3, 'numpy')(g)*np.exp(1j*L*lambdify(y, S3, 'numpy')(g)))*np.exp(-1j*k*g[0]); pf = lambdify((x, xi), p3, 'numpy')
        return np.array([np.sum(np.exp(1j*k*xv)*pf(xv, k/L)*uh)/N for xv in x3])
    Ls = [40, 80, 160]; refs = {L: spectral(L) for L in Ls}
    for m in (1, 2, 3):
        f = psiop_on_wkb_expansion(p3, [x], [xi], S3, a3, [y], lam, m)
        errs = [np.sqrt(np.mean(abs(f(x3, float(L)) - refs[L])**2)/np.mean(abs(refs[L])**2)) for L in Ls]
        s = np.polyfit(np.log(Ls), np.log(errs), 1)[0]
        assert abs(s + (m + 1)) < 0.2, (m, s)


def test_dense_seeds_find_the_single_critical_point():
    """Regression for the saddle-search deduplication: many starting points must not count one saddle several times."""
    from fio_bridge import FourierIntegralOperator
    x, y, th = symbols('x y th', real=True)
    L, tt = 400, 3.0
    S0, a0 = y + y**2/4, exp(-y**2/(2*Rational(3, 25)**2))
    fio = FourierIntegralOperator(phase_expr=L*((x - y)*th - tt*sqrt(th)), amp_expr=Integer(1), vars_x=[x], vars_y=[y], vars_theta=[th],
                                  lam=float(L), domain=[(-1.0, 1.0), (0.2, 3.0)])
    seeds = fio.seeds_from_state(S0, [(-0.55, 0.55)], n=41)
    r = fio.apply_asymptotic(a0, S0, {x: 1.5}, initial_guesses=seeds)
    assert r.n_critical_points == 1
    r1 = fio.apply_asymptotic(a0, S0, {x: 1.5}, initial_guesses=[np.array([0.0, 1.0])])
    assert abs(r.value - r1.value) < 1e-9*abs(r1.value)


def test_cusp_diagnostic_warns():
    """Near the cusp the Morse expansion is invalid; the bridge must say so (it used to be silent)."""
    from fio_bridge import FourierIntegralOperator
    x, y, th = symbols('x y th', real=True)
    L = 1000
    S0, a0 = -y**2/2 + y**4/8, exp(-y**2/(2*Rational(9, 10)**2))
    fio = FourierIntegralOperator(phase_expr=L*((x - y)*th - th**2/2), amp_expr=Integer(1), vars_x=[x], vars_y=[y], vars_theta=[th],
                                  lam=float(L), domain=[(-3, 3), (-4, 4)])
    seeds = fio.seeds_from_state(S0, [(-2.5, 2.5)], n=41)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        r = fio.apply_asymptotic(a0, S0, {x: -0.0006}, initial_guesses=seeds)
    assert any('unreliable' in m for m in r.warnings_list)


def test_apply_expansion_general_phase():
    """FourierIntegralOperator.apply_expansion: slopes -(K+1) for a free-phase FIO (surface waves, exact multiplier reference, before
    and after the focus), and agreement with the exact pseudodifferential identity for a complex phase and 2D."""
    from fio_bridge import FourierIntegralOperator, psiop_on_wkb_expansion
    from scipy.integrate import solve_ivp  # noqa: F401  (kept for parity with the notebook)
    x, y, th = symbols('x y th', real=True)
    S0, a0 = y + Rational(2, 5)*y**2/2, exp(-y**2/(2*Rational(1, 5)**2))
    a0f, S0f, S0pf = lambdify(y, a0, 'numpy'), lambdify(y, S0, 'numpy'), lambdify(y, diff(S0, y), 'numpy')
    def multiplier_ref(L, t, xs, half=60.0):
        N = 1 << int(np.ceil(np.log2(2*half*4*L/np.pi))); g = np.linspace(-half, half, N, endpoint=False); k = 2*np.pi*np.fft.fftfreq(N, g[1]-g[0])
        uh = np.fft.fft(a0f(g)*np.exp(1j*L*S0f(g)))*np.exp(-1j*k*g[0])*np.exp(-1j*t*L*np.sqrt(abs(k/L)))
        return np.array([np.sum(np.exp(1j*k*xv)*uh)/N for xv in xs])
    for tt, xs in ((3.0, np.array([1.4, 1.5, 1.6])), (16.0, np.array([7.9, 8.0, 8.1]))):      # centre of the ray map: X(0) = tt/2
        # critical point: y with  y + tt*p'(S0'(y)) = x,  p = sqrt  ->  y + tt/(2 sqrt(1 + 0.4 y)) = x
        Ls = [200, 400, 800]; errs = {K: [] for K in (1, 2)}
        for L in Ls:
            fio = FourierIntegralOperator(phase_expr=L*((x - y)*th - tt*sqrt(th)), amp_expr=Integer(1), vars_x=[x], vars_y=[y], vars_theta=[th],
                                          lam=float(L), domain=[(-1.5, 1.5), (0.1, 3.5)])
            ref = multiplier_ref(L, tt, xs); parts = []
            for xv in xs:
                from scipy.optimize import brentq
                ys = brentq(lambda z: z + tt/(2*np.sqrt(1 + 0.4*z)) - xv, -0.8, 0.8)
                parts.append(fio.apply_expansion(a0, S0, {x: float(xv)}, order=2, initial_guesses=[np.array([ys, float(S0pf(ys))])]).partial_sums)
            parts = np.array(parts)
            for K in (1, 2): errs[K].append(np.sqrt(np.mean(abs(parts[:, K] - ref)**2)/np.mean(abs(ref)**2)))
        for K in (1, 2):
            assert abs(np.polyfit(np.log(Ls), np.log(errs[K]), 1)[0] + (K + 1)) < 0.25, (tt, K, errs[K])
    # pseudodifferential special case with a complex phase (complex Hessian)
    xi = Symbol('xi', real=True); p1 = sqrt(1 + xi**2)*(1 + Rational(1, 5)*sin(x))
    S_c, a_c = Rational(1, 2)*y + (Rational(1, 2) + I/2)*y**2 + y**3/12, 1 + y/4 + y**2/8; Lq = 80.0; xs_c = np.linspace(-1.5, 1.5, 4)
    fio = FourierIntegralOperator(phase_expr=Lq*(x - y)*th, amp_expr=p1.subs(xi, th), vars_x=[x], vars_y=[y], vars_theta=[th], lam=Lq, domain=[(-4, 4), (-4, 4)])
    ref = psiop_on_wkb_expansion(p1, [x], [xi], S_c, a_c, [y], lam, 2)(xs_c, Lq)
    val = np.array([fio.apply_expansion(a_c, S_c, {x: float(v)}, order=2, initial_guesses=[np.array([v, complex(diff(S_c, y).subs(y, v))])]).value for v in xs_c])
    assert np.max(abs(val - ref)) < 1e-12*np.max(abs(ref))
    # two dimensions: four integration variables
    x1, x2, k1, k2, y1, y2, t1, t2 = symbols('x1 x2 k1 k2 y1 y2 t1 t2', real=True)
    p2 = sqrt(1 + k1**2 + k2**2/2)*(1 + x1*x2/5); S2 = Rational(8, 10)*y1 + y2/2 + Rational(15, 100)*y1*y2 + y1**2/10; a2 = exp(-(y1**2 + y2**2)/2)*(1 + y1/5)
    p_ = (0.3, -0.2); L2 = 40.0
    fio2 = FourierIntegralOperator(phase_expr=L2*((x1 - y1)*t1 + (x2 - y2)*t2), amp_expr=p2.subs({k1: t1, k2: t2}), vars_x=[x1, x2], vars_y=[y1, y2], vars_theta=[t1, t2], lam=L2, domain=[(-4, 4)]*4)
    th0 = [float(diff(S2, v).subs({y1: p_[0], y2: p_[1]})) for v in (y1, y2)]
    v2 = fio2.apply_expansion(a2, S2, {x1: p_[0], x2: p_[1]}, order=1, initial_guesses=[np.array([p_[0], p_[1], th0[0], th0[1]])]).value
    r2 = psiop_on_wkb_expansion(p2, [x1, x2], [k1, k2], S2, a2, [y1, y2], lam, 1)(p_[0], p_[1], L2)
    assert abs(v2 - r2) < 1e-12*abs(r2)
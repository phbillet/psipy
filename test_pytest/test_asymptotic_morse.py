"""Le terme de correction de stationary phase (Morse) doit donner une erreur en 1/lambda^2."""
import warnings
import numpy as np
from sympy import symbols, exp, Rational, lambdify
from asymptotic import Analyzer, AsymptoticEvaluator

warnings.filterwarnings("ignore")


def _errors(phi, amp, vars_, point, exact, lams):
    cp = Analyzer(phi, amp, vars_).analyze_point(point)
    out = []
    for lam in lams:
        ex = exact(lam)
        r = AsymptoticEvaluator().evaluate(cp, lam)
        out.append((abs(r.leading_term - ex) / abs(ex), abs(r.total_value - ex) / abs(ex)))
    return out


def test_morse_correction_1d():
    x = symbols('x', real=True)
    phi = x**2/2 + Rational(3, 10)*x**3/6 + Rational(8, 10)*x**4/24
    amp = (1 + x/2 + x**2)*exp(-x**2/2)
    f, ph = lambdify(x, amp, 'numpy'), lambdify(x, phi, 'numpy')
    X = np.linspace(-14, 14, 1_000_001)
    ex = lambda lam: np.trapezoid(f(X)*np.exp(1j*lam*ph(X)), X)
    e = _errors(phi, amp, [x], np.array([0.0]), ex, (50, 100, 200))
    for lead, tot in e:
        assert tot < 0.1*lead
    assert e[1][1] < 0.30*e[0][1] and e[2][1] < 0.30*e[1][1]      # ~ 1/lambda^2


def test_morse_correction_2d_indefinite_hessian():
    u, v = symbols('u v', real=True)
    phi = u**2/2 - v**2/2 + Rational(15, 100)*u*v**2 + Rational(1, 30)*u**3 + Rational(1, 100)*v**4
    amp = exp(-(u**2 + v**2)/2)*(1 + Rational(4, 10)*u + Rational(3, 10)*v)
    f, ph = lambdify((u, v), amp, 'numpy'), lambdify((u, v), phi, 'numpy')
    N = 2400
    g = np.linspace(-5.5, 5.5, N)
    dx = g[1] - g[0]

    def ex(lam):
        tot = 0j
        for i0 in range(0, N, 200):
            U, V = np.meshgrid(g[i0:i0+200], g, indexing='ij')
            tot += (f(U, V)*np.exp(1j*lam*ph(U, V))).sum()
        return tot*dx*dx

    e = _errors(phi, amp, [u, v], np.array([0.0, 0.0]), ex, (10, 20, 40))
    assert e[1][1] < 0.30*e[0][1] and e[2][1] < 0.30*e[1][1]      # ~ 1/lambda^2
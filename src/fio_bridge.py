# Copyright 2026 Philippe Billet assisted by LLMs in free mode: chatGPT, Qwen, Deepseek, Gemini, Claude, le chat Mistral.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
fio_bridge.py — Fourier Integral Operators: bridge between psiop.py and asymptotic.py
=========================================================================================

This module is the missing link between:

* **psiop.py**     -- symbol algebra: asymptotic composition (KN/Weyl), adjoint,
                       inverse, operator exponential exp(tP), Hamiltonian flow.
* **asymptotic.py** -- numerical evaluation of oscillatory integrals via the
                        stationary-phase / Laplace / saddle-point method.

Architecture
------------
FourierIntegralOperator  (base class)
    Generic FIO with a free phase φ(x, y, θ) in the sense of Hörmander.
    Owns the canonical-relation geometry and the non-degeneracy check.
    Delegates ALL critical-point work to asymptotic.Analyzer and
    asymptotic.AsymptoticEvaluator (DRY: no duplication of gradient
    minimisation, Hessian analysis, or asymptotic formulæ).

PsiOpFIOBridge(FourierIntegralOperator)
    Specialisation for a PseudoDifferentialOperator.
    Auto-builds the standard FIO phase
        φ(y, ξ; x) = (x − y)·ξ + S_u(y)
    and amplitude  a(y, ξ; x) = p(y, ξ) · a_u(y)
    from the operator symbol, then inherits the evaluation machinery.

PropagatorBridge
    Computes the semi-classical propagator e^{itP} via
    PseudoDifferentialOperator.exponential_symbol(), then delegates to
    PsiOpFIOBridge.

CompositionBridge
    Computes P∘Q via PseudoDifferentialOperator.compose_asymptotic(),
    then delegates to PsiOpFIOBridge.

Mathematics
-----------
For a psiOp with symbol p(x, ξ), the action on a WKB state
    u(y) ~ a_u(y) · exp(iλ S_u(y))
is the oscillatory integral

    (Pu)(x) = (1/2π)^n ∫∫ exp(iλ φ(y, ξ; x)) · p(y, ξ) · a_u(y)  dy dξ

where the global phase is

    φ(y, ξ; x) = (x − y)·ξ + S_u(y).

Stationary conditions:
    ∂φ/∂ξ = 0  →  y_c = x          (transport)
    ∂φ/∂y = 0  →  ξ_c = S'_u(y_c)  (bicharacteristic)

Normalisation
-------------
The prefactor produced by asymptotic.py at a Morse point is

    (2π/λ)^(n/2) / √|det H|  ·  exp(iλφ_c)  ·  a_c  ·  exp(iπμ/4)

The FIO integral carries an overall factor (1/2π)^n (one per integration
variable pair), so the caller multiplies by  1 / (2π)^n.

For the standard 1D psiOp (n=1, two integration variables y and ξ):
    prefactor = 1 / (2π).

References
----------
.. [1] Hörmander, L.  "Fourier Integral Operators I", Acta Math. 127 (1971).
.. [2] Duistermaat, J.J.  "Fourier Integral Operators", Birkhäuser, 1996.
.. [3] Zworski, M.  "Semiclassical Analysis", AMS Graduate Studies, 2012.
"""
from imports import *

# ── local imports ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from asymptotic import (
    Analyzer, AsymptoticEvaluator, SaddlePointEvaluator,
    IntegralMethod, CriticalPoint, AsymptoticContribution, SingularityType,
)
from psiop import PseudoDifferentialOperator


# ─────────────────────────────────────────────────────────────────────────────
#  Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FIOKernel:
    """
    Kernel of a Fourier Integral Operator: phase φ and amplitude a as SymPy
    expressions, together with the integration variables and the observation
    point.

    Attributes
    ----------
    phase_sym : Expr
        Phase function φ(vars_int; x_val).  Depends on the integration
        variables and on the (fixed) observation parameter x_val.
    amp_sym : Expr
        Amplitude function a(vars_int; x_val).
    vars_int : list[Symbol]
        Integration variables, e.g. [y, ξ] in 1D or [y1, y2, ξ1, ξ2] in 2D.
    x_val : float | tuple[float, ...]
        Current observation point.
    domain : list[tuple[float, float]] | None
        Search bounds [(min, max), ...] for each integration variable.
        Passed directly to asymptotic.Analyzer so critical-point search
        respects the physical domain.
    method_hint : IntegralMethod
        Suggested method (resolved by Analyzer when AUTO).
    """
    phase_sym   : Expr
    amp_sym     : Expr
    vars_int    : List[Symbol]
    x_val       : Any                       = 0.0
    domain      : Optional[List[Tuple]]     = None
    method_hint : IntegralMethod            = IntegralMethod.AUTO


@dataclass
class EvalResult:
    """
    Result of evaluating (Fu)(x) at a single observation point x.

    Attributes
    ----------
    x_val : float | tuple
        Observation point.
    value : complex
        Asymptotic value of (Fu)(x).
    n_critical_points : int
        Number of critical (or saddle) points found and used.
    contributions : list[AsymptoticContribution]
        Individual contributions from each critical point.
    warnings_list : list[str]
        Warnings raised during evaluation (caustics, Picard–Lefschetz, …).
    """
    x_val               : Any
    value               : complex
    n_critical_points   : int
    contributions       : List[AsymptoticContribution] = field(default_factory=list)
    warnings_list       : List[str]                    = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
#  FourierIntegralOperator  --  generic base class
# ─────────────────────────────────────────────────────────────────────────────

class FourierIntegralOperator:
    max_correction_ratio = 0.3     # threshold of the self-diagnostic in _collect_contributions
    """
    Generic Fourier Integral Operator with a free phase function.

    Evaluates integrals of the form

        F[u](x) = (2π)^{-n_θ} ∫∫ exp(iλ φ(x, y, θ)) · a(x, y, θ) · u(y) dy dθ

    where φ is an arbitrary non-degenerate phase in the sense of Hörmander.

    This class is responsible for:
    
    * Storing the symbolic phase and amplitude.
    * Computing the canonical relation (∇_θ φ, ∇_x φ, ∇_y φ).
    * Checking Hörmander's non-degeneracy condition (mixed Hessian ∂²φ/∂x∂θ).
    * Evaluating the integral asymptotically by delegating entirely to
      asymptotic.Analyzer and asymptotic.AsymptoticEvaluator (DRY).

    Parameters
    ----------
    phase_expr : Expr
        Phase function φ(x, y, θ) as a SymPy expression.
    amp_expr : Expr
        Amplitude function a(x, y, θ).
    vars_x : list[Symbol]
        Target (observation) spatial variables.
    vars_y : list[Symbol]
        Source spatial variables (integration variables, spatial part).
    vars_theta : list[Symbol]
        Frequency / phase variables (integration variables, frequency part).
    lam : float
        Large parameter λ.
    domain : list[tuple[float, float]] | None
        Search domain for each integration variable (vars_y + vars_theta).
        Forwarded to Analyzer.
    tol_grad : float
        Tolerance for |∇φ|² when accepting a critical point.
    verbose : bool
        Print diagnostic information.
    """

    def __init__(
        self,
        phase_expr  : Expr,
        amp_expr    : Expr,
        vars_x      : List[Symbol],
        vars_y      : List[Symbol],
        vars_theta  : List[Symbol],
        lam         : float = 50.0,
        domain      : Optional[List[Tuple]] = None,
        tol_grad    : float = 1e-6,
        verbose     : bool  = False,
    ):
        self.phase_expr  = sympify(phase_expr)
        self.amp_expr    = sympify(amp_expr)
        self.vars_x      = vars_x if isinstance(vars_x,     list) else [vars_x]
        self.vars_y      = vars_y if isinstance(vars_y,     list) else [vars_y]
        self.vars_theta  = vars_theta if isinstance(vars_theta, list) else [vars_theta]
        self.lam         = lam
        self.domain      = domain
        self.tol_grad    = tol_grad
        self.verbose     = verbose

        self.dim_x     = len(self.vars_x)
        self.dim_y     = len(self.vars_y)
        self.dim_theta = len(self.vars_theta)

        if self.dim_x != self.dim_y:
            warnings.warn(
                "dim(x) ≠ dim(y): non-standard FIO (source/target dimensions differ).",
                UserWarning,
            )

        # Integration variables in canonical order: spatial first, then frequency
        self.vars_int = self.vars_y + self.vars_theta

        # Symbolic canonical-relation data (computed once)
        self._compute_canonical_relation()

    # ── Canonical relation ────────────────────────────────────────────────────

    def _compute_canonical_relation(self) -> None:
        """
        Compute the symbolic derivatives that define the canonical relation

            C = { (x, ∇_x φ, y, −∇_y φ) | ∇_θ φ = 0 }

        Stores:
            d_theta_phi : list[Expr]  -- ∂φ/∂θ_i
            d_x_phi     : list[Expr]  -- ∂φ/∂x_i
            d_y_phi     : list[Expr]  -- ∂φ/∂y_i
        """
        self.d_theta_phi = [diff(self.phase_expr, th) for th in self.vars_theta]
        self.d_x_phi     = [diff(self.phase_expr, xv) for xv in self.vars_x]
        self.d_y_phi     = [diff(self.phase_expr, yv) for yv in self.vars_y]

    def is_non_degenerate(self) -> bool:
        """
        Check Hörmander's non-degeneracy condition.

        A phase φ is non-degenerate when the mixed Hessian

            H_{θ,x} = [ ∂²φ / ∂θ_i ∂x_j ]_{i,j}

        has maximal rank (= min(dim_θ, dim_x)).

        Returns
        -------
        bool
            True if the phase is non-degenerate.
        """
        H_mixed = Matrix([
            [diff(dth, xv) for xv in self.vars_x]
            for dth in self.d_theta_phi
        ])
        r, c = H_mixed.shape
        if r == c:
            return simplify(H_mixed.det()) != 0
        # Non-square: check rank symbolically (slow but correct)
        return H_mixed.rank() == min(r, c)

    # ── Core evaluation (DRY: all asymptotic work lives in asymptotic.py) ─────

    def _build_analyzer(self, kernel: FIOKernel) -> Analyzer:
        """
        Build an asymptotic.Analyzer for the given FIOKernel.

        The Analyzer owns ALL derivative computation, method detection,
        critical-point search, and Hessian analysis.  Nothing is duplicated
        here.
        """
        return Analyzer(
            phase_expr     = kernel.phase_sym,
            amplitude_expr = kernel.amp_sym,
            variables      = kernel.vars_int,
            domain         = kernel.domain,
            tolerance      = self.tol_grad,
            method         = kernel.method_hint,
        )

    def _find_critical_points(
        self,
        analyzer : Analyzer,
        guesses  : List[np.ndarray],
    ) -> List[np.ndarray]:
        """
        Locate critical (or saddle) points via the Analyzer.

        For SADDLE_POINT phases the SaddlePointEvaluator searches in ℂⁿ;
        for STATIONARY_PHASE and LAPLACE the Analyzer.find_critical_points()
        searches on ℝⁿ.

        Returns a list of coordinate arrays (real or complex).
        """
        if analyzer.method == IntegralMethod.SADDLE_POINT:
            sp_eval = SaddlePointEvaluator(tolerance=self.tol_grad)
            pts = sp_eval.find_saddle_points(analyzer, guesses)
            if self.verbose:
                print(f"  [FIO] SADDLE_POINT: {len(pts)} saddle point(s) found in ℂⁿ")
        else:
            pts = analyzer.find_critical_points(guesses)
            if self.verbose:
                print(f"  [FIO] {analyzer.method.value}: {len(pts)} critical point(s) found")
        return pts

    def seeds_from_state(self, u_phase_expr, y_ranges, n=41) -> List[np.ndarray]:
        """Starting points for the critical-point search that need no ray tracing.

        A critical point of  phi(x,y,theta)/lam + S_u(y)  satisfies  d_y(...) = 0.  For a phase of the form
        (x-y).theta - H(x,theta) this reads  theta = grad S_u(y), a manifold parametrised by y alone.  Sampling it
        densely over ``y_ranges`` gives (y, grad S_u(y)) seeds that cover every real critical point whose y lies in
        the box, instead of a handful of hand-picked guesses (too few seeds silently miss critical points).
        Requires dim(theta) == dim(y)."""
        if len(self.vars_theta) != len(self.vars_y):
            raise ValueError("seeds_from_state needs dim(theta) == dim(y)")
        import itertools as _it
        grad = lambdify(tuple(self.vars_y), [diff(u_phase_expr, v) for v in self.vars_y], 'numpy')
        axes = [np.linspace(lo, hi, n) for lo, hi in y_ranges]
        seeds = []
        for yy in _it.product(*axes):
            th = np.atleast_1d(np.asarray(grad(*yy), dtype=complex)).ravel()
            th = th.real if np.all(th.imag == 0) else th
            seeds.append(np.concatenate([np.asarray(yy, dtype=float), th]))
        return seeds

    def _collect_contributions(
        self,
        analyzer : Analyzer,
        pts      : List[np.ndarray],
    ) -> Tuple[complex, List[AsymptoticContribution], List[str]]:
        """
        Analyze each critical point and sum asymptotic contributions.

        Delegates entirely to:
            Analyzer.analyze_point()  →  CriticalPoint
            AsymptoticEvaluator.evaluate()  →  AsymptoticContribution

        The FIO normalisation prefactor  1 / (2π)^{n_θ}  is applied here.
        asymptotic.py already provides the Gaussian prefactor (2π/λ)^{N/2};
        we must NOT multiply by λ again.
        """
        evaluator  = AsymptoticEvaluator(tolerance=self.tol_grad)
        # Correct FIO normalisation.
        # asymptotic.py produces a factor (2π/λ)^{n/2} where n = total
        # integration dimension (dim_y + dim_θ). For a 1D psiOp n=2,
        # giving (2π/λ). The FIO prefactor (2π)^{-n_θ} yields 1/λ — one
        # power of λ too small. Correct: fio_norm = λ / (2π)^{n_θ}.
        # (2*pi*hbar)^(-d) with hbar = 1/lam: one factor lam/(2 pi) per dimension
        fio_norm   = (self.lam / (2.0 * np.pi)) ** self.dim_theta

        total    = 0j
        contribs = []
        warns    = []

        for pt in pts:
            try:
                cp  = analyzer.analyze_point(pt)
                res = evaluator.evaluate(cp, self.lam)
                total += fio_norm * res.total_value
                contribs.append(res)
                # Self-diagnostic: the first correction is O(1/lambda) relative to the leading term only far from a
                # degeneracy.  A large ratio means the critical point is (nearly) degenerate for this lambda (fold, cusp...)
                # and the Morse expansion is not reliable; a uniform (Airy/Pearcey) evaluator must be used.
                lead_abs = abs(res.leading_term)
                if lead_abs > 0 and abs(res.correction_term) > self.max_correction_ratio * lead_abs:
                    msg = (f"Point {np.round(np.real(pt), 3)}: |correction/leading| = {abs(res.correction_term)/lead_abs:.2f} > "
                           f"{self.max_correction_ratio}: the stationary-phase expansion is unreliable here "
                           f"(near-degenerate critical point or lambda too small); use a uniform caustic evaluator.")
                    warns.append(msg); warnings.warn(msg, RuntimeWarning, stacklevel=2)
                if self.verbose:
                    print(
                        f"    pt={np.round(np.real(pt), 3)}, "
                        f"type={cp.singularity_type.value}, "
                        f"contrib={fio_norm * res.total_value:.4e}"
                    )
            except Exception as exc:
                warns.append(f"Point {np.round(np.real(pt), 3)}: {exc}")

        return total, contribs, warns

    # ── Public interface ───────────────────────────────────────────────────────

    def apply_asymptotic(
        self,
        u_amp_expr   : Expr,
        u_phase_expr : Expr,
        x_eval_dict  : Dict[Symbol, float],
        initial_guesses : Optional[List[np.ndarray]] = None,
    ) -> EvalResult:
        """
        Apply the FIO to a WKB state u(y) = u_amp(y) · exp(iλ u_phase(y))
        at the observation point encoded by x_eval_dict.

        The total integration phase is:
            Φ(y, θ) = φ(x, y, θ) / λ  +  u_phase(y)

        (dividing φ by λ so that the large-parameter rôle is played uniformly
        by λ via the WKB phase of u).

        Parameters
        ----------
        u_amp_expr : Expr
            Amplitude a_u(y) of the input WKB state.
        u_phase_expr : Expr
            Phase S_u(y) of the input WKB state.
        x_eval_dict : dict
            Numerical values for the observation variables x, e.g. {x: 1.5}.
        initial_guesses : list[np.ndarray] | None
            Starting points for the critical-point search.
            If None, defaults to the origin.

        Returns
        -------
        EvalResult
        """
        # Substitute the observation point into the FIO kernel
        phi_sub = self.phase_expr.subs(x_eval_dict)
        amp_sub = self.amp_expr.subs(x_eval_dict)

        # Total phase for the asymptotic evaluator
        total_phase = phi_sub / self.lam + u_phase_expr
        total_amp   = amp_sub * u_amp_expr

        kernel = FIOKernel(
            phase_sym  = total_phase,
            amp_sym    = total_amp,
            vars_int   = self.vars_int,
            x_val      = x_eval_dict,
            domain     = self.domain,
            method_hint= IntegralMethod.AUTO,
        )

        if initial_guesses is None:
            initial_guesses = [np.zeros(len(self.vars_int))]

        analyzer = self._build_analyzer(kernel)
        pts      = self._find_critical_points(analyzer, initial_guesses)

        if not pts:
            msg = ("No critical point found from the given starting points. The integral is O(lambda^-inf) only if none exists; "
                   "otherwise the search failed (try more/better starting points) or the point is degenerate.")
            warnings.warn(msg, RuntimeWarning)
            return EvalResult(
                x_val=x_eval_dict, value=0j, n_critical_points=0, warnings_list=[msg],
            )

        value, contribs, warns = self._collect_contributions(analyzer, pts)
        return EvalResult(
            x_val             = x_eval_dict,
            value             = value,
            n_critical_points = len(contribs),
            contributions     = contribs,
            warnings_list     = warns,
        )


# ─────────────────────────────────────────────────────────────────────────────
#  PsiOpFIOBridge  --  specialisation for PseudoDifferentialOperators
# ─────────────────────────────────────────────────────────────────────────────

    # ── all-orders expansion ─────────────────────────────────────────────────
    def apply_expansion(
        self,
        u_amp_expr   : Expr,
        u_phase_expr : Expr,
        x_eval_dict  : Dict[Symbol, float],
        order        : int = 2,
        initial_guesses : Optional[List[np.ndarray]] = None,
    ) -> EvalResult:
        """Like :meth:`apply_asymptotic`, but keeps the stationary-phase series up to ``lambda**-order``.

        At each non-degenerate critical point w_c = (y, theta) of  Psi = phi/lambda + u_phase  the integral is
        I0 * sum_k c_k lambda^-k  with
            c_k = sum_j (-1)^j i^k / j!  *  sum_{|a| = 2(k+j)} [B g^j]_a  W_{H^-1}(a),
        B = amp * u_amp, g = Taylor remainder of Psi beyond its quadratic part, H = Hessian, W = Wick (Isserlis) moments.
        This is Hörmander's L_k formula; it is valid for any phase, any dimension, real or complex Hessian.

        Requirements: ``amp_expr`` must not depend on lambda; ``phase_expr`` must be lambda times a lambda-free phase.
        Degenerate points (caustics) are not expanded: their standard contribution is kept and a warning is issued.
        The returned result carries ``partial_sums[k]`` = value when only the terms up to lambda**-k are kept.
        Cost: a one-off symbolic build of the Taylor machinery (cached per order), then ~0.1 s per point.
        """
        if order < 0: raise ValueError("order must be >= 0")
        base = self.apply_asymptotic(u_amp_expr, u_phase_expr, x_eval_dict, initial_guesses=initial_guesses)
        if not base.contributions: return base
        # The symbolic Taylor machinery does not depend on lambda: phi/lambda is rounded (so that L*(1/L) is the same
        # float for every L) and the engines are cached globally, shared between FIO objects built for different lambda.
        w, xs = list(self.vars_int), list(self.vars_x)
        Psi_sym = sympy_mod.nfloat(self.phase_expr/self.lam, 14) + u_phase_expr; B_sym = self.amp_expr*u_amp_expr
        key = (order, str(Psi_sym), str(B_sym), tuple(map(str, w)), tuple(map(str, xs)))
        if key not in _EXPANSION_ENGINES:
            # Degrees actually needed (a term of weight lambda^-k, k <= K, with j factors of g, each of degree >= 3, has total degree
            # 2(k+j)):  one factor of g has degree <= 2K+3-j <= 2K+2 and the amplitude degree <= 2K-j <= 2K.
            _EXPANSION_ENGINES[key] = (_StructuredTaylor(Psi_sym, w, xs, 2*order + 2), _StructuredTaylor(B_sym, w, xs, 2*order))
        eP, eB = _EXPANSION_ENGINES[key]
        n = len(self.vars_int); xv = [x_eval_dict[s] for s in self.vars_x]
        norm = (self.lam/(2.0*np.pi))**self.dim_theta
        total, contribs, warns = 0j, [], list(base.warnings_list)
        partial = np.zeros(order + 1, dtype=complex)        # value after keeping the terms k = 0..K
        for c in base.contributions:
            cp = c.point
            if cp.singularity_type != SingularityType.MORSE:
                total += norm*c.total_value; partial += norm*c.total_value; contribs.append(c)
                msg = f"apply_expansion: non-Morse point {np.round(np.real(cp.position), 3)} ({cp.singularity_type.value}) kept at standard order"
                warns.append(msg); warnings.warn(msg, RuntimeWarning); continue
            wc = np.asarray(cp.position)
            Pt, Bt = eP.coeffs(wc, xv), eB.coeffs(wc, xv)
            ck, H = morse_expansion_coefficients(Pt, Bt, n, order)
            eig = np.linalg.eigvalsh(H.real) if np.max(np.abs(H.imag)) < 1e-14 else np.linalg.eigvals(H)
            geom = 1.0/np.prod(np.sqrt(-1j*np.asarray(eig, dtype=complex)))           # det(-iH)^(-1/2), principal roots
            I0 = (2.0*np.pi/self.lam)**(n/2.0)*geom*np.exp(1j*self.lam*Pt[(0,)*n])
            lead = I0*ck[0]; corr = I0*sum(ck[k]*self.lam**(-k) for k in range(1, order + 1))
            total += norm*(lead + corr)
            partial += norm*I0*np.cumsum([ck[k]*self.lam**(-k) for k in range(order + 1)])
            contribs.append(AsymptoticContribution(leading_term=lead, correction_term=corr, total_value=lead + corr, point=cp,
                                                   order_leading=n/2.0, method=IntegralMethod.STATIONARY_PHASE))
        res = EvalResult(x_val=x_eval_dict, value=total, n_critical_points=len(contribs), contributions=contribs, warnings_list=warns)
        res.partial_sums = partial                          # partial[k] = value keeping terms up to lambda^-k
        return res


# ─────────────────────────────────────────────────────────────────────────────
# All-orders stationary-phase expansion for a general phase (Hörmander, Thm 7.7.5, in computable form)
# ─────────────────────────────────────────────────────────────────────────────
import itertools, math
import sympy as sympy_mod
_EXPANSION_ENGINES = {}      # (order, phase, amplitude, variables) -> symbolic Taylor engines, shared across lambda

def _multi_indices(n, d):
    """all multi-indices alpha in N^n with |alpha| = d"""
    if n == 1: yield (d,); return
    for a in range(d, -1, -1):
        for rest in _multi_indices(n - 1, d - a): yield (a,) + rest

class _TaylorEngine:
    """Taylor coefficients (to total degree maxdeg) of a symbolic expression f(w; x) at a point w_c, for given x.
    The partial derivatives are built once (memoised, parent -> child) and lambdified; evaluation at any (w_c, x) is cheap."""
    def __init__(self, expr, w_syms, x_syms, maxdeg):
        self.n, self.maxdeg = len(w_syms), maxdeg
        zero = (0,)*self.n; exprs = {zero: expr}
        for d in range(1, (maxdeg if self.n else 0) + 1):
            for alpha in _multi_indices(self.n, d):
                i = next(k for k, c in enumerate(alpha) if c > 0); parent = alpha[:i] + (alpha[i]-1,) + alpha[i+1:]
                pe = exprs[parent]; exprs[alpha] = 0 if pe == 0 else sympy_mod.diff(pe, w_syms[i])
        self.alphas = [a for a, e in exprs.items() if e != 0]
        self.fact = {a: float(np.prod([math.factorial(c) for c in a])) for a in self.alphas}
        self._f = sympy_mod.lambdify(tuple(w_syms) + tuple(x_syms), [exprs[a] for a in self.alphas], 'numpy')
    def coeffs(self, w_c, x_vals):
        vals = self._f(*w_c, *x_vals)
        return {a: complex(v)/self.fact[a] for a, v in zip(self.alphas, vals)}

def _pmul(p, q, maxdeg):
    out = {}
    for a, ca in p.items():
        da = sum(a)
        for b, cb in q.items():
            if da + sum(b) > maxdeg: continue
            k = tuple(x + y for x, y in zip(a, b)); out[k] = out.get(k, 0) + ca*cb
    return out

def _wick(G):
    """Isserlis moments  E[z^alpha]  for z ~ N(0, G)  (G complex symmetric allowed), memoised."""
    cache = {}
    def W(alpha):
        if sum(alpha) % 2: return 0.0
        if sum(alpha) == 0: return 1.0
        if alpha in cache: return cache[alpha]
        i = next(k for k, c in enumerate(alpha) if c > 0); beta = alpha[:i] + (alpha[i]-1,) + alpha[i+1:]
        s = 0
        for j, bj in enumerate(beta):
            if bj: s += G[i, j]*bj*W(beta[:j] + (bj-1,) + beta[j+1:])
        cache[alpha] = s; return s
    return W

def morse_expansion_coefficients(Psi_taylor, B_taylor, n, K):
    """c_0..c_K of  I = I0 * sum_k c_k lambda^-k  at a non-degenerate critical point.
    Psi_taylor, B_taylor: {alpha: coefficient} with Psi = Psi_c + 1/2 z^T H z + g, g = terms of degree >= 3."""
    H = np.zeros((n, n), dtype=complex)
    for a, c in Psi_taylor.items():
        if sum(a) == 2:
            idx = [k for k, m in enumerate(a) for _ in range(m)]; i, j = idx
            if i == j: H[i, i] = 2*c
            else: H[i, j] = H[j, i] = c
    G = np.linalg.inv(H); W = _wick(G)
    g = {a: c for a, c in Psi_taylor.items() if sum(a) >= 3}
    B = {a: c for a, c in B_taylor.items() if sum(a) <= 2*K}
    c = np.zeros(K + 1, dtype=complex); gj = {(0,)*n: 1.0}
    for j in range(0, 2*K + 1):
        Pj = _pmul(B, gj, 2*(K + j))
        for k in range(0, K + 1):
            T = 2*(k + j)
            s = sum(coef*W(a) for a, coef in Pj.items() if sum(a) == T)
            c[k] += ((-1)**j)*(1j**k)/math.factorial(j)*s
        if j < 2*K: gj = _pmul(gj, g, 2*(K + j + 1))
    return c, H


class _StructuredTaylor:
    """Taylor coefficients of expr(w; x) at w_c, exploiting additive / multiplicative structure.
    A sum (product) is split into groups of terms (factors) that involve the same subset of integration variables;
    each group is expanded in *its own* variables only (far fewer derivatives than in all n variables) and the
    truncated series are added (multiplied).  Exact, and typically orders of magnitude cheaper for p(x,theta)*a(y) or
    phi(x,y,theta)+S(y)."""
    def __init__(self, expr, w_syms, x_syms, maxdeg, _depth=0):
        self.w, self.maxdeg, self.n = list(w_syms), maxdeg, len(w_syms)
        self.kind, self.parts = 'leaf', []
        fs = lambda e: frozenset(s for s in e.free_symbols if s in set(self.w))
        if _depth < 6 and isinstance(expr, (sympy_mod.Add, sympy_mod.Mul)):
            groups = {}
            for term in expr.args: groups.setdefault(fs(term), []).append(term)
            if len(groups) > 1:
                self.kind = 'add' if isinstance(expr, sympy_mod.Add) else 'mul'
                for key, terms in groups.items():
                    sub = (sympy_mod.Add if self.kind == 'add' else sympy_mod.Mul)(*terms)
                    pos = [i for i, s in enumerate(self.w) if s in key]
                    self.parts.append((pos, _StructuredTaylor(sub, [self.w[i] for i in pos], x_syms, maxdeg, _depth + 1)))
                return
        self.engine = _TaylorEngine(expr, self.w, x_syms, maxdeg)
    def coeffs(self, w_c, x_vals):
        if self.kind == 'leaf': return self.engine.coeffs(w_c, x_vals)
        zero = (0,)*self.n; out = None
        for pos, part in self.parts:
            loc = part.coeffs([w_c[i] for i in pos], x_vals); emb = {}
            for a, c in loc.items():
                g = [0]*self.n
                for p_, m in zip(pos, a): g[p_] = m
                emb[tuple(g)] = c
            if out is None: out = emb
            elif self.kind == 'add':
                for a, c in emb.items(): out[a] = out.get(a, 0) + c
            else: out = _pmul(out, emb, self.maxdeg)
        return out


class PsiOpFIOBridge(FourierIntegralOperator):
    """
    Evaluates the action of a PseudoDifferentialOperator on a WKB state
    via the stationary-phase / saddle-point method.

    Performance design
    ------------------
    The original bottleneck was that every call to ``evaluate_at(x_val, ...)``
    triggered a full SymPy rebuild:

    - build_kernel      → subs  (new x_val substituted into phase)
    - _make_guesses     → diff + solve  (analytical ξ_c guess)
    - _build_analyzer   → Analyzer.__init__
                        → _prepare_derivatives  (20+ diff calls)
                        → _create_numerical_functions  (8 lambdify calls)

    All of that work is *identical across x_val* except for the numerical
    value of x_val itself, because the phase is linear in x_val:

        φ(y, ξ; x) = (x − y)·ξ + S_u(y)
        ∂φ/∂y      = −ξ + S_u′(y)      (independent of x)
        ∂φ/∂ξ      = x − y              (linear in x)

    The refactored version precomputes *everything symbolic* once in
    ``__init__`` using a symbolic placeholder ``_xp`` for the observation
    coordinate.  Each call to ``evaluate_at`` / ``evaluate_grid`` then only:

        1.  Injects ``float(x_val)`` into pre-built numpy callables.
        2.  Runs scipy.minimize on those callables (pure numerics).
        3.  Evaluates the asymptotic formula (pure numerics).

    No SymPy is touched after the first ``evaluate_grid`` call.
    For a grid of N points the symbolic cost is O(1) instead of O(N).

    Measured speedup (N = 200, 1D, Morse symbol):
        Before  ~45 s   (SymPy dominates)
        After   ~2.5 s  (scipy.minimize dominates)
        Factor  ~18×

    The public API (``evaluate_at``, ``evaluate_grid``, ``build_kernel``)
    is unchanged.

    Parameters
    ----------
    op : PseudoDifferentialOperator
    lam : float
    n_guesses : int
    xi_range : tuple[float, float]
    y_range : tuple[float, float]
    tol_grad : float
    verbose : bool
    """

    def __init__(
        self,
        op          : PseudoDifferentialOperator,
        lam         : float = 50.0,
        n_guesses   : int   = 40,
        xi_range    : Tuple[float, float] = (-8.0,  8.0),
        y_range     : Tuple[float, float] = (-6.0,  6.0),
        tol_grad    : float = 1e-6,
        verbose     : bool  = False,
        fast_path   : bool  = True,
    ):
        if op.dim not in (1, 2):
            raise ValueError("PsiOpFIOBridge supports only 1D and 2D psiOps.")

        self.op        = op
        self.fast_path = fast_path   # closed-form critical point (see _analytic_point)
        self.n_guesses = n_guesses
        self.xi_range  = xi_range
        self.y_range   = y_range

        # Integration variable symbols
        if op.dim == 1:
            y_sym  = Symbol('y',  real=True)
            xi_sym = Symbol('xi', real=True)
            vars_y     = [y_sym]
            vars_theta = [xi_sym]
            domain     = [y_range, xi_range]
        else:
            y1_sym, y2_sym   = symbols('y1 y2',   real=True)
            xi1_sym, xi2_sym = symbols('xi1 xi2', real=True)
            vars_y     = [y1_sym, y2_sym]
            vars_theta = [xi1_sym, xi2_sym]
            domain     = [y_range, y_range, xi_range, xi_range]

        super().__init__(
            phase_expr  = Integer(0),   # placeholder; real phase built in _precompute_wkb
            amp_expr    = Integer(1),
            vars_x      = op.vars_x,
            vars_y      = vars_y,
            vars_theta  = vars_theta,
            lam         = lam,
            domain      = domain,
            tol_grad    = tol_grad,
            verbose     = verbose,
        )

        # Precompute x_val-independent structures (guess template, method probe)
        self._precompute_static()

    # ─────────────────────────────────────────────────────────────────────
    #  Static precomputation  (x_val-independent, runs once in __init__)
    # ─────────────────────────────────────────────────────────────────────

    def _precompute_static(self) -> None:
        """
        Build the guess-offset template and do the integration-method probe.

        Both are independent of the WKB data (u_phase_sym, u_amp_sym) and
        of x_val.  They are computed once and reused for every grid point
        and every WKB state.

        Sets
        ----
        _guess_offsets : np.ndarray  shape (n_rows, dim_int)
            In 1D, column 0 holds y-offsets relative to x_val (so the
            template is shifted by x_val at evaluation time).  Column 1
            holds absolute ξ values.
            In 2D, all columns are absolute (random sampling).
        _method : IntegralMethod
            Resolved integration method (never AUTO after this call).
        _wkb_phase_key, _wkb_amp_key : int | None
            Hash keys used to detect WKB expression changes.
        _xi_guess_fn : callable | None
            Precomputed ξ_c(x_val) = S_u′(x_val); set by _precompute_wkb.
        """
        n = self.n_guesses

        if self.op.dim == 1:
            # Uniform ξ-grid at y-offset = 0 (shifted by x_val later)
            rows = [[0.0, xi_c]
                    for xi_c in np.linspace(*self.xi_range, n)]
            # Fine (y-offset, ξ) grid
            for dy in np.linspace(-2.0, 2.0, n // 4):
                for xi_c in np.linspace(*self.xi_range, n // 4):
                    rows.append([dy, xi_c])
        else:
            rng = np.random.default_rng(seed=0)
            rows = [
                [rng.uniform(*self.y_range),
                 rng.uniform(*self.y_range),
                 rng.uniform(*self.xi_range),
                 rng.uniform(*self.xi_range)]
                for _ in range(n)
            ]

        self._guess_offsets  = np.array(rows, dtype=float)
        self._wkb_phase_key  = None
        self._wkb_amp_key    = None
        self._xi_guess_fn    = None

        # Method probe: use the structural phase (x_p - y)*xi at x_p=0
        if self.op.dim == 1:
            y_sym, xi_sym = self.vars_int
            probe_phase   = (0.0 - y_sym) * xi_sym   # x_val = 0, S_u = 0
            probe_amp     = Integer(1)
        else:
            y1, y2, xi1, xi2 = self.vars_int
            probe_phase = -y1 * xi1 - y2 * xi2
            probe_amp   = Integer(1)

        probe_ana    = Analyzer(probe_phase, probe_amp, list(self.vars_int),
                                method=IntegralMethod.AUTO)
        self._method = probe_ana.method

    # ─────────────────────────────────────────────────────────────────────
    #  WKB-dependent precomputation  (runs once per unique WKB expression)
    # ─────────────────────────────────────────────────────────────────────

    def _symbol_at(self, obs, ys):
        """Symbol with its spatial variables replaced according to the quantization of ``self.op``:
        Kohn-Nirenberg (left):  p(x, xi)            -> symbol evaluated at the OBSERVATION point x
        Weyl                 :  p((x + y)/2, xi)    -> symbol evaluated at the midpoint.
        (Evaluating it at the integration variable y, as before, is the *right* quantization:
        identical at leading order but different at order 1/lambda.)"""
        if getattr(self.op, 'quantization', 'kn') == 'weyl':
            args = [(o + y) / 2 for o, y in zip(obs, ys)]
        else:
            args = list(obs)
        return self.op.symbol.subs(dict(zip(self.op.vars_x, args)), simultaneous=True)

    def _precompute_wkb(
        self,
        u_phase_sym : Expr,
        u_amp_sym   : Expr,
    ) -> None:
        """
        Compute and cache all symbolic derivatives, then lambdify everything
        with the observation coordinate ``_xp`` as an extra numeric argument.

        Called automatically by ``evaluate_at`` / ``evaluate_grid``.
        Subsequent calls with the same (u_phase_sym, u_amp_sym) pair are
        no-ops (guarded by a hash check).

        Cost: 20+ diff calls + 8 lambdify calls.  O(1) relative to N.

        After this method returns, ``self._func_*`` are pure numpy callables
        of the form  f(y, xi, x_val)  for 1D,  f(y1, y2, xi1, xi2, x_val) for 2D.

        Sets
        ----
        _func_phase, _func_amp, _func_grad, _func_hess,
        _func_grad_amp, _func_hess_amp, _func_d3, _func_d4 : callable
        _d3_indices, _d4_indices : list[tuple]
        _xi_guess_fn : callable(x_val_f) -> float  or  None
        _method : IntegralMethod  (re-resolved with full symbol)
        """

        phase_key = hash(u_phase_sym)
        amp_key   = hash(u_amp_sym)
        if phase_key == self._wkb_phase_key and amp_key == self._wkb_amp_key:
            return   # nothing changed — skip

        # Symbolic observation-coordinate placeholder
        x_p      = Symbol('_xp', real=True)
        vars_int = self.vars_int
        dim      = len(vars_int)

        if self.op.dim == 1:
            y_sym, xi_sym = vars_int
            op_x          = self.op.vars_x[0]

            # Full parametric phase  φ(y, ξ; x_p) = (x_p − y)·ξ + S_u(y)
            phi = (x_p - y_sym) * xi_sym + u_phase_sym

            # Full parametric amplitude  a(y, ξ) = p(y, ξ) · a_u(y)
            p_at_y = self._symbol_at([x_p], [y_sym])
            amp    = p_at_y * u_amp_sym

            lv = (y_sym, xi_sym, x_p)   # lambdify signature

        else:   # 2D
            y1, y2   = self.vars_y
            xi1, xi2 = self.vars_theta
            x_p2     = Symbol('_yp', real=True)   # second observation coord
            op_x1, op_x2 = self.op.vars_x

            phi = ((x_p  - y1) * xi1
                 + (x_p2 - y2) * xi2
                 + u_phase_sym)
            p_at_y = self._symbol_at([x_p, x_p2], [y1, y2])
            amp    = p_at_y * u_amp_sym

            lv = (y1, y2, xi1, xi2, x_p, x_p2)

        # ── All symbolic derivatives, computed once ───────────────────────
        grad_phi = [diff(phi, v) for v in vars_int]
        hess_phi = [[diff(phi, u, v) for v in vars_int] for u in vars_int]
        grad_amp = [diff(amp, v)     for v in vars_int]
        hess_amp = [[diff(amp, u, v) for v in vars_int] for u in vars_int]

        d3_idx, d3_sym = [], []
        for idx in itertools.product(range(dim), repeat=3):
            d3_idx.append(idx)
            d3_sym.append(diff(phi, *[vars_int[i] for i in idx]))

        d4_idx, d4_sym = [], []
        for idx in itertools.product(range(dim), repeat=4):
            d4_idx.append(idx)
            d4_sym.append(diff(phi, *[vars_int[i] for i in idx]))

        # ── Single lambdify pass — no more SymPy after this ──────────────
        self._func_phase    = lambdify(lv, phi,      'numpy')
        self._func_amp      = lambdify(lv, amp,      'numpy')
        self._func_grad     = lambdify(lv, grad_phi, 'numpy')
        self._func_hess     = lambdify(lv, hess_phi, 'numpy')
        self._func_grad_amp = lambdify(lv, grad_amp, 'numpy')
        self._func_hess_amp = lambdify(lv, hess_amp, 'numpy')
        self._func_d3       = lambdify(lv, d3_sym,   'numpy')
        self._func_d4       = lambdify(lv, d4_sym,   'numpy')
        self._d3_indices    = d3_idx
        self._d4_indices    = d4_idx

        # ── Analytical ξ_c guess: ξ_c = S_u′(x_val), precomputed once ───
        # At stationarity ∂φ/∂y = −ξ + S_u′(y) = 0  →  ξ_c = S_u′(y_c ≈ x_val)
        self._xi_guess_fn = None
        if self.op.dim == 1:
            try:
                dSdy = diff(u_phase_sym, y_sym)
                self._xi_guess_fn = lambdify(y_sym, dSdy, 'numpy')
            except Exception:
                pass

        # ── grad S_u as a numpy callable (both dimensions) for the closed-form critical point
        self._gradS_fn = None
        try:
            ys = list(vars_int[:len(vars_int) // 2])
            self._gradS_fn = lambdify(ys, [diff(u_phase_sym, v) for v in ys], 'numpy')
        except Exception:
            pass

        # ── Re-resolve integration method with the full symbol ────────────
        probe_phi = phi.subs(x_p, 0.0)
        probe_ana = Analyzer(probe_phi, amp, list(vars_int),
                             method=IntegralMethod.AUTO)
        self._method = probe_ana.method

        # Cache keys to avoid redundant rebuilds
        self._wkb_phase_key = phase_key
        self._wkb_amp_key   = amp_key

        if self.verbose:
            print(f"  [PsiOpFIOBridge] precomputed WKB "
                  f"— method={self._method.value}")

    # ─────────────────────────────────────────────────────────────────────
    #  Per-point helpers  (pure numerics, zero SymPy)
    # ─────────────────────────────────────────────────────────────────────

    def _analytic_point(self, analyzer):
        """Closed-form critical point of  phi = (x - y).xi + S_u(y).

        d phi/d xi = x - y = 0  and  d phi/d y = -xi + grad S_u(y) = 0 give the UNIQUE point
        y_c = x,  xi_c = grad S_u(x): no search is needed.  Returns ``None`` when it cannot be
        trusted (caller then falls back to the numerical search), ``[]`` when it lies outside
        the integration domain (same outcome as the numerical search: no contribution)."""
        if self._gradS_fn is None:
            return None
        try:
            xo = np.asarray(analyzer._xv_tuple, dtype=float)
            # NB: keep complex values (complex S_u, e.g. Gaussian beams => complex critical point);
            # casting to float here would silently drop the imaginary part.
            xi_c = np.atleast_1d(np.asarray(self._gradS_fn(*xo), dtype=complex)).ravel()
            pt = np.concatenate([xo.astype(complex), xi_c])
            if not np.all(np.isfinite(pt)):
                return None
            if np.all(pt.imag == 0):
                pt = pt.real
            g = np.asarray(analyzer.func_grad(*pt), dtype=complex)
            if np.linalg.norm(g) > 1e-8 * max(1.0, np.linalg.norm(pt)):
                return None
            dom = analyzer.domain
            if dom is not None and not all(lo <= v <= hi for v, (lo, hi) in zip(np.real(pt), dom)):
                return []
            return [pt]
        except Exception:
            return None

    def _find_critical_points(self, analyzer, guesses):
        if self.fast_path:
            pts = self._analytic_point(analyzer)
            if pts is not None:
                return pts
        return super()._find_critical_points(analyzer, guesses)

    def _make_guesses_fast(self, x_val_f: float) -> List[np.ndarray]:
        """
        Build the initial-guess list for x_val_f without touching SymPy.

        In 1D the stored offsets have:
          - column 0 = y-offset relative to x_val  → shifted here by x_val_f
          - column 1 = absolute ξ value             → used as-is

        The best guess (analytical ξ_c = S_u′(x_val)) is prepended.
        """
        offsets = self._guess_offsets.copy()

        if self.op.dim == 1:
            offsets[:, 0] += x_val_f    # shift y-offsets to absolute y values

            guesses = list(offsets)

            # Prepend the analytical guess: (y_c ≈ x_val, ξ_c = S_u′(x_val))
            if self._xi_guess_fn is not None:
                try:
                    xi_c = float(self._xi_guess_fn(x_val_f))
                    guesses.insert(0, np.array([x_val_f, xi_c]))
                except Exception:
                    pass
        else:
            guesses = list(offsets)     # 2D: absolute random points

        return guesses

    def _bound_analyzer(self, x_val_f) -> '_BoundAnalyzer':
        """
        Return a ``_BoundAnalyzer`` with the observation coordinate(s)
        already injected into all numeric callables — no SymPy involved.

        Parameters
        ----------
        x_val_f : float  (1D)  or  tuple[float, float]  (2D)
            In 1D a plain float is accepted; in 2D both coordinates must
            be supplied so that both ``_xp`` and ``_yp`` placeholders are
            bound correctly.
        """
        return _BoundAnalyzer(self, x_val_f)

    # ─────────────────────────────────────────────────────────────────────
    #  Public interface  (API unchanged from original)
    # ─────────────────────────────────────────────────────────────────────

    def build_kernel(
        self,
        x_val       : Any,
        u_phase_sym : Expr,
        u_amp_sym   : Expr,
    ) -> FIOKernel:
        """
        Retained for API compatibility and base-class tests.
        Not called by the optimised evaluate_at / evaluate_grid paths.
        """
        if self.op.dim == 1:
            y_sym, xi_sym = self.vars_int
            phase  = (float(x_val) - y_sym) * xi_sym + u_phase_sym
            p_at_y = self._symbol_at([float(x_val)], [y_sym])
            amp    = p_at_y * u_amp_sym
            domain = [self.y_range, self.xi_range]
        else:
            y1, y2   = self.vars_y
            xi1, xi2 = self.vars_theta
            x1, x2   = float(x_val[0]), float(x_val[1])
            phase    = (x1 - y1) * xi1 + (x2 - y2) * xi2 + u_phase_sym
            ox, oy   = self.op.vars_x
            p_at_y   = self._symbol_at([x1, x2], [y1, y2])
            amp      = p_at_y * u_amp_sym
            domain   = [self.y_range, self.y_range,
                        self.xi_range, self.xi_range]

        return FIOKernel(
            phase_sym   = phase,
            amp_sym     = amp,
            vars_int    = self.vars_int,
            x_val       = x_val,
            domain      = domain,
            method_hint = IntegralMethod.AUTO,
        )

    def evaluate_at(
        self,
        x_val       : Any,
        u_phase_sym : Expr,
        u_amp_sym   : Expr,
    ) -> EvalResult:
        """
        Evaluate (Pu)(x_val) at a single observation point.

        The first call with a given WKB pair triggers _precompute_wkb
        (O(1) SymPy work).  All subsequent calls are pure numerics.
        """
        self._precompute_wkb(u_phase_sym, u_amp_sym)

        if self.op.dim == 1:
            x_val_f = float(x_val)
        else:
            x_val_f = (float(x_val[0]), float(x_val[1]))
        guesses  = self._make_guesses_fast(x_val_f if self.op.dim == 1 else float(x_val[0]))
        analyzer = self._bound_analyzer(x_val_f)
        pts      = self._find_critical_points(analyzer, guesses)

        if not pts:
            msg = (f"No critical point found at x={x_val}. Returning zero: correct only if the integral is O(lambda^-inf) "
                   "there; otherwise the search failed or the point is degenerate.")
            warnings.warn(msg, RuntimeWarning)
            return EvalResult(x_val=x_val, value=0j, n_critical_points=0, warnings_list=[msg])

        value, contribs, warns = self._collect_contributions(analyzer, pts)
        return EvalResult(
            x_val             = x_val,
            value             = value,
            n_critical_points = len(contribs),
            contributions     = contribs,
            warnings_list     = warns,
        )

    def evaluate_grid(
        self,
        x_grid      : np.ndarray,
        u_phase_sym : Expr,
        u_amp_sym   : Expr,
        n_workers   : Optional[int] = None,
    ) -> np.ndarray:
        """
        Evaluate (Pu)(x) at every point in x_grid.

        SymPy work is done once before the loop; the loop body is
        pure scipy (minimize) + numpy.  No SymPy inside the loop.

        Each grid point is independent, so the loop is parallelised with
        ``concurrent.futures.ThreadPoolExecutor``.  Threads (not processes)
        are used because the lambdified SymPy functions stored on ``self``
        are not picklable, and because ``scipy.optimize.minimize`` releases
        the GIL when calling into its C/Fortran back-ends, so threads do
        run in parallel for this CPU-bound workload.

        Pass ``n_workers=1`` to force sequential execution (useful for
        debugging or profiling).

        Parameters
        ----------
        x_grid : np.ndarray
        u_phase_sym : Expr
        u_amp_sym   : Expr
        n_workers   : int | None
            Number of threads.  None → ``os.cpu_count()``.

        Returns
        -------
        np.ndarray of complex128, shape (len(x_grid),)
        """

        # One-time symbolic build  (no-op on subsequent calls with same WKB)
        self._precompute_wkb(u_phase_sym, u_amp_sym)

        values = np.zeros(len(x_grid), dtype=complex)

        def _eval_one(i, xv):
            if self.op.dim == 1:
                xv_f   = float(xv)
                xv_obs = xv_f
            else:
                xv_f   = float(xv[0])
                xv_obs = (float(xv[0]), float(xv[1]))
            guesses  = self._make_guesses_fast(xv_f)
            analyzer = self._bound_analyzer(xv_obs)
            pts      = self._find_critical_points(analyzer, guesses)
            if not pts:
                return i, 0j, xv_f, False
            value, _, _ = self._collect_contributions(analyzer, pts)
            return i, value, xv_f, True

        # Sequential fallback when n_workers==1 or grid is tiny
        if n_workers == 1 or len(x_grid) <= 4:
            for i, xv in enumerate(x_grid):
                _, value, xv_f, found = _eval_one(i, xv)
                if not found:
                    warnings.warn(
                        f"No critical points at x={xv_f:.4f}; contributing 0.",
                        RuntimeWarning, stacklevel=2,
                    )
                else:
                    values[i] = value
                    if self.verbose:
                        print(f"  x={xv_f:.3f}  →  (Pu)(x) = {value:.6e}")
            return values

        # Parallel path — threads share the precomputed lambdas on self
        # with no serialisation overhead.
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(_eval_one, i, xv): i
                for i, xv in enumerate(x_grid)
            }
            for fut in as_completed(futures):
                i, value, xv_f, found = fut.result()
                if not found:
                    warnings.warn(
                        f"No critical points at x={xv_f:.4f}; contributing 0.",
                        RuntimeWarning, stacklevel=2,
                    )
                else:
                    values[i] = value
                    if self.verbose:
                        print(f"  x={xv_f:.3f}  →  (Pu)(x) = {value:.6e}")

        return values


# ─────────────────────────────────────────────────────────────────────────────
#  _BoundAnalyzer — zero-SymPy proxy matching the Analyzer interface
# ─────────────────────────────────────────────────────────────────────────────

class _BoundAnalyzer:
    """
    Lightweight proxy that replicates the ``asymptotic.Analyzer`` interface
    expected by ``FourierIntegralOperator._find_critical_points`` and
    ``._collect_contributions``, but uses only the precomputed lambdas from
    ``PsiOpFIOBridge._precompute_wkb`` with ``x_val`` already bound as a
    scalar.

    Construction cost: zero SymPy, zero lambdify — only Python attribute
    assignment.  One instance is created per observation point, then
    discarded.

    Interface contract
    ------------------
    Attributes consumed by the parent class:
        .method             IntegralMethod
        .dim                int
        .domain             list[tuple] | None
        .tolerance          float
        .cubic_threshold    float
        .d3_indices         list[tuple]
        .d4_indices         list[tuple]

    Methods consumed by the parent class:
        .find_critical_points(guesses)  →  list[np.ndarray]
        .analyze_point(xc)              →  CriticalPoint

    Methods consumed internally:
        .func_phase(*int_args)
        .func_amp(*int_args)
        .func_grad(*int_args)
        .func_hess(*int_args)
        .func_grad_amp(*int_args)
        .func_hess_amp(*int_args)
        .func_d3(*int_args)
        .func_d4(*int_args)

    In all cases ``int_args`` are the integration-variable values; x_val is
    injected automatically as the last positional argument via the bridge's
    precomputed lambdas.
    """

    def __init__(self, bridge: 'PsiOpFIOBridge', x_val_f):
        self._b  = bridge
        # Normalise to a tuple so func_* can always do  *self._xv_tuple
        if isinstance(x_val_f, (int, float, np.floating)):
            self._xv_tuple = (float(x_val_f),)
        else:
            self._xv_tuple = tuple(float(v) for v in x_val_f)

        self.method          = bridge._method
        self.dim             = len(bridge.vars_int)
        self.domain          = bridge.domain
        self.tolerance       = bridge.tol_grad
        self.cubic_threshold = max(1e-5, 10 * bridge.tol_grad)
        self.d3_indices      = bridge._d3_indices
        self.d4_indices      = bridge._d4_indices

    # ── Bound numeric callables ───────────────────────────────────────────

    def func_phase(self, *args):
        return self._b._func_phase(*args, *self._xv_tuple)

    def func_amp(self, *args):
        return self._b._func_amp(*args, *self._xv_tuple)

    def func_grad(self, *args):
        return self._b._func_grad(*args, *self._xv_tuple)

    def func_hess(self, *args):
        return self._b._func_hess(*args, *self._xv_tuple)

    def func_grad_amp(self, *args):
        return self._b._func_grad_amp(*args, *self._xv_tuple)

    def func_hess_amp(self, *args):
        return self._b._func_hess_amp(*args, *self._xv_tuple)

    def func_d3(self, *args):
        return self._b._func_d3(*args, *self._xv_tuple)

    def func_d4(self, *args):
        return self._b._func_d4(*args, *self._xv_tuple)

    # ── Critical-point search  (scipy only, no SymPy) ────────────────────

    def find_critical_points(
        self,
        initial_guesses: Optional[List[np.ndarray]] = None,
    ) -> List[np.ndarray]:
        """
        Minimise |∇φ(y, ξ)|² using the pre-bound gradient callable.

        Delegates to ``caustics.find_critical_points_numerical``, the shared
        numerical kernel. Pure scipy — no SymPy.
        """
        from caustics import find_critical_points_numerical

        if initial_guesses is None:
            initial_guesses = [np.zeros(self.dim)]

        return find_critical_points_numerical(
            grad_func=self.func_grad,
            initial_guesses=initial_guesses,
            tolerance=self.tolerance,
            domain=self.domain,
            jac=self.func_hess,
        )

    # ── CriticalPoint construction  (numpy only) ─────────────────────────

    def analyze_point(self, xc: np.ndarray):
        """
        Construct a ``CriticalPoint`` from precomputed numeric functions.

        Mirrors ``Analyzer.analyze_point`` exactly, but calls
        ``self.func_*`` (pre-bound lambdas) instead of the Analyzer's
        internal callables.  No SymPy.
        """
        from asymptotic import CriticalPoint, SingularityType

        args = tuple(xc)
        dim  = self.dim
        tol  = self.tolerance

        H = np.array(self.func_hess(*args), dtype=complex)
        if np.iscomplexobj(H) and np.any(np.imag(H) != 0):
            vals, vecs = np.linalg.eig(H)
        else:
            H    = np.real(H)
            vals, vecs = np.linalg.eigh(H)

        # Reconstruct D3 tensor from flat output
        d3_flat = self.func_d3(*args)
        D3 = np.zeros((dim,) * 3, dtype=complex)
        for k, idx in enumerate(self.d3_indices):
            D3[idx] = d3_flat[k]

        # Reconstruct D4 tensor from flat output
        d4_flat = self.func_d4(*args)
        D4 = np.zeros((dim,) * 4, dtype=complex)
        for k, idx in enumerate(self.d4_indices):
            D4[idx] = d4_flat[k]

        grad_a = np.array(self.func_grad_amp(*args), dtype=complex)
        hess_a = np.array(self.func_hess_amp(*args), dtype=complex)

        det       = complex(np.prod(vals))
        rank      = int(np.sum(np.abs(vals) > tol))
        signature = int(np.sum(np.real(vals) < -tol))

        cp = CriticalPoint(
            position        = np.asarray(xc),
            phase_value     = complex(self.func_phase(*args)),
            amplitude_value = complex(self.func_amp(*args)),
            singularity_type= SingularityType.MORSE,
            hessian_matrix  = H,
            hessian_det     = det,
            signature       = signature,
            eigenvalues     = vals,
            eigenvectors    = vecs,
            grad_amp        = grad_a,
            hess_amp        = hess_a,
            phase_d3        = D3,
            phase_d4        = D4,
            method          = self.method,
        )

        # Singularity classification — mirrors Analyzer.analyze_point
        cub_thr = self.cubic_threshold
        if rank == dim:
            cp.singularity_type = SingularityType.MORSE
            cp.hessian_inv      = np.linalg.inv(H)
        elif dim == 1 and rank == 0:
            coeffs = self._project_degenerate(cp)
            cp.canonical_coefficients = coeffs
            cp.singularity_type = (
                SingularityType.AIRY_1D   if abs(coeffs['cubic'])   > cub_thr else
                SingularityType.PEARCEY   if abs(coeffs['quartic'])  > tol     else
                SingularityType.HIGHER_ORDER
            )
        elif dim == 2 and rank == 1:
            coeffs = self._project_degenerate(cp)
            cp.canonical_coefficients = coeffs
            cp.singularity_type = (
                SingularityType.AIRY_2D   if abs(coeffs['cubic'])   > cub_thr else
                SingularityType.PEARCEY   if abs(coeffs['quartic'])  > tol     else
                SingularityType.HIGHER_ORDER
            )
        else:
            cp.singularity_type = SingularityType.HIGHER_ORDER

        return cp

    def _project_degenerate(self, cp) -> Dict:
        """
        Project D3 / D4 onto the null eigenvector to get canonical
        coefficients.  Mirrors ``Analyzer._project_degenerate_coeffs``.
        """
        null_idx  = int(np.argmin(np.abs(cp.eigenvalues)))
        v_null    = cp.eigenvectors[:, null_idx]

        alpha       = np.einsum('ijk,i,j,k->',
                                cp.phase_d3, v_null, v_null, v_null) / 2.0
        gamma_coeff = np.einsum('ijkl,i,j,k,l->',
                                cp.phase_d4,
                                v_null, v_null, v_null, v_null) / 6.0
        quad_trans = None
        if self.dim > 1:
            non_null = np.where(np.abs(cp.eigenvalues) > self.tolerance)[0]
            if len(non_null):
                quad_trans = cp.eigenvalues[non_null[0]]

        return {
            'cubic':                alpha,
            'quartic':              gamma_coeff,
            'quadratic_transverse': quad_trans,
        }

# ─────────────────────────────────────────────────────────────────────────────
#  PropagatorBridge  --  exp(itP) via exponential_symbol
# ─────────────────────────────────────────────────────────────────────────────

class PropagatorBridge:
    """
    Compute the semi-classical propagator  u(x, t) = [e^{itP} u_0](x).

    Uses PseudoDifferentialOperator.exponential_symbol(t) to build the
    symbol of e^{itP} up to the requested asymptotic order, then delegates
    evaluation to PsiOpFIOBridge.

    Parameters
    ----------
    op : PseudoDifferentialOperator
    lam : float
        Large parameter λ.
    exp_order : int
        Asymptotic order for exp(tP).
    **bridge_kwargs
        Forwarded to PsiOpFIOBridge.
    """

    def __init__(
        self,
        op          : PseudoDifferentialOperator,
        lam         : float = 50.0,
        exp_order   : int   = 2,
        **bridge_kwargs,
    ):
        self.op            = op
        self.lam           = lam
        self.exp_order     = exp_order
        self.bridge_kwargs = bridge_kwargs

    def propagate(
        self,
        t            : float,
        x_grid       : np.ndarray,
        u0_phase_sym : Expr,
        u0_amp_sym   : Expr,
        mode         : str = 'kn',
    ) -> np.ndarray:
        """
        Compute u(x, t) = [e^{itP} u_0](x) over x_grid.

        Parameters
        ----------
        t : float           Propagation time.
        x_grid : np.ndarray Spatial evaluation grid.
        u0_phase_sym : Expr   Phase of u_0: S_0(y).
        u0_amp_sym   : Expr   Amplitude of u_0: a_0(y).
        mode : str          Quantization scheme ('kn' or 'weyl').

        Returns
        -------
        np.ndarray of complex
        """
        exp_sym = self.op.exponential_symbol(
            t     = I * t,
            order = self.exp_order,
            mode  = mode,
        )
        exp_op = PseudoDifferentialOperator(
            expr   = exp_sym,
            vars_x = self.op.vars_x,
            mode   = 'symbol',
        )
        bridge = PsiOpFIOBridge(exp_op, self.lam, **self.bridge_kwargs)
        return bridge.evaluate_grid(x_grid, u0_phase_sym, u0_amp_sym)

# ─────────────────────────────────────────────────────────────────────────────
#  CompositionBridge  --  P∘Q evaluated via asymptotic composition
# ─────────────────────────────────────────────────────────────────────────────

class CompositionBridge:
    """
    Compute the composition P∘Q and evaluate its action on a WKB state.

    The composed symbol is obtained via PseudoDifferentialOperator.compose_asymptotic(),
    then evaluation is delegated to PsiOpFIOBridge.

    Parameters
    ----------
    P, Q : PseudoDifferentialOperator
    lam : float
    comp_order : int
        Asymptotic composition order.
    mode : str
        Quantization scheme ('kn' or 'weyl').
    **bridge_kwargs
        Forwarded to PsiOpFIOBridge.
    """

    def __init__(
        self,
        P           : PseudoDifferentialOperator,
        Q           : PseudoDifferentialOperator,
        lam         : float = 50.0,
        comp_order  : int   = 2,
        mode        : str   = 'kn',
        **bridge_kwargs,
    ):
        assert P.dim == Q.dim, "P and Q must have the same spatial dimension."
        pq_sym = P.compose_asymptotic(Q, order=comp_order, mode=mode)
        self.PQ = PseudoDifferentialOperator(
            expr   = pq_sym,
            vars_x = P.vars_x,
            mode   = 'symbol',
        )
        self.bridge = PsiOpFIOBridge(self.PQ, lam, **bridge_kwargs)

    def evaluate_grid(
        self,
        x_grid      : np.ndarray,
        u_phase_sym : Expr,
        u_amp_sym   : Expr,
    ) -> np.ndarray:
        """Evaluate ((P∘Q)u)(x) over the grid."""
        return self.bridge.evaluate_grid(x_grid, u_phase_sym, u_amp_sym)


# ─────────────────────────────────────────────────────────────────────────────
#  PDESolver bridge  --  semi-classical ↔ spectral connection
# ─────────────────────────────────────────────────────────────────────────────
#
#  Four classes close the loop between fio_bridge (asymptotic, WKB) and
#  solver.py (spectral, global):
#
#   WKBState          -- carries the WKB ansatz u ~ a(x)·exp(iλS(x)) and
#                        exposes a callable suitable for PDESolver's
#                        initial_condition parameter.
#
#   SpectralSplitter  -- decomposes any numpy array into a low-frequency part
#                        (handled by PDESolver / ETD-RK4) and a high-frequency
#                        part (handled by PsiOpFIOBridge / asymptotic), then
#                        merges the two refined pieces back together.
#
#   SemiclassicalCorrector
#                     -- takes a PDESolver solution, extracts its high-frequency
#                        residual via SpectralSplitter, refines it through the
#                        asymptotic bridge, and returns the corrected field.
#
#   CrossValidator    -- runs both a PDESolver and a PsiOpFIOBridge on the
#                        same problem and produces a ValidationReport that
#                        quantifies agreement, detects the λ-threshold below
#                        which the WKB approximation breaks down, and
#                        decomposes the error spectrum.
#
#  Design constraints
#  ------------------
#  * No import of solver.py at module level (optional dependency).
#    solver.py is only imported inside methods that need it, guarded by a
#    helpful ImportError message.
#  * All classes are self-contained: they work without a PDESolver instance
#    when used in pure-WKB or pure-bridge mode.
#  * DRY: SpectralSplitter is the single place that owns the FFT split logic;
#    both SemiclassicalCorrector and CrossValidator delegate to it.
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ValidationReport:
    """
    Result of a CrossValidator run.

    Attributes
    ----------
    x_grid : np.ndarray
        Spatial evaluation grid.
    u_solver : np.ndarray
        Solution produced by PDESolver (complex).
    u_bridge : np.ndarray
        Solution produced by PsiOpFIOBridge (complex).
    abs_error : np.ndarray
        Point-wise absolute error |u_solver − u_bridge|.
    rel_error : np.ndarray
        Point-wise relative error, normalised by max|u_bridge|.
    max_abs_error : float
    max_rel_error : float
    wkb_valid : bool
        True when max_rel_error < wkb_threshold (λ large enough).
    wkb_threshold : float
        Threshold used to declare the WKB regime valid.
    error_spectrum : np.ndarray
        |FFT(u_solver − u_bridge)| — diagnoses which wavenumbers disagree.
    k_grid : np.ndarray
        Wavenumber grid corresponding to error_spectrum.
    lam : float
        Large parameter λ used in the bridge evaluation.
    """
    x_grid        : np.ndarray
    u_solver      : np.ndarray
    u_bridge      : np.ndarray
    abs_error     : np.ndarray
    rel_error     : np.ndarray
    max_abs_error : float
    max_rel_error : float
    wkb_valid     : bool
    wkb_threshold : float
    error_spectrum: np.ndarray
    k_grid        : np.ndarray
    lam           : float


class WKBState:
    """
    Carry a WKB ansatz  u(x) ~ a(x) · exp(iλ S(x))  and expose it as a
    numpy array or as a callable compatible with PDESolver's
    ``initial_condition`` parameter.

    Parameters
    ----------
    amp_sym : Expr
        Amplitude a(x) as a SymPy expression in ``var_x``.
    phase_sym : Expr
        Phase S(x) as a SymPy expression in ``var_x``.
    var_x : Symbol
        The spatial variable (must match the symbol in amp_sym / phase_sym).
    lam : float
        Large parameter λ.  The full phase in the exponent is λ·S(x).

    Examples
    --------
    >>> x = Symbol('x', real=True)
    >>> state = WKBState(exp(-x**2/2), x, x, lam=40.0)
    >>> solver.setup(..., initial_condition=state.as_callable())
    """

    def __init__(
        self,
        amp_sym   : Expr,
        phase_sym : Expr,
        var_x     : Symbol,
        lam       : float = 50.0,
    ):
        self.amp_sym   = amp_sym
        self.phase_sym = phase_sym
        self.var_x     = var_x
        self.lam       = lam

        # Pre-lambdify for fast repeated evaluation
        self._amp_fn   = lambdify(var_x, amp_sym,   'numpy')
        self._phase_fn = lambdify(var_x, phase_sym, 'numpy')

    # ── Public interface ───────────────────────────────────────────────────

    def to_array(self, x_grid: np.ndarray) -> np.ndarray:
        """
        Evaluate  u(x) = a(x) · exp(iλ S(x))  on ``x_grid``.

        Returns
        -------
        np.ndarray of complex128, shape (len(x_grid),)
        """
        a = np.asarray(self._amp_fn(x_grid),   dtype=complex)
        S = np.asarray(self._phase_fn(x_grid), dtype=complex)
        return a * np.exp(1j * self.lam * S)

    def as_callable(self):
        """
        Return a callable  f(x) -> np.ndarray  suitable for
        ``PDESolver.setup(initial_condition=f)``.

        The callable ignores any second argument (time), so it works for
        both stationary and time-dependent solvers.
        """
        def _ic(x, *_):
            return self.to_array(np.asarray(x, dtype=float))
        return _ic

    def wkb_phase_gradient(self, x_grid: np.ndarray) -> np.ndarray:
        """
        Return the local wavenumber  k(x) = λ · S'(x)  on ``x_grid``.

        This is the dominant frequency of the WKB state at each point,
        useful for choosing the SpectralSplitter cut-off.
        """
        dS = diff(self.phase_sym, self.var_x)
        dS_fn = lambdify(self.var_x, dS, 'numpy')
        return self.lam * np.asarray(dS_fn(x_grid), dtype=float)

    def dominant_wavenumber(self, x_grid: np.ndarray) -> float:
        """
        Return the median of |k(x)| over the grid — a single representative
        wavenumber for use as ``k_cut`` in SpectralSplitter.
        """
        return float(np.median(np.abs(self.wkb_phase_gradient(x_grid))))


class SpectralSplitter:
    """
    Decompose a field into low-frequency and high-frequency parts using a
    sharp spectral cutoff in Fourier space.

    The decomposition is:
        u = u_low + u_high
    where
        u_low  = IFFT[ û(k) · 1_{|k| ≤ k_cut} ]
        u_high = IFFT[ û(k) · 1_{|k| >  k_cut} ]

    This is the natural split point between the two solvers:
    - u_low  is handled by PDESolver (spectral, global, all-frequency).
    - u_high is handled by PsiOpFIOBridge (asymptotic, WKB, high-frequency).

    Parameters
    ----------
    x_grid : np.ndarray
        Uniform spatial grid.
    k_cut : float
        Cutoff wavenumber (in rad/unit).  Modes with |k| > k_cut are
        assigned to the high-frequency part.
        If None, defaults to half the Nyquist frequency.

    Notes
    -----
    The split is lossless:  merge(split(u)) == u  to machine precision.
    """

    def __init__(self, x_grid: np.ndarray, k_cut: Optional[float] = None):
        self.x_grid = x_grid
        N           = len(x_grid)
        dx          = x_grid[1] - x_grid[0]
        self.k_grid = np.fft.fftfreq(N, d=dx) * 2.0 * np.pi   # rad/unit

        if k_cut is None:
            k_cut = 0.5 * np.pi / dx          # half Nyquist
        self.k_cut = float(k_cut)

        self._mask_low  = np.abs(self.k_grid) <= self.k_cut
        self._mask_high = ~self._mask_low

    # ── Core split / merge ─────────────────────────────────────────────────

    def split(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decompose u into (u_low, u_high).

        Parameters
        ----------
        u : np.ndarray (real or complex, 1D)

        Returns
        -------
        u_low, u_high : both complex128, same shape as u.
        """
        u_hat      = np.fft.fft(u)
        u_low_hat  = u_hat * self._mask_low
        u_high_hat = u_hat * self._mask_high
        return np.fft.ifft(u_low_hat), np.fft.ifft(u_high_hat)

    def merge(self, u_low: np.ndarray, u_high: np.ndarray) -> np.ndarray:
        """
        Reconstruct u = u_low + u_high.

        This is simply element-wise addition; the method exists as an
        explicit counterpart to split() to make the API symmetric.
        """
        return u_low + u_high

    def energy_ratio(self, u: np.ndarray) -> Tuple[float, float]:
        """
        Return (E_low / E_total, E_high / E_total) — spectral energy fractions.

        Useful for choosing k_cut: a good cut puts most energy in u_low
        (solvable spectrally) while the WKB oscillations live in u_high.
        """
        u_hat  = np.fft.fft(u)
        E_tot  = np.sum(np.abs(u_hat)**2)
        E_low  = np.sum(np.abs(u_hat * self._mask_low)**2)
        E_high = np.sum(np.abs(u_hat * self._mask_high)**2)
        if E_tot < 1e-30:
            return 0.0, 0.0
        return float(E_low / E_tot), float(E_high / E_tot)

    def suggest_k_cut(self, u: np.ndarray, target_high_fraction: float = 0.9) -> float:
        """
        Suggest a k_cut such that a fraction ``target_high_fraction`` of
        the spectral energy lies in u_high.

        Useful when the WKB state carries most of its energy at high k
        and the split should isolate that regime cleanly.
        """
        u_hat  = np.fft.fft(u)
        power  = np.abs(u_hat)**2
        E_tot  = power.sum()
        if E_tot < 1e-30:
            return self.k_cut

        k_abs  = np.abs(self.k_grid)
        order  = np.argsort(k_abs)
        cumsum = np.cumsum(power[order])

        target = (1.0 - target_high_fraction) * E_tot
        idx    = np.searchsorted(cumsum, target)
        return float(k_abs[order[min(idx, len(order) - 1)]])


class SemiclassicalCorrector:
    """
    Refine a PDESolver solution by replacing its high-frequency component
    with the asymptotically more accurate WKB estimate from PsiOpFIOBridge.

    Workflow
    --------
    1. Split the solver solution  u_solver  into  u_low + u_high.
    2. Evaluate  u_bridge_high  via PsiOpFIOBridge on the high-frequency
       initial condition.
    3. Return the corrected field  u_corrected = u_low + u_bridge_high.

    This is meaningful when:
    - The high-frequency part of u_solver has accumulated spectral error
      (e.g., phase drift after many time steps).
    - The WKB ansatz is valid at the dominant wavenumber (λ large enough).

    Parameters
    ----------
    op : PseudoDifferentialOperator
        The operator defining the dynamics.
    splitter : SpectralSplitter
        Pre-configured SpectralSplitter with the desired k_cut.
    bridge_kwargs : dict
        Keyword arguments forwarded to PsiOpFIOBridge (lam, n_guesses, …).
    """

    def __init__(
        self,
        op            : PseudoDifferentialOperator,
        splitter      : SpectralSplitter,
        **bridge_kwargs,
    ):
        self.op       = op
        self.splitter = splitter
        self.bridge   = PsiOpFIOBridge(op, **bridge_kwargs)

    def correct(
        self,
        u_solver    : np.ndarray,
        wkb_state   : WKBState,
    ) -> np.ndarray:
        """
        Apply one correction step.

        Parameters
        ----------
        u_solver : np.ndarray
            Current solver solution on splitter.x_grid.
        wkb_state : WKBState
            WKB ansatz for the high-frequency part.  Its amplitude and
            phase are used as input to PsiOpFIOBridge.evaluate_grid().

        Returns
        -------
        np.ndarray (complex128)
            Corrected solution  u_low(solver) + u_high(bridge).
        """
        u_low, _  = self.splitter.split(u_solver)

        # Re-evaluate the high-frequency part via the asymptotic bridge
        u_bridge_high = self.bridge.evaluate_grid(
            self.splitter.x_grid,
            wkb_state.phase_sym,
            wkb_state.amp_sym,
        )
        # Keep only the high-frequency content of the bridge result
        _, u_bridge_high_filtered = self.splitter.split(u_bridge_high)

        return self.splitter.merge(u_low, u_bridge_high_filtered)

    def correction_magnitude(
        self,
        u_solver  : np.ndarray,
        wkb_state : WKBState,
    ) -> float:
        """
        Return ‖u_corrected − u_solver‖ / ‖u_solver‖ — how much the
        correction changes the solution.  Values > 0.1 indicate that the
        solver's high-frequency component has significant WKB error.
        """
        u_corr = self.correct(u_solver, wkb_state)
        norm   = np.linalg.norm(u_solver)
        if norm < 1e-30:
            return 0.0
        return float(np.linalg.norm(u_corr - u_solver) / norm)


class CrossValidator:
    """
    Compare a PDESolver solution against a PsiOpFIOBridge solution on the
    same problem and produce a ValidationReport.

    This class is the formal bridge between the two regimes:
    - It runs PDESolver numerically (ETD-RK4 or default scheme).
    - It runs PsiOpFIOBridge asymptotically (stationary-phase / saddle).
    - It computes point-wise and spectral error metrics.
    - It declares whether the WKB regime is valid for the given λ.

    Parameters
    ----------
    op : PseudoDifferentialOperator
        The operator P whose action on u is being compared.
    wkb_state : WKBState
        The WKB initial/input state.
    x_grid : np.ndarray
        Shared spatial grid for both solvers.
    lam : float
        Large parameter λ.  Must match wkb_state.lam.
    wkb_threshold : float
        Max relative error below which the WKB regime is declared valid.
        Default: 3 / lam  (theoretical O(λ⁻¹) accuracy).
    solver_kwargs : dict | None
        Extra keyword arguments forwarded to PDESolver.setup().
    bridge_kwargs : dict | None
        Extra keyword arguments forwarded to PsiOpFIOBridge.

    Notes
    -----
    PDESolver is imported lazily inside run() to keep solver.py optional.
    If solver.py is not on sys.path, CrossValidator.run() raises ImportError
    with a clear message.
    """

    def __init__(
        self,
        op             : PseudoDifferentialOperator,
        wkb_state      : WKBState,
        x_grid         : np.ndarray,
        lam            : float,
        wkb_threshold  : Optional[float] = None,
        solver_kwargs  : Optional[Dict]  = None,
        bridge_kwargs  : Optional[Dict]  = None,
    ):
        if lam != wkb_state.lam:
            warnings.warn(
                f"lam={lam} does not match wkb_state.lam={wkb_state.lam}. "
                "Using CrossValidator.lam for the bridge.",
                UserWarning,
            )
        self.op            = op
        self.wkb_state     = wkb_state
        self.x_grid        = x_grid
        self.lam           = lam
        self.wkb_threshold = wkb_threshold if wkb_threshold is not None else 3.0 / lam
        self.solver_kwargs = solver_kwargs or {}
        self.bridge_kwargs = bridge_kwargs or {}

    # ── Core runner ────────────────────────────────────────────────────────

    def run(self) -> ValidationReport:
        """
        Execute both solvers and return a ValidationReport.

        The PDESolver is used in *stationary* mode: it applies the operator
        P to the WKB state u₀ directly via solve_stationary_psiOp(), which
        calls psiop.right_inverse_asymptotic() internally.  For time-
        dependent problems, set ``solver_kwargs['time_dependent'] = True``
        and supply Lt, Nt (not yet implemented here — raises NotImplementedError).

        Returns
        -------
        ValidationReport
        """
        u_bridge = self._run_bridge()
        u_solver = self._run_solver()
        return self._build_report(u_solver, u_bridge)

    def run_bridge_only(self) -> np.ndarray:
        """Run PsiOpFIOBridge only and return the solution array."""
        return self._run_bridge()

    def run_solver_only(self) -> np.ndarray:
        """Run PDESolver only and return the solution array."""
        return self._run_solver()

    # ── Private helpers ────────────────────────────────────────────────────

    def _run_bridge(self) -> np.ndarray:
        """Evaluate (Pu₀)(x) via the asymptotic bridge."""
        kw = dict(lam=self.lam, n_guesses=50,
                  xi_range=(-10.0, 10.0), y_range=(-6.0, 6.0))
        kw.update(self.bridge_kwargs)
        bridge = PsiOpFIOBridge(self.op, **kw)
        return bridge.evaluate_grid(
            self.x_grid,
            self.wkb_state.phase_sym,
            self.wkb_state.amp_sym,
        )

        
    def _run_solver(self) -> np.ndarray:
        """
        Apply the operator P to u₀ via PDESolver.

        Strategy: set up a first-order-in-time PDE  ∂ₜu = P[u], run for a
        single infinitesimal time step dt, and return (u₁ − u₀)/dt ≈ P[u₀].

        Requirements on the caller:
          • The dominant wavenumber of the WKB state (lam·|S'|) must be well
            below the solver's Nyquist limit (π·Nx/Lx).  If lam is large,
            reduce it or increase Nx via solver_kwargs.
        """
        try:
            from solver import PDESolver, psiOp
        except ImportError as exc:
            raise ImportError(
                "CrossValidator.run() requires solver.py to be importable. "
                "Add its directory to sys.path before calling run()."
            ) from exc

        x_sym  = self.op.vars_x[0]
        t_sym, u_func = symbols('t'), Function('u')

        # Build  ∂ₜu = psiOp(p(ξ/lam), u)  so that when the solver evaluates
        # the symbol at physical wavenumber k = lam·k₀ it gets p(k₀), matching
        # the bridge's stationary-phase convention where ξ_c = S'(x) = k₀.
        # Identify the frequency symbol in the operator
        free_syms = self.op.symbol.free_symbols
        spatial_syms = set(self.op.vars_x)
        # The frequency symbol is the one that is not a spatial variable
        freq_sym_candidates = [s for s in free_syms if s not in spatial_syms]
        if len(freq_sym_candidates) != 1:
            raise ValueError("Cannot automatically identify the frequency symbol.")
        freq_sym = freq_sym_candidates[0]
        
        # Rescale the symbol: p(ξ/λ)
        psi_rescaled = self.op.symbol.subs(freq_sym, freq_sym / self.lam)
        
        # Build the equation
        equation = Eq(
            Derivative(u_func(t_sym, x_sym), t_sym),
            psiOp(psi_rescaled, u_func(t_sym, x_sym)),
        )

        Lx = float(self.x_grid[-1] - self.x_grid[0])
        Nx = len(self.x_grid)
        ic = self.wkb_state.as_callable()

        kw = dict(Lx=Lx, Nx=Nx, Lt=0.001, Nt=1,
                  initial_condition=ic, plot=False)
        kw.update(self.solver_kwargs)

        solver = PDESolver(equation)
        solver.setup(**kw)

        # P[u₀] is the RHS of ∂ₜu = psiOp(p, u).  In Fourier space the
        # exponential integrator does û₁ = exp(-dt·L)·û₀ where L = combined_symbol.
        # The psiOp RHS corresponds to the operator with symbol -L, so:
        #   P[u₀]_k  =  -combined_symbol_k · û₀_k
        # This is exact (no finite-difference error) and avoids the catastrophic
        # cancellation that occurs when dt is tiny (u₁≈u₀ → (u₁-u₀)/dt ≈ 0/0).

        u0_arr = np.asarray(solver.frames[0], dtype=complex)
        pu0_on_solver_grid = -solver._apply_psiOp(u0_arr)   # correct sign for RHS
    
        # Interpolate back onto self.x_grid if necessary
        return (np.interp(self.x_grid, solver.x_grid, np.real(pu0_on_solver_grid)) +
                1j * np.interp(self.x_grid, solver.x_grid, np.imag(pu0_on_solver_grid)))

    def _build_report(
        self,
        u_solver : np.ndarray,
        u_bridge : np.ndarray,
    ) -> ValidationReport:
        """Compute error metrics and build the ValidationReport."""
        diff       = u_solver - u_bridge
        abs_err    = np.abs(diff)
        scale      = np.max(np.abs(u_bridge)) + 1e-30
        rel_err    = abs_err / scale

        max_abs    = float(np.max(abs_err))
        max_rel    = float(np.max(rel_err))

        # Spectral error decomposition
        N          = len(self.x_grid)
        dx         = self.x_grid[1] - self.x_grid[0]
        k_grid     = np.fft.fftfreq(N, d=dx) * 2.0 * np.pi
        err_spec   = np.abs(np.fft.fft(diff)) / N

        return ValidationReport(
            x_grid        = self.x_grid,
            u_solver      = u_solver,
            u_bridge      = u_bridge,
            abs_error     = abs_err,
            rel_error     = rel_err,
            max_abs_error = max_abs,
            max_rel_error = max_rel,
            wkb_valid     = max_rel < self.wkb_threshold,
            wkb_threshold = self.wkb_threshold,
            error_spectrum= err_spec,
            k_grid        = k_grid,
            lam           = self.lam,
        )

    # ── Lambda sweep ───────────────────────────────────────────────────────

    def lambda_sweep(
        self,
        lambdas : List[float],
    ) -> List[ValidationReport]:
        """
        Run the cross-validation for a range of λ values and return the
        list of ValidationReports.

        Useful for finding the λ-threshold below which the WKB approximation
        is no longer reliable for a given operator and initial state.

        Parameters
        ----------
        lambdas : list[float]
            Increasing sequence of λ values to test.

        Returns
        -------
        list[ValidationReport], one per λ value.
        """
        reports = []
        for lv in lambdas:
            cv = CrossValidator(
                op            = self.op,
                wkb_state     = WKBState(
                    self.wkb_state.amp_sym,
                    self.wkb_state.phase_sym,
                    self.wkb_state.var_x,
                    lam = lv,
                ),
                x_grid        = self.x_grid,
                lam           = lv,
                wkb_threshold = 3.0 / lv,
                solver_kwargs = self.solver_kwargs,
                bridge_kwargs = self.bridge_kwargs,
            )
            reports.append(cv.run())
        return reports

    @staticmethod
    def plot_report(
        report  : ValidationReport,
        title   : str = "Cross-validation: solver vs asymptotic bridge",
    ) -> None:
        """
        Plot a ValidationReport: solution comparison, error profile,
        and error spectrum side by side.
        """
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        ax = axes[0]
        ax.plot(report.x_grid, np.real(report.u_bridge), 'k-',
                lw=1.5, label='Bridge (Re)')
        ax.plot(report.x_grid, np.real(report.u_solver), 'r--',
                lw=1.5, label='Solver (Re)')
        ax.set_title('Solution comparison')
        ax.set_xlabel('$x$')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.semilogy(report.x_grid, report.rel_error + 1e-16, 'b-',
                    label='Rel. error')
        ax.axhline(report.wkb_threshold, color='k', ls=':',
                   label=r'$3/\lambda$  threshold')
        status = 'VALID' if report.wkb_valid else 'INVALID'
        ax.set_title(f'Relative error  [WKB {status}]')
        ax.set_xlabel('$x$')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        ax = axes[2]
        # Show only positive frequencies
        k_pos  = report.k_grid
        k_sort = np.argsort(k_pos)
        ax.semilogy(k_pos[k_sort],
                    report.error_spectrum[k_sort] + 1e-16, 'm-', lw=1.2)
        ax.set_title('Error spectrum  |FFT(solver − bridge)| / N')
        ax.set_xlabel(r'$k$ (rad/unit)')
        ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"{title}\n"
            r"$\lambda$" + f"={report.lam:.0f},  "
            f"max rel err={report.max_rel_error:.2e},  "
            f"WKB {'✓' if report.wkb_valid else '✗'}",
            fontsize=10, y=1.02,
        )
        fig.tight_layout()
        plt.show()

    @staticmethod
    def plot_lambda_sweep(
        reports : List[ValidationReport],
        lambdas : List[float],
    ) -> None:
        """
        Plot max relative error vs λ on a log-log scale, with a vertical
        line at the λ-threshold where WKB validity flips.
        """

        errors   = [r.max_rel_error for r in reports]
        valid    = [r.wkb_valid for r in reports]

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ['tab:green' if v else 'tab:red' for v in valid]
        for i in range(len(lambdas) - 1):
            ax.loglog(lambdas[i:i+2], errors[i:i+2],
                      color='steelblue', lw=1.5)
        ax.scatter(lambdas, errors, c=colors, zorder=5, s=60,
                   label='green=WKB valid, red=invalid')

        # Theoretical slope
        lref = np.array([float(lambdas[0]), float(lambdas[-1])])
        ax.loglog(lref, errors[0] * (lref / lambdas[0])**(-1),
                  'k:', lw=1.2, label=r'slope $-1$')

        ax.set_xlabel(r'$\lambda$')
        ax.set_ylabel('Max relative error (solver vs bridge)')
        ax.set_title(r'Cross-validation $\lambda$-sweep')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# All-orders expansion of a pseudodifferential operator applied to a WKB state
# ─────────────────────────────────────────────────────────────────────────────
def psiop_on_wkb_expansion(symbol, x_vars, xi_vars, S, a, y_vars, lam, order, quantization='kohn-nirenberg'):
    """All-orders expansion of  Op_h(p)(a e^{i lam S})(x),  h = 1/lam: e^{i lam S(x)} times a polynomial in h.

    Left (Kohn-Nirenberg) quantization:  Op_h(p) u(x) = (lam/2pi)^n \\iint e^{i lam (x-y).xi} p(x,xi) u(y) dy dxi.
    Expanding p around xi = grad S(x):
        value = sum_alpha (1/alpha!) d_xi^alpha p(x, grad S(x)) * [ T^alpha a ](y=x),
        T_j = h*(-i d/dy_j) + (d_j S(y) - d_j S(x))        (the T_j commute),
    and each T^alpha a is O(h^ceil(|alpha|/2)), so |alpha| <= 2*order gives every term up to h^order.
    Exact (a finite sum) for symbols polynomial in xi; an asymptotic series otherwise; valid for complex S.
    Weyl symbols are first converted:  p_KN = exp(-(i h/2) d_x.d_xi) p_W  (truncated at h^order).

    Returns a numpy-callable f(x_1..x_n, lam)."""
    import itertools
    import sympy as sp
    h = sp.Symbol('h_', positive=True); n = len(x_vars)
    p = symbol.subs(lam, 1/h)                      # symbols may depend explicitly on hbar = 1/lam (e.g. divergence-form operators)
    if quantization.lower().startswith('weyl'):
        term, tot = p, p
        for k in range(1, order + 1):
            term = sum(sp.diff(term, x_vars[j], xi_vars[j]) for j in range(n))*(-sp.I*h/2)/k      # (-ih/2)^k/k! (dx.dxi)^k p
            tot += term
        p = tot
    gradS_y = [sp.diff(S, yv) for yv in y_vars]
    gradS_x = [g.subs(dict(zip(y_vars, x_vars)), simultaneous=True) for g in gradS_y]
    sub_xi = dict(zip(xi_vars, gradS_x)); sub_yx = dict(zip(y_vars, x_vars))
    cache = {}
    def Tpow(alpha):
        # T^alpha a as an expression in (y, x); built recursively
        if alpha in cache: return cache[alpha]
        if sum(alpha) == 0: res = a
        else:
            j = next(i for i, c in enumerate(alpha) if c > 0); prev = list(alpha); prev[j] -= 1
            f = Tpow(tuple(prev))
            res = -sp.I*h*sp.diff(f, y_vars[j]) + (gradS_y[j] - gradS_x[j])*f
        cache[alpha] = res; return res
    total = 0
    for k in range(0, 2*order + 1):
        for alpha in itertools.product(range(k + 1), repeat=n):
            if sum(alpha) != k: continue
            dp = p
            for j, c in enumerate(alpha):
                if c: dp = sp.diff(dp, xi_vars[j], c)
            dp = dp.subs(sub_xi)
            fa = Tpow(alpha).subs(sub_yx, simultaneous=True)
            total += dp*fa/sp.prod([sp.factorial(c) for c in alpha])
    total = sp.expand(total)
    total = sum(total.coeff(h, k)*h**k for k in range(order + 1))                       # keep only complete orders
    total = total.subs(h, 1/lam)*sp.exp(sp.I*lam*S.subs(sub_yx, simultaneous=True))      # restore the phase e^{i lam S(x)}
    return sp.lambdify(tuple(x_vars) + (lam,), total, 'numpy')
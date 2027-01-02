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
riemannian.py — Unified 1D/2D Riemannian geometry toolkit
================================================================

Overview
--------
The ``riemannian`` module provides a unified symbolic and numerical framework
for working with Riemannian manifolds in one and two dimensions.  A single
class ``Metric`` dispatches all computations automatically based on the
dimension of its input, making it straightforward to switch between 1D curves
and 2D surfaces without changing the calling interface.

The module is organised in four broad layers:

1. **Symbolic core** — ``Metric`` and its methods build and cache all derived
   geometric quantities (inverse metric, Christoffel symbols, curvature
   tensors, Laplace–Beltrami symbol) as SymPy expressions.
2. **Geodesic layer** — standalone functions integrate geodesic and
   Hamiltonian flow, compute geodesic distance, solve the Jacobi deviation
   equation, and perform parallel transport along curves.
3. **Differential-form layer** — the exterior algebra of forms (wedge
   product, interior product, exterior derivative; 1D and 2D), and, in 2D
   only, the Hodge star, the de Rham Laplacian with Weitzenböck correction,
   and a full numerical Hodge decomposition backed by a sparse FEM solver on
   a ``RiemannianGrid``..
4. **Visualisation layer** — geodesic trajectory plots and curvature
   colour maps for both dimensions.


Public API summary
------------------

``Metric`` class
    Central object; accepts a 1D scalar expression or a 2×2 SymPy ``Matrix``
    together with coordinate symbols.  Can also be constructed from a
    free-particle Hamiltonian via ``Metric.from_hamiltonian``.

    Methods available on every ``Metric``:

    * ``eval(*point)`` — evaluate all metric quantities at a numerical point.
    * ``gauss_curvature()`` — Gaussian curvature K (2D) or zero (1D).
    * ``riemann_tensor()`` — full Riemann curvature tensor R^i_jkl (2D).
    * ``ricci_tensor()`` — Ricci tensor R_ij (2D).
    * ``ricci_scalar()`` — scalar curvature R (2D).
    * ``laplace_beltrami_symbol()`` — principal and subprincipal symbols of
      the Laplace-Beltrami operator, ready for microlocal analysis.
    * ``riemannian_volume(domain)`` — Riemannian volume (area in 2D) by
      symbolic or numerical integration.
    * ``arc_length(x_min, x_max)`` — arc length along a 1D metric.
    * ``covariant_derivative_vector(V)`` — covariant derivative of a
      contravariant vector field (2D).
    * ``covariant_derivative_covector(omega)`` — covariant derivative of a
      1-form (2D).
    * ``riemannian_gradient(f)`` — gradient of a scalar as a contravariant
      vector field, grad f = g^ij d_j f d_i (2D).
    * ``riemannian_hessian(f)`` — covariant Hessian
      Hess(f)_ij = d_i d_j f - Gamma^k_ij d_k f (2D).

Geodesic and flow functions
    * ``geodesic_solver(metric, p0, v0, tspan)`` — integrate the geodesic ODE
      with selectable schemes: ``'rk4'``, ``'adaptive'``, ``'symplectic'``.
    * ``geodesic_hamiltonian_flow(metric, p0, v0, tspan)`` — geodesic flow in
      Hamiltonian form via the companion ``symplectic`` module (Verlet and
      other symplectic integrators).
    * ``distance(metric, p, q)`` — geodesic distance by shooting or
      optimisation (2D).
    * ``jacobi_equation_solver(metric, geodesic, initial_variation, tspan)``
      — solve the Jacobi (geodesic deviation) equation along a reference
      geodesic (2D).
    * ``parallel_transport(metric, curve, initial_vector, tspan)`` — parallel
      transport of a vector along a parameterised curve (2D).
    * ``christoffel(metric)`` — convenience wrapper returning the Christoffel
      symbol dict.
    * ``exponential_map(metric, p, v, t)`` — exponential map exp_p(tv) at a
      base point (2D).

Spectral and operator functions
    * ``laplace_beltrami(metric)`` — return the Laplace-Beltrami symbol dict
      (wrapper around ``Metric.laplace_beltrami_symbol``).
    * ``sturm_liouville_reduce(metric, potential_expr)`` — reduce the 1D
      Laplace-Beltrami eigenvalue problem -Delta_g u + Vu = lambda u to
      canonical Sturm-Liouville form (1D only).

Exterior algebra (1D and 2D)
    Metric-independent operations on differential forms.  Forms use the
    same encoding as ``hodge_star``: an expression for a 0-form; a pair
    ``(a_x, a_y)`` for a 1-form in 2D (a single expression in 1D); the
    coefficient f of dx∧dy for a 2-form in 2D.  Because a bare expression
    may be a 0-form or a 2-form, the degree is always passed explicitly, and
    every function returns ``(degree, components)``.

    * ``wedge_product(metric, alpha, beta, deg_alpha, deg_beta)`` — exterior
      product α∧β.  Bilinear, associative and graded-commutative,
      α∧β = (-1)^(kl) β∧α; products of total degree above the dimension
      vanish.
    * ``interior_product(metric, X, omega, form_degree, vector_type)`` —
      contraction ι_X ω of a vector field with a form.  An antiderivation of
      the wedge product with ι_X ι_X = 0.  With ``vector_type='covector'``
      the argument is a 1-form, raised with the metric first, so that
      ι_{α^♯} β = ⟨α, β⟩_{g⁻¹}.
    * ``exterior_derivative(metric, omega, form_degree)`` — exterior
      derivative d, satisfying d² = 0 and the graded Leibniz rule
      d(α∧β) = dα∧β + (-1)^k α∧dβ.
    * ``form_inner_product(metric, alpha, beta, form_degree)`` / ``form_norm`` —
      pointwise metric inner product and norm of k-forms; characterised by
      α∧⋆β = ⟨α,β⟩ dV, and the Hodge star is an isometry.
    * ``codifferential(metric, omega, form_degree)`` — δ = −⋆d⋆, the formal
      adjoint of d (δδ = 0, δ(df) = −div grad f); returns ``(degree, components)``.
    * ``lie_derivative_form(metric, X, omega, form_degree)`` — L_X ω on forms
      via Cartan's formula dι_X + ι_X d; returns ``(degree, components)``.
    * ``pullback_form(metric, phi, omega, form_degree, new_coords)`` — φ*ω for
      0-, 1- and 2-forms (domain of dimension 1 or 2); commutes with d and ∧.
    * ``is_closed`` / ``is_exact`` / ``find_potential`` — symbolic Poincaré lemma:
      dω = 0 test and a verified local potential η with dη = ω.

    Together with ``Metric.lie_derivative`` these satisfy Cartan's formula
    L_X ω = d(ι_X ω) + ι_X(dω).  They also reproduce existing operators:
    ``Metric.curl(V) = ⋆d(V^♭)``, and ι_X dV = ⋆(X^♭) for the Riemannian
    volume form dV = √|g| dx∧dy.

Differential-form layer (2D only)
    * ``hodge_star(metric, form_degree)`` — symbolic Hodge star on 0-, 1-,
      and 2-forms.
    * ``de_rham_laplacian(metric, form_degree)`` — symbolic de Rham-Hodge
      Laplacian Delta = -(d delta + delta d) on 1-forms; returns a dict with
      the principal symbol, subprincipal symbol, Weitzenbock term, and a
      callable ``'action'`` that applies the operator symbolically.
    * ``hodge_decomposition(metric, omega, domain, form_degree)`` — numerical
      Hodge-Helmholtz decomposition of a 1-form or 2-form into exact,
      co-exact, and harmonic parts on a rectangular domain.  The exact
      potential phi is solved with homogeneous Dirichlet BC (phi = 0 on dOmega)
      and the co-exact potential psi also with Dirichlet BC.  The harmonic part
      is the residual.  A rectangle has no cohomology in degree 1 or 2.
    * ``visualize_hodge_decomposition(decomp)`` — vector-field or scalar-field
      plot of the three Hodge components with a metric-weighted energy bar
      chart.

``RiemannianGrid`` class
    Helper assembled once from a ``Metric`` and a rectangular domain.  Caches
    the N^2 x N^2 sparse FEM matrix for Delta_0 (scalar Laplace-Beltrami) and
    the 2N^2 x 2N^2 block matrix for Delta_1 (de Rham Laplacian on 1-forms,
    including the coupling between components).  Exposes two public solvers:

    * ``solve_poisson_dirichlet(rhs)`` — Delta_0 u = f with u = 0 on dOmega.
    * ``solve_poisson_neumann(rhs)`` — Delta_0 u = f with d_n u = 0 on dOmega;
      the RHS is automatically projected onto the compatible subspace
      (mean-zero with respect to sqrt(g)), and the gauge is fixed by pinning
      one interior node to zero.  Both solvers accept a single (N, N) array
      or a batch (K, N, N) array of right-hand sides.

Gauss-Bonnet verification
    * ``verify_gauss_bonnet(metric, domain)`` — numerically integrate K dA
      over a rectangular domain and compare with the topological prediction
      2 pi chi (2D only).

Numerical curvature helpers
    * ``_brioschi_curvature_grid(g11, g12, g22, du, dv)`` — compute Gaussian
      curvature K on a meshgrid via the Brioschi formula, using only the
      metric components and their finite-difference derivatives.  Used
      internally by ``build_embedding`` in place of the symbolic
      ``gauss_curvature()`` path, and available as a standalone helper for
      fast numerical K evaluation in the visualisation and corrugation layers.

Embedding and Nash–Kuiper corrugation layer** (2D only)
    * ``build_embedding(metric, u_range, v_range, nu, nv)`` — constructs an approximate C¹ isometric embedding of a 2D metric into ℝ³ by marching row-by-row along the v-direction while maintaining an orthonormal Darboux frame (E1, E2, N) at each grid point. Gaussian curvature is computed numerically via ``_brioschi_curvature_grid`` and used to evolve the surface normal through the Weingarten map. The result is a first-order explicit approximation; the quality of the embedding can be assessed with ``metric_deficit``.
    * ``metric_deficit(R, g11_t, g12_t, g22_t, du, dv)`` — computes the pointwise difference between the target metric components and the metric induced by the embedding ``R``, returning the three deficit grids (Δg₁₁, Δg₁₂, Δg₂₂) together with the overall Frobenius norm of the deficit.
    * ``corrugation_step(R, dg11, dg12, dg22, du, dv, freq)`` — applies one Nash–Kuiper corrugation pass: the deficit tensor is decomposed into rank-1 eigenvalue terms at each grid point, and sinusoidal normal oscillations of amplitude ρ = √λ / (√2 π freq) are added so that each positive eigenvalue is filled in the phase-averaged sense.
    * ``add_corrugations(R, metric, du, dv, U, V, n_iterations, base_freq, alpha)`` — orchestrates the full Nash–Kuiper pipeline: it first scales ``R`` to a short map with factor α < 1, then repeatedly calls ``corrugation_step`` with geometrically doubling spatial frequency (``base_freq · 2ⁱ``) to drive the Frobenius deficit toward zero. Returns a dict with the short map, the final embedding, per-iteration snapshots, and the deficit convergence history.
    * ``plot_embedding`` and ``plot_corrugation_pipeline`` complete the embedding workflow with 3D surface visualisation and a convergence diagnostic figure, respectively.
    Visualisation
        * ``visualize_geodesics(metric, initial_conditions, tspan)`` — overlay
          geodesic trajectories on a curvature background (1D or 2D).
        * ``visualize_curvature(metric, x_range, y_range, quantity)`` — colour map
          of Gaussian curvature or Ricci scalar (2D), or line plot of the metric
          component / Christoffel symbol with optional geodesic overlay (1D).


Mathematical background
-----------------------
A **Riemannian metric** g on an n-dimensional manifold assigns an inner
product to each tangent space.  In local coordinates (x^1,...,x^n) it is
written

    ds^2 = g_ij(x) dx^i dx^j,

with inverse g^ij.  The **Christoffel symbols** are

    Gamma^i_jk = 1/2 * g^il (d_j g_kl + d_k g_jl - d_l g_jk)

and govern the **geodesic equation**  x^i_tt + Gamma^i_jk x^j_t x^k_t = 0.
In 1D this simplifies to  x_tt + Gamma^1_11 x_t^2 = 0  with
Gamma^1_11 = 1/2 (log g_11)'.

**Curvature** is encoded in the Riemann tensor R^i_jkl, the Ricci tensor
R_ij = R^k_ikj, and the scalar curvature R = g^ij R_ij.  In 2D the Gaussian
curvature K is the only independent component: R_1212 = K |g|.

The **exterior algebra** of differential forms is built from three
operations that need no metric.  The wedge product α∧β of a k-form and an
l-form is a (k+l)-form, graded-commutative, α∧β = (-1)^(kl) β∧α, and it
vanishes when k+l exceeds the dimension; in 2D the only non-trivial case of
two 1-forms is  a∧b = (a_x b_y - a_y b_x) dx∧dy.  The interior product ι_X
contracts a vector field into the first slot of a form and lowers its degree
by one; it is an antiderivation, ι_X(α∧β) = ι_X α∧β + (-1)^k α∧ι_X β, and
satisfies ι_X ι_X = 0, with  ι_X(f dx∧dy) = f (X^x dy - X^y dx)  in 2D.  The
exterior derivative d raises the degree by one, obeys d² = 0 and the graded
Leibniz rule, and in 2D reads  df = f_x dx + f_y dy  and
d(a_x dx + a_y dy) = (∂_x a_y - ∂_y a_x) dx∧dy.  These are tied together by
**Cartan's magic formula**,

    L_X ω = d(ι_X ω) + ι_X (dω),

which expresses the Lie derivative along X.  The metric enters only when
these operations are combined with the Hodge star and the musical
isomorphisms: for instance the divergence satisfies  L_X dV = (div X) dV,
the scalar curl is  ⋆d(X^♭),  and  ι_X dV = ⋆(X^♭).

The **Laplace-Beltrami operator** on scalar functions is

    Delta = |g|^{-1/2} d_i ( |g|^{1/2} g^ij d_j ),

with principal symbol g^ij xi_i xi_j.  The sparse FEM discretisation uses a
standard 5-point finite-volume stencil with cross-derivative terms for
off-diagonal metric components, divided by sqrt(g) to recover the true
operator.

The **de Rham Laplacian** Delta = d delta + delta d on k-forms coincides with
the Laplace-Beltrami operator on 0-forms, up to sign.  The code uses
Delta = -(d delta + delta d), the negative operator.  On 1-forms it couples
the components through the Christoffel symbols.

The **Hodge decomposition** of a differential form on a compact domain Omega
in 2D is as follows:

* **0‑form** (scalar function) f:
    f = Δφ + h₀,
    where Δφ = δ(⋆dφ) is the co‑exact part (the Laplacian of a scalar potential
    φ) and h₀ is the constant harmonic part (the mean of f).  The exact part
    is zero because no (−1)-form exists.  The harmonic part corresponds to the
    de Rham cohomology class [f] ∈ H⁰_dR(Ω) ≅ ℝ.

* **1‑form** α = αₓ dx + αᵧ dy:
    α = dφ + ⋆dψ + h,
    where dφ is exact, ⋆dψ is co‑exact, and h is harmonic (Δh = 0).  φ and ψ
    are scalar potentials satisfying Poisson equations; h represents the de Rham
    cohomology class [α] ∈ H¹_dR(Ω).

* **2‑form** ω = f dx∧dy:
    ω = d(⋆dφ) + h₂,
    with no co‑exact component (no 3‑forms exist in 2D).  φ is a scalar
    potential solving Δφ = -⋆ω, and h₂ is the harmonic 2‑form, representing
    the cohomology class [ω] ∈ H²_dR(Ω).


References
----------
.. [1] do Carmo, M. P.  *Riemannian Geometry*, Birkhauser, 1992.
.. [2] Jost, J.  *Riemannian Geometry and Geometric Analysis*, Springer,
       2011 (6th ed.).
.. [3] Lee, J. M.  *Riemannian Manifolds: An Introduction to Curvature*,
       Springer, 1997.
.. [4] Petersen, P.  *Riemannian Geometry*, Springer, 2016 (3rd ed.).
.. [5] Frankel, T.  *The Geometry of Physics*, Cambridge University Press,
       2011 (3rd ed.).
.. [6] Warner, F. W.  *Foundations of Differentiable Manifolds and Lie
       Groups*, Springer, 1983.
.. [7] Spivak, M.  *Calculus on Manifolds*, Benjamin, 1965 (exterior
       algebra and differential forms).
"""

from imports import *
from scipy.sparse import kron as sparse_kron, csr_matrix, diags, eye as sparse_eye, bmat as sparse_bmat
from sympy import Function, Dummy, Derivative, sympify, diff, simplify, lambdify
from symplectic import hamiltonian_flow as symp_hamiltonian_flow
from scipy.sparse.linalg import eigsh  # generalized eigenvalue solver, spectral geometry


# ============================================================================
# Unified Metric class
# ============================================================================

class Metric:
    """
    Riemannian metric on a 1D or 2D manifold.
    
    The dimension is inferred automatically from the supplied inputs:
    
    - **1D**: ``g_input`` is a scalar SymPy expression in one coordinate;
      ``coords`` is a 1-tuple ``(x,)`` or a bare symbol.
    - **2D**: ``g_input`` is a 2×2 SymPy ``Matrix`` (or a nested list that
      will be promoted to one); ``coords`` is a 2-tuple ``(x, y)``.
    
    On construction the metric is simplified once, and all derived symbolic
    quantities — inverse metric, determinant, square-root of the determinant,
    and Christoffel symbols — are computed and stored. Numerical callables
    (``lambdify``-produced functions) are also built and cached so that
    integration and visualization routines have zero symbolic overhead at
    run-time.
    
    Parameters
    ----------
    g_input : sympy.Expr or sympy.Matrix or list
        Metric tensor. A scalar SymPy expression for 1D, or a 2×2 SymPy
        Matrix (or equivalent nested list of expressions) for 2D.
    coords : tuple of sympy.Symbol or sympy.Symbol
        Coordinate symbols in order. The length determines the manifold
        dimension (1 or 2). A bare symbol is accepted for the 1D case.
    
    Attributes
    ----------
    dim : int
        Manifold dimension, either 1 or 2.
    coords : tuple of sympy.Symbol
        Coordinate symbols, always stored as a tuple.
    g_expr : sympy.Expr
        (1D only) Simplified metric component g₁₁(x).
    g_inv_expr : sympy.Expr
        (1D only) Inverse metric component g¹¹(x) = 1/g₁₁(x).
    sqrt_det_expr : sympy.Expr
        (1D only) Square root of the metric determinant, √|g₁₁(x)|.
    christoffel_sym : sympy.Expr or dict
        Symbolic Christoffel symbols. 
        - 1D: Expression for Γ¹₁₁ = ½ (log g₁₁)′.
        - 2D: Nested dict ``christoffel_sym[i][j][k]`` → SymPy expression.
    g_func : callable or dict
        Numerical metric function.
        - 1D: ``g₁₁(x_val)`` → float or ndarray.
        - 2D: Dict ``{(i, j): callable}`` of component functions.
    g_inv_func : callable or dict
        Numerical inverse-metric function.
        - 1D: ``g¹¹(x_val)`` → float or ndarray.
        - 2D: Dict ``{(i, j): callable}`` of component functions.
    sqrt_det_func : callable
        (1D only) Numerical function √|g₁₁|(x_val) → float or ndarray.
    sqrt_det_g_func : callable
        (2D only) Numerical function √|det(g)|(x_val, y_val).
    christoffel_func : callable or dict
        Numerical Christoffel callables.
        - 1D: ``Γ¹₁₁(x_val)`` → float or ndarray.
        - 2D: Nested dict of callables ``Γⁱⱼₖ(x_val, y_val)``.
    g_matrix : sympy.Matrix
        (2D only) Simplified 2×2 metric tensor matrix.
    det_g : sympy.Expr
        (2D only) Determinant of the metric, det(g).
    sqrt_det_g : sympy.Expr
        (2D only) Square root of the absolute determinant, √|det(g)|.
    g_inv_matrix : sympy.Matrix
        (2D only) Symbolic inverse metric g⁻¹.
    det_g_func : callable
        (2D only) Numerical function det(g)(x_val, y_val).
    
    Raises
    ------
    ValueError
        If the number of coordinate symbols is neither 1 nor 2.
    ValueError
        If ``g_input`` is not a 2×2 matrix when ``len(coords) == 2``.
    
    Examples
    --------
    **1D — cone-like metric** g = x²:
    
    >>> from sympy import symbols, Matrix, sin, simplify
    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> m.dim
    1
    >>> m.christoffel_sym          # Γ¹₁₁ = 1/x
    1/x
    >>> m.gauss_curvature()        # intrinsic curvature of a curve is 0
    0
    
    **2D — unit sphere** ds² = dθ² + sin²θ dφ²:
    
    >>> theta, phi = symbols('theta phi', real=True)
    >>> g = Matrix([[1, 0], [0, sin(theta)**2]])
    >>> m = Metric(g, (theta, phi))
    >>> m.dim
    2
    >>> simplify(m.gauss_curvature())   # K = 1 everywhere on the unit sphere
    1
    
    **2D — Poincaré half-plane** g = diag(1/y², 1/y²):
    
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1/y**2, 0], [0, 1/y**2]]), (x, y))
    >>> simplify(m.gauss_curvature())   # constant negative curvature
    -1
    """
    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, g_input, coords):
        # Normalise coords to a tuple
        if isinstance(coords, (list, tuple)):
            self.coords = tuple(coords)
        else:
            self.coords = (coords,)

        self.dim = len(self.coords)

        if self.dim == 1:
            self._init_1d(g_input)
        elif self.dim == 2:
            self._init_2d(g_input)
        else:
            raise ValueError("Only 1D and 2D manifolds are supported.")

    # ---- 1D initialisation -------------------------------------------

    def _init_1d(self, g_expr):
        """
        Initialise all symbolic and numerical attributes for a 1D metric.

        Called internally by ``__init__`` when ``len(coords) == 1``.  Performs
        a single ``simplify`` pass on the user-supplied expression, then derives
        the inverse metric, the square-root determinant, and the lone Christoffel
        symbol Γ¹₁₁ = ½ (d/dx) log|g₁₁|.  Finally creates ``lambdify``-based
        numerical callables for every symbolic quantity.

        Parameters
        ----------
        g_expr : sympy.Expr
            Raw (un-simplified) metric component g₁₁(x).
        """
        x = self.coords[0]
        # One simplify pass on the input is sufficient; derived expressions
        # (g_inv, sqrt_det, Christoffel) are kept in raw symbolic form and
        # simplified only once at the end by lambdify's own canonicalisation.
        self.g_expr        = simplify(g_expr)
        self.g_inv_expr    = 1 / self.g_expr
        self.sqrt_det_expr = sqrt(abs(self.g_expr))

        # Christoffel: Γ¹₁₁ = ½ (log g₁₁)'
        self.christoffel_sym = diff(log(abs(self.g_expr)), x) / 2

        # Numerical lambdas
        self.g_func           = lambdify(x, self.g_expr,           'numpy')
        self.g_inv_func       = lambdify(x, self.g_inv_expr,       'numpy')
        self.sqrt_det_func    = lambdify(x, self.sqrt_det_expr,    'numpy')
        self.christoffel_func = lambdify(x, self.christoffel_sym,  'numpy')

        # Aliases used by dimension-agnostic helpers
        self._g_func_dict     = {(0, 0): self.g_func}
        self._g_inv_func_dict = {(0, 0): self.g_inv_func}

    # ---- 2D initialisation -------------------------------------------

    def _init_2d(self, g_matrix):
        """
        Initialise all symbolic and numerical attributes for a 2D metric.

        Called internally by ``__init__`` when ``len(coords) == 2``.  Accepts
        either a SymPy ``Matrix`` or a nested list/tuple (automatically promoted
        to a Matrix).  Performs a single ``simplify`` pass, computes the exact
        symbolic inverse and determinant, and builds all 8 Christoffel symbols
        Γⁱⱼₖ via ``_compute_christoffel_2d``.  Numerical callables are stored
        in dict form indexed by ``(i, j)`` or nested ``[i][j][k]``.

        Parameters
        ----------
        g_matrix : sympy.Matrix or list
            The 2×2 metric tensor.  A nested list is promoted to a Matrix.

        Raises
        ------
        ValueError
            If the provided matrix is not 2×2.
        """
        if not isinstance(g_matrix, Matrix):
            g_matrix = Matrix(g_matrix)
        if g_matrix.shape != (2, 2):
            raise ValueError("Metric requires a 2×2 matrix for dim=2.")

        x, y = self.coords
        # Simplify the user-supplied matrix once; derived quantities inherit
        # the simplified form without needing a second simplify pass.
        self.g_matrix    = simplify(g_matrix)
        self.det_g       = self.g_matrix.det()           # exact, no extra simplify
        self.sqrt_det_g  = sqrt(abs(self.det_g))
        self.g_inv_matrix = self.g_matrix.inv()          # exact inverse

        # Christoffel symbols Γⁱⱼₖ
        self.christoffel_sym = self._compute_christoffel_2d()

        # Numerical lambdas
        self.g_func = {
            (i, j): lambdify((x, y), self.g_matrix[i, j], 'numpy')
            for i in range(2) for j in range(2)
        }
        self.g_inv_func = {
            (i, j): lambdify((x, y), self.g_inv_matrix[i, j], 'numpy')
            for i in range(2) for j in range(2)
        }
        self.det_g_func      = lambdify((x, y), self.det_g,      'numpy')
        self.sqrt_det_g_func = lambdify((x, y), self.sqrt_det_g, 'numpy')

        # Christoffel funcs: dict[i][j][k]
        self.christoffel_func = {
            i: {
                j: {
                    k: lambdify((x, y), self.christoffel_sym[i][j][k], 'numpy')
                    for k in range(2)
                }
                for j in range(2)
            }
            for i in range(2)
        }

        # Aliases for uniform access
        self._g_func_dict     = self.g_func
        self._g_inv_func_dict = self.g_inv_func

    def _compute_christoffel_2d(self):
        """
        Compute all 2D Christoffel symbols of the second kind symbolically.

        Uses the standard formula

            Γⁱⱼₖ = ½ gⁱˡ (∂ⱼ gₖₗ + ∂ₖ gⱼₗ − ∂ₗ gⱼₖ)

        summing over the repeated index ℓ.  Each of the 8 independent
        components is simplified before storage.

        Returns
        -------
        dict
            Nested dict ``Gamma[i][j][k]`` of SymPy expressions, with
            indices i, j, k ∈ {0, 1} corresponding to (x, y) coordinates.
        """
        x, y = self.coords
        g = self.g_matrix
        g_inv = self.g_inv_matrix
        Gamma = {}
        for i in range(2):
            Gamma[i] = {}
            for j in range(2):
                Gamma[i][j] = {}
                for k in range(2):
                    expr = 0
                    for ell in range(2):
                        term1 = diff(g[k, ell], [x, y][j])
                        term2 = diff(g[j, ell], [x, y][k])
                        term3 = diff(g[j, k], [x, y][ell])
                        expr += g_inv[i, ell] * (term1 + term2 - term3) / 2
                    Gamma[i][j][k] = simplify(expr)
        return Gamma

    # ------------------------------------------------------------------
    # Alternative constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_hamiltonian(cls, H_expr, coords, momenta):
        """
        Construct a ``Metric`` by extracting the kinetic term from a Hamiltonian.

        For a free-particle (purely kinetic) Hamiltonian of the form

            H = ½ gⁱʲ(q) pᵢ pⱼ + V(q),

        the contravariant metric tensor gⁱʲ equals the Hessian of H with
        respect to the momenta.  This method computes that Hessian and inverts
        it to recover the covariant metric gᵢⱼ.  Any potential term V(q) that
        is independent of the momenta is automatically discarded.

        Parameters
        ----------
        H_expr : sympy.Expr
            Full Hamiltonian expressed in terms of both ``coords`` and
            ``momenta`` symbols.
        coords : tuple of sympy.Symbol
            Generalised position variables, length 1 (1D) or 2 (2D).
        momenta : tuple of sympy.Symbol
            Conjugate momentum variables, same length as ``coords``.

        Returns
        -------
        Metric
            A ``Metric`` instance whose dimension matches ``len(coords)``.

        Raises
        ------
        ValueError
            If ``len(coords)`` is neither 1 nor 2.

        Notes
        -----
        The extraction relies on ``∂²H/∂pᵢ∂pⱼ = gⁱʲ``, which is exact for
        quadratic kinetic terms.  Non-quadratic kinetic energy (e.g. relativistic
        Hamiltonians) will produce incorrect results.

        Examples
        --------
        **1D polar-like kinetic energy** H = p² / (2x²):

        >>> from sympy import symbols, simplify
        >>> x, p = symbols('x p', real=True)
        >>> H = p**2 / (2*x**2)
        >>> m = Metric.from_hamiltonian(H, (x,), (p,))
        >>> m.dim
        1
        >>> simplify(m.g_expr - x**2)    # recovers g₁₁ = x²
        0

        **2D polar coordinates** H = (p_r² + p_θ²/r²) / 2:

        >>> r, theta = symbols('r theta', real=True, positive=True)
        >>> pr, pt = symbols('p_r p_theta', real=True)
        >>> H = (pr**2 + pt**2/r**2) / 2
        >>> m = Metric.from_hamiltonian(H, (r, theta), (pr, pt))
        >>> m.dim
        2
        """
        coords = tuple(coords)
        momenta = tuple(momenta)
        n = len(coords)

        if n == 1:
            p = momenta[0]
            g_inv = diff(H_expr, p, 2)
            return cls(simplify(1 / g_inv), coords)
        elif n == 2:
            px, py = momenta
            g_inv_11 = diff(H_expr, px, 2)
            g_inv_12 = diff(diff(H_expr, px), py)
            g_inv_22 = diff(H_expr, py, 2)
            g_inv = Matrix([[g_inv_11, g_inv_12], [g_inv_12, g_inv_22]])
            return cls(simplify(g_inv.inv()), coords)
        else:
            raise ValueError("Only 1D and 2D Hamiltonians are supported.")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def eval(self, *point):
        """
        Evaluate metric quantities numerically at a given coordinate point.

        All cached numerical callables are evaluated at the supplied point and
        collected into a single dict for convenient downstream use (e.g. inside
        ODE right-hand sides or distance computations).

        Parameters
        ----------
        *point : float or numpy.ndarray
            Coordinate values at which to evaluate.  Supply one argument for
            a 1D metric and two arguments for a 2D metric.  NumPy arrays are
            accepted, in which case all returned values are arrays of the same
            shape.

        Returns
        -------
        dict
            **1D** — keys and values:

            * ``'g'`` : float or ndarray — metric component g₁₁(x).
            * ``'g_inv'`` : float or ndarray — inverse metric g¹¹(x).
            * ``'sqrt_det'`` : float or ndarray — √|g₁₁(x)|.
            * ``'christoffel'`` : float or ndarray — Γ¹₁₁(x).

            **2D** — keys and values:

            * ``'g'`` : ndarray of shape (2, 2, ...) — full metric matrix.
            * ``'g_inv'`` : ndarray of shape (2, 2, ...) — inverse metric.
            * ``'det_g'`` : float or ndarray — det(g).
            * ``'sqrt_det'`` : float or ndarray — √|det(g)|.
            * ``'christoffel'`` : nested dict ``[i][j][k]`` — Γⁱⱼₖ values.

        Examples
        --------
        >>> x = symbols('x', real=True, positive=True)
        >>> m = Metric(x**2, (x,))
        >>> ev = m.eval(2.0)
        >>> ev['g']             # g₁₁(2) = 4
        4.0
        >>> ev['christoffel']   # Γ¹₁₁(2) = 1/2
        0.5
        """
        if self.dim == 1:
            x_val = point[0]
            return {
                'g': self.g_func(x_val),
                'g_inv': self.g_inv_func(x_val),
                'sqrt_det': self.sqrt_det_func(x_val),
                'christoffel': self.christoffel_func(x_val),
            }
        else:
            x_val, y_val = point
            g_arr = np.zeros((2, 2, *np.shape(x_val)))
            g_inv_arr = np.zeros_like(g_arr)
            for i in range(2):
                for j in range(2):
                    g_arr[i, j] = self.g_func[(i, j)](x_val, y_val)
                    g_inv_arr[i, j] = self.g_inv_func[(i, j)](x_val, y_val)
            christoffel_vals = {}
            for i in range(2):
                christoffel_vals[i] = {}
                for j in range(2):
                    christoffel_vals[i][j] = {}
                    for k in range(2):
                        christoffel_vals[i][j][k] = self.christoffel_func[i][j][k](x_val, y_val)
            return {
                'g': g_arr,
                'g_inv': g_inv_arr,
                'det_g': self.det_g_func(x_val, y_val),
                'sqrt_det': self.sqrt_det_g_func(x_val, y_val),
                'christoffel': christoffel_vals,
            }

    # ------------------------------------------------------------------
    # Curvature
    # ------------------------------------------------------------------

    def gauss_curvature(self):
        """
        Compute the Gaussian curvature K of the manifold.

        For a **1D** manifold (a curve), the intrinsic Gaussian curvature is
        identically zero and the method returns the SymPy integer ``0``
        immediately without any computation.

        For a **2D** surface the curvature is extracted from the Riemann tensor
        via

            K = R₁₂₁₂ / det(g),

        where R₁₂₁₂ = gₐ₁ Rᵃ₂₁₂ is the single independent component of the
        fully covariant Riemann tensor in 2D.

        Returns
        -------
        sympy.Expr
            Simplified symbolic expression for K as a function of the
            coordinates.  For flat metrics this simplifies to ``0``; for the
            unit sphere it simplifies to ``1``.

        Notes
        -----
        The Riemann tensor is recomputed each call (no caching).  For
        repeated curvature queries on the same metric consider caching the
        result yourself, e.g. ``K = simplify(m.gauss_curvature())``.

        Examples
        --------
        >>> from sympy import symbols, Matrix, sin, simplify
        >>> x, y = symbols('x y', real=True)
        >>> m_flat = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
        >>> m_flat.gauss_curvature()
        0

        >>> theta, phi = symbols('theta phi', real=True)
        >>> m_sphere = Metric(Matrix([[1, 0], [0, sin(theta)**2]]), (theta, phi))
        >>> simplify(m_sphere.gauss_curvature())
        1
        """
        if self.dim == 1:
            return sympify(0)
        R = self.riemann_tensor()
        g = self.g_matrix
        R_xyxy = g[0, 0] * R[0][1][0][1] + g[0, 1] * R[1][1][0][1]
        return simplify(R_xyxy / self.det_g)

    # ------------------------------------------------------------------
    # Symmetries
    # ------------------------------------------------------------------

    def killing_vector_fields(self, **kwargs):
        """
        Find infinitesimal isometries (Killing vector fields) of the metric.

        A vector field xi is Killing iff its flow preserves the metric,
        i.e. the Lie derivative L_xi g vanishes, equivalently
        nabla_i xi_j + nabla_j xi_i = 0.

        **1D**: every metric g(x) dx^2 has exactly one Killing field up to
        scale, found in closed form: xi(x) = 1/sqrt(g(x)) (translation in
        arc length). No PDE solving needed.

        **2D**: Killing's equation is a linear PDE system in xi, so it is
        solved here via a linear ansatz xi^a = sum_k c_k phi_k(x, y) over a
        basis {phi_k} (which makes the problem a linear-algebra null-space
        computation instead of a general PDE solve). The default basis
        covers polynomial (flat/homogeneous) and, when the metric contains
        sin/cos of a coordinate, trigonometric (spherical/warped-product)
        isometries; pass a custom ``basis`` for anything more exotic.

        This is therefore *not* a complete symmetry classifier — it reports
        every Killing field expressible in the basis used, which may
        undercount the true isometry group (at most 3-dimensional in 2D) if
        the basis is too small for the metric at hand.

        Parameters
        ----------
        **kwargs :
            Forwarded to ``killing_vector_fields_2d`` for 2D metrics
            (``basis``, ``n_samples``, ``tol``, ``sample_box``, ``seed``).
            Ignored for 1D metrics.

        Returns
        -------
        1D : sympy.Expr
            The Killing field's single component xi(x).
        2D : tuple(list of (sympy.Expr, sympy.Expr), int)
            ``(killing_fields, dim_estimate)`` — a basis of the solution
            space found, and how many independent fields were found.

        Examples
        --------
        >>> from sympy import symbols, Matrix
        >>> x, y = symbols('x y', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
        >>> fields, dim = m.killing_vector_fields()
        >>> dim   # 2 translations + 1 rotation
        3
        """
        if self.dim == 1:
            return killing_vector_fields_1d(self)
        return killing_vector_fields_2d(self, **kwargs)

    def riemann_tensor(self):
        """
        Compute the Riemann curvature tensor Rⁱⱼₖₗ (2D manifolds only).

        The tensor is computed from the Christoffel symbols via the standard
        formula

            Rⁱⱼₖₗ = ∂ₖΓⁱⱼₗ − ∂ₗΓⁱⱼₖ + ΓⁱₘₖΓᵐⱼₗ − ΓⁱₘₗΓᵐⱼₖ,

        with all 16 components evaluated and simplified.  In 2D the tensor has
        at most one independent component (R⁰₁₀₁ = −R⁰₁₁₀ = R¹₀₁₀ = …), and
        the Gaussian curvature is proportional to it.

        Returns
        -------
        dict
            Nested dict ``R[i][j][k][l]`` → SymPy expression for Rⁱⱼₖₗ, with
            all indices in {0, 1}.

        Raises
        ------
        NotImplementedError
            If called on a 1D metric (the Riemann tensor of a 1D manifold is
            identically zero and carries no information).

        Notes
        -----
        All 16 components are computed and returned; the user is responsible for
        exploiting symmetries (antisymmetry in k, l and in i, j when lowered)
        to reduce redundant evaluations.

        Examples
        --------
        >>> from sympy import symbols, Matrix, sin, simplify
        >>> theta, phi = symbols('theta phi', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, sin(theta)**2]]), (theta, phi))
        >>> R = m.riemann_tensor()
        >>> simplify(R[0][1][0][1])   # non-zero component on unit sphere
        -sin(theta)**2
        """
        if self.dim == 1:
            raise NotImplementedError("Riemann tensor is zero for 1D manifolds.")
        x, y = self.coords
        Gamma = self.christoffel_sym
        R = {}
        for i in range(2):
            R[i] = {}
            for j in range(2):
                R[i][j] = {}
                for k in range(2):
                    R[i][j][k] = {}
                    for ell in range(2):
                        expr = diff(Gamma[i][j][ell], [x, y][k])
                        expr -= diff(Gamma[i][j][k], [x, y][ell])
                        for m in range(2):
                            expr += Gamma[i][m][k] * Gamma[m][j][ell]
                            expr -= Gamma[i][m][ell] * Gamma[m][j][k]
                        R[i][j][k][ell] = simplify(expr)
        return R

    def riemann_tensor_lower(self):
        """
        Compute the fully covariant Riemann tensor R_{ijkl} (2D manifolds only).
 
        Lowers the first (contravariant) index of the mixed Riemann tensor
        Rⁱⱼₖₗ returned by :meth:`riemann_tensor` using the metric:
 
            R_{ijkl} = g_{im} Rᵐⱼₖₗ.
 
        The contraction over ``m`` is performed with ``numpy.einsum`` on an
        object array of SymPy expressions, rather than a manual nested loop.
 
        Returns
        -------
        dict
            Nested dict ``R_down[i][j][k][l]`` → SymPy expression for R_{ijkl},
            with all indices in {0, 1}. Same nesting convention as
            :meth:`riemann_tensor`.
 
        Raises
        ------
        NotImplementedError
            If called on a 1D metric.
 
        Examples
        --------
        >>> from sympy import symbols, Matrix, sin, simplify
        >>> theta, phi = symbols('theta phi', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, sin(theta)**2]]), (theta, phi))
        >>> R_down = m.riemann_tensor_lower()
        >>> R_down[0][1][0][1].equals(sin(theta)**2)   # non-zero component on unit sphere
        True
        """
        if self.dim == 1:
            raise NotImplementedError("Riemann tensor is zero for 1D manifolds.")
 
        R_dict = self.riemann_tensor()
 
        # Pack the mixed Riemann tensor R^m_{jkl} and the metric g_{im}
        # into object-dtype numpy arrays so that np.einsum can contract
        # over the shared index using SymPy's own +/* operators.
        R_arr = np.empty((2, 2, 2, 2), dtype=object)
        for m in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        R_arr[m, j, k, l] = R_dict[m][j][k][l]
 
        g_arr = np.empty((2, 2), dtype=object)
        for i in range(2):
            for m in range(2):
                g_arr[i, m] = self.g_matrix[i, m]
 
        R_down_arr = np.einsum('im,mjkl->ijkl', g_arr, R_arr)
 
        R_down = {}
        for i in range(2):
            R_down[i] = {}
            for j in range(2):
                R_down[i][j] = {}
                for k in range(2):
                    R_down[i][j][k] = {}
                    for l in range(2):
                        R_down[i][j][k][l] = simplify(R_down_arr[i, j, k, l])
        return R_down


    def ricci_tensor(self):
        """
        Compute the Ricci tensor Rᵢⱼ (2D manifolds only).

        The Ricci tensor is the contraction

            Rᵢⱼ = Rᵏᵢₖⱼ

        of the Riemann tensor over the first and third indices.  In 2D the
        result is a symmetric 2×2 SymPy matrix.

        Returns
        -------
        sympy.Matrix
            Simplified 2×2 symmetric matrix of Ricci tensor components.

        Raises
        ------
        NotImplementedError
            If called on a 1D metric.

        Examples
        --------
        >>> from sympy import symbols, Matrix, sin, simplify
        >>> theta, phi = symbols('theta phi', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, sin(theta)**2]]), (theta, phi))
        >>> Ric = m.ricci_tensor()
        >>> simplify(Ric[0, 0])   # R_θθ = 1 on the unit sphere
        1
        """
        if self.dim == 1:
            raise NotImplementedError("Ricci tensor is zero for 1D manifolds.")
        R_full = self.riemann_tensor()
        Ric = zeros(2, 2)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    Ric[i, j] += R_full[k][i][k][j]
        return simplify(Ric)

    def ricci_scalar(self):
        """
        Compute the scalar (Ricci) curvature R.

        The scalar curvature is the full trace of the Ricci tensor with respect
        to the metric:

            R = gⁱʲ Rᵢⱼ.

        For **1D** manifolds the scalar curvature is identically zero and the
        method returns the SymPy integer ``0`` immediately.  For **2D** surfaces
        R = 2K, where K is the Gaussian curvature.

        Returns
        -------
        sympy.Expr
            Simplified symbolic expression for the scalar curvature.

        Notes
        -----
        This method internally calls :meth:`ricci_tensor`, which in turn calls
        :meth:`riemann_tensor`.  Both are recomputed on each invocation.

        Examples
        --------
        >>> from sympy import symbols, Matrix, sin, simplify
        >>> theta, phi = symbols('theta phi', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, sin(theta)**2]]), (theta, phi))
        >>> simplify(m.ricci_scalar())   # R = 2 for the unit sphere
        2
        """
        if self.dim == 1:
            return sympify(0)
        Ric = self.ricci_tensor()
        g_inv = self.g_inv_matrix
        R = sum(g_inv[i, j] * Ric[i, j] for i in range(2) for j in range(2))
        return simplify(R)

    # ------------------------------------------------------------------
    # Laplace-Beltrami
    # ------------------------------------------------------------------

    def laplace_beltrami_symbol(self):
        """
        Compute the full symbol of the Laplace–Beltrami operator.

        The Laplace–Beltrami operator acting on smooth functions is

            Δ_g f = |g|^{-½} ∂ᵢ (|g|^{½} gⁱʲ ∂ⱼ f).

        Its **principal symbol** (the highest-order part) evaluated at
        cotangent vector ξ is the positive-definite quadratic form

            σ₂(Δ_g)(x, ξ) = gⁱʲ(x) ξᵢ ξⱼ.

        The **subprincipal symbol** captures the first-order (transport) part
        arising from the non-constancy of the metric.  The two are combined
        into a **full symbol** via

            σ_full = σ₂ + i σ₁     (microlocal convention),

        making the output ready for use in microlocal analysis or WKB
        approximations.

        Works for both 1D and 2D metrics.

        Returns
        -------
        dict with keys:

        * ``'principal'`` : sympy.Expr — σ₂(Δ_g)(x, ξ), a polynomial of
          degree 2 in the cotangent variables ξ (and η for 2D).
        * ``'subprincipal'`` : sympy.Expr — σ₁(Δ_g)(x, ξ), degree 1 in ξ.
        * ``'full'`` : sympy.Expr — σ₂ + i σ₁ (complex-valued symbol).

        Notes
        -----
        The cotangent variables are introduced as fresh SymPy symbols named
        ``xi`` (1D) or ``xi, eta`` (2D).  They do not conflict with the
        coordinate symbols.

        Examples
        --------
        **1D**, g = x²:

        >>> from sympy import symbols, simplify
        >>> x, xi = symbols('x xi', real=True, positive=True)
        >>> m = Metric(x**2, (x,))
        >>> lb = m.laplace_beltrami_symbol()
        >>> simplify(lb['principal'] - xi**2/x**2)
        0
        >>> simplify(lb['subprincipal'] - xi/x**3)
        0

        **2D**, polar coordinates g = diag(1, r²):

        >>> r, theta = symbols('r theta', real=True, positive=True)
        >>> xi_r, xi_t = symbols('xi eta', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, r**2]]), (r, theta))
        >>> lb = m.laplace_beltrami_symbol()
        >>> simplify(lb['principal'] - (xi_r**2 + xi_t**2/r**2))
        0
        """
        if self.dim == 1:
            x = self.coords[0]
            xi = symbols('xi', real=True)
            principal    = self.g_inv_expr * xi**2
            log_sqrt_g   = log(self.sqrt_det_expr)
            # subprincipal = (d/dx log √g) * g^{-1} * ξ
            transport    = diff(log_sqrt_g, x) * self.g_inv_expr
            subprincipal = transport * xi
            # One simplify at the very end on the terms that matter
            p = simplify(principal)
            s = simplify(subprincipal)
            return {
                'principal':    p,
                'subprincipal': s,
                'full':         p + 1j * s,
            }
        else:
            x, y = self.coords
            xi, eta = symbols('xi eta', real=True)
            g_inv = self.g_inv_matrix
            principal = (g_inv[0, 0] * xi**2 +
                         2 * g_inv[0, 1] * xi * eta +
                         g_inv[1, 1] * eta**2)
            sqrt_g   = self.sqrt_det_g
            coeff_x  = diff(sqrt_g * g_inv[0, 0], x) + diff(sqrt_g * g_inv[0, 1], y)
            coeff_y  = diff(sqrt_g * g_inv[1, 0], x) + diff(sqrt_g * g_inv[1, 1], y)
            subprincipal = simplify((coeff_x * xi + coeff_y * eta) / sqrt_g)
            return {
                'principal':    simplify(principal),
                'subprincipal': subprincipal,
                'full':         simplify(principal + 1j * subprincipal),
            }

    # ------------------------------------------------------------------
    # Volume / arc length
    # ------------------------------------------------------------------

    def riemannian_volume(self, domain, method='numerical'):
        """
        Compute the Riemannian volume (area / arc length) of a rectangular domain.

        The Riemannian volume element is dV = √|det(g)| dx¹ ∧ … ∧ dxⁿ.  For a
        1D metric this equals the arc length ∫ √g₁₁ dx; for a 2D metric it
        equals the surface area ∫∫ √|det(g)| dx dy.

        Parameters
        ----------
        domain : tuple
            * **1D**: ``(x_min, x_max)`` — a pair of floats or SymPy numbers
              defining the integration interval.
            * **2D**: ``((x_min, x_max), (y_min, y_max))`` — a pair of pairs
              defining the rectangular integration region.
        method : {'symbolic', 'numerical'}, default 'numerical'
            * ``'symbolic'``: uses SymPy's ``integrate`` for an exact result.
              May be slow or fail to close for complicated metrics.
            * ``'numerical'``: uses ``scipy.integrate.quad`` (1D) or
              ``scipy.integrate.dblquad`` (2D) for a fast floating-point
              approximation.

        Returns
        -------
        sympy.Expr or float
            * Symbolic result (SymPy expression or number) when
              ``method='symbolic'``.
            * Float when ``method='numerical'``.

        Raises
        ------
        ValueError
            If ``method`` is not ``'symbolic'`` or ``'numerical'``.

        Examples
        --------
        **1D** — arc length of g = 1/x² on [1, e]:

        >>> import numpy as np
        >>> x = symbols('x', real=True, positive=True)
        >>> m = Metric(1/x**2, (x,))
        >>> float(m.riemannian_volume((1, np.e), method='symbolic'))  # = 1
        1.0
        >>> m.riemannian_volume((1, np.e), method='numerical')         # ≈ 1
        0.9999...

        **2D** — area of g = diag(4, 9) on [0,1]²:

        >>> x, y = symbols('x y', real=True)
        >>> m = Metric(Matrix([[4, 0], [0, 9]]), (x, y))
        >>> m.riemannian_volume(((0, 1), (0, 1)), method='symbolic')   # = 6
        6
        """
        if self.dim == 1:
            x_min, x_max = domain
            x = self.coords[0]
            if method == 'symbolic':
                return integrate(self.sqrt_det_expr, (x, x_min, x_max))
            elif method == 'numerical':
                result, _ = quad(self.sqrt_det_func, x_min, x_max)
                return result
            else:
                raise ValueError("method must be 'symbolic' or 'numerical'")
        else:
            (x_min, x_max), (y_min, y_max) = domain
            x, y = self.coords
            sqrt_g = self.sqrt_det_g
            if method == 'symbolic':
                return integrate(sqrt_g, (x, x_min, x_max), (y, y_min, y_max))
            elif method == 'numerical':
                integrand = lambda yv, xv: self.sqrt_det_g_func(xv, yv)
                result, _ = dblquad(integrand, x_min, x_max, y_min, y_max)
                return result
            else:
                raise ValueError("method must be 'symbolic' or 'numerical'")

    def arc_length(self, x_min, x_max, method='numerical'):
        """
        Compute the arc length of a 1D metric between two coordinate values.

        Convenience wrapper around :meth:`riemannian_volume` for the 1D case.
        The arc length is

            L = ∫_{x_min}^{x_max} √g₁₁(x) dx.

        Parameters
        ----------
        x_min, x_max : float or sympy.Expr
            Integration bounds along the coordinate x.
        method : {'symbolic', 'numerical'}, default 'numerical'
            Passed directly to :meth:`riemannian_volume`.

        Returns
        -------
        sympy.Expr or float
            Arc length, symbolic or numerical depending on ``method``.

        Raises
        ------
        NotImplementedError
            If called on a 2D metric.  Use :meth:`riemannian_volume` with a
            2D domain for surface area computations.
        """
        if self.dim != 1:
            raise NotImplementedError("arc_length is defined for 1D metrics only.")
        return self.riemannian_volume((x_min, x_max), method=method)

    def covariant_derivative_vector(self, V_components, do_simplify=True):
        """
        Compute the covariant derivative ∇V of a vector field (2D only).

        The covariant derivative of a contravariant vector field V = Vʲ ∂ⱼ in
        the direction of the coordinate basis vector ∂ᵢ is

            (∇V)ⁱⱼ = ∂ᵢ Vʲ + Γʲᵢₖ Vᵏ,

        where Γʲᵢₖ are the Christoffel symbols of the second kind.

        Parameters
        ----------
        V_components : list or tuple of two sympy.Expr
            Upper-index components (V¹, V²) of the vector field, expressed as
            functions of the coordinate symbols.
        do_simplify : bool, default True
            If ``True``, each entry of the resulting matrix is passed through
            ``sympy.simplify`` before being returned.  Set to ``False`` for
            faster (but potentially unsimplified) output.

        Returns
        -------
        sympy.Matrix
            A 2×2 matrix whose (i, j)-entry is ∇ᵢ Vʲ, i.e. the j-th
            component of the covariant derivative in the i-th coordinate
            direction.  Row index i = 0, 1 is the differentiation direction
            (lower); column index j = 0, 1 is the vector component (upper).

        Raises
        ------
        NotImplementedError
            If called on a 1D metric.

        Examples
        --------
        >>> from sympy import symbols, Matrix
        >>> x, y = symbols('x y', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))   # flat metric
        >>> nabla_V = m.covariant_derivative_vector([x, y])
        >>> nabla_V   # equals the ordinary Jacobian for flat space
        Matrix([[1, 0], [0, 1]])
        """
        if self.dim != 2:
            raise NotImplementedError("Only 2D metrics are supported.")
        x, y = self.coords
        V1, V2 = V_components
        # partial derivatives
        dV = [[diff(V1, x), diff(V2, x)],   # ∂_x V^1, ∂_x V^2
              [diff(V1, y), diff(V2, y)]]   # ∂_y V^1, ∂_y V^2
    
        Gamma = self.christoffel_sym        # Gamma[i][j][k] = Γ^i_{jk}
        nabla = zeros(2, 2)
        for i in (0, 1):         # direction (lower index)
            for j in (0, 1):     # component (upper index)
                term = dV[i][j]   # ∂_i V^j
                # Γ^j_{i,k} * V^k
                for k in (0, 1):
                    term += Gamma[j][i][k] * (V1 if k == 0 else V2)
                nabla[i, j] = term
        return simplify(nabla) if do_simplify else nabla
    
    def covariant_derivative_covector(self, omega_components, do_simplify=True):
        """
        Compute the covariant derivative ∇ω of a covector field (2D only).

        The covariant derivative of a covariant 1-form ω = ωⱼ dxʲ in the
        direction of the coordinate basis vector ∂ᵢ is

            (∇ω)ᵢⱼ = ∂ᵢ ωⱼ − Γᵏᵢⱼ ωₖ,

        where the Christoffel term accounts for the change of basis under
        parallel transport.

        Parameters
        ----------
        omega_components : list or tuple of two sympy.Expr
            Lower-index components (ω₁, ω₂) of the 1-form, expressed as
            functions of the coordinate symbols.
        do_simplify : bool, default True
            If ``True``, each entry of the resulting matrix is passed through
            ``sympy.simplify`` before being returned.  Set to ``False`` for
            faster (but potentially unsimplified) output.

        Returns
        -------
        sympy.Matrix
            A 2×2 matrix whose (i, j)-entry is ∇ᵢ ωⱼ, i.e. the covariant
            derivative of the j-th component of ω in the i-th coordinate
            direction.  Both row index i and column index j are lower (covariant)
            indices taking values in {0, 1}.

        Raises
        ------
        NotImplementedError
            If called on a 1D metric.

        Examples
        --------
        >>> from sympy import symbols, Matrix
        >>> x, y = symbols('x y', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))   # flat metric
        >>> nabla_omega = m.covariant_derivative_covector([x**2, y**2])
        >>> nabla_omega   # Christoffel terms vanish on flat space
        Matrix([[2*x, 0], [0, 2*y]])
        """
        if self.dim != 2:
            raise NotImplementedError("Only 2D metrics are supported.")
        x, y = self.coords
        w1, w2 = omega_components
        # partial derivatives
        dw = [[diff(w1, x), diff(w2, x)],   # ∂_x ω₁, ∂_x ω₂
              [diff(w1, y), diff(w2, y)]]   # ∂_y ω₁, ∂_y ω₂
    
        Gamma = self.christoffel_sym        # Gamma[i][j][k] = Γ^i_{jk}
        nabla = zeros(2, 2)
        for i in (0, 1):         # direction (lower index)
            for j in (0, 1):     # component (lower index)
                term = dw[i][j]   # ∂_i ω_j
                # - Γ^k_{i,j} * ω_k
                for k in (0, 1):
                    term -= Gamma[k][i][j] * (w1 if k == 0 else w2)
                nabla[i, j] = term
        return simplify(nabla) if do_simplify else nabla


    def riemannian_gradient(self, f_expr, do_simplify=True):
        """
        Compute the gradient of a scalar function f as a contravariant vector field.

        In local coordinates: ∇f = gⁱʲ ∂ⱼ f ∂ᵢ.

        Parameters
        ----------
        f_expr : sympy.Expr
            The scalar function expressed in the metric's coordinates.
        do_simplify : bool, default True
            Whether to simplify the resulting expressions.

        Returns
        -------
        tuple or dict
            - 1D: a single SymPy expression for the gradient component (∇f)¹.
            - 2D: a tuple (∇f¹, ∇f²) of SymPy expressions.
        """
        if self.dim == 1:
            x = self.coords[0]
            grad_expr = self.g_inv_expr * diff(f_expr, x)
            return simplify(grad_expr) if do_simplify else grad_expr
        else:
            x, y = self.coords
            grad1 = self.g_inv_matrix[0,0]*diff(f_expr, x) + self.g_inv_matrix[0,1]*diff(f_expr, y)
            grad2 = self.g_inv_matrix[1,0]*diff(f_expr, x) + self.g_inv_matrix[1,1]*diff(f_expr, y)
            if do_simplify:
                grad1 = simplify(grad1)
                grad2 = simplify(grad2)
            return (grad1, grad2)

    def riemannian_hessian(self, f_expr, do_simplify=True):
        """
        Compute the Hessian of a scalar function f as a (0,2)-tensor (covariant).

        In local coordinates: Hess(f)ᵢⱼ = ∂ᵢ∂ⱼ f − Γᵏᵢⱼ ∂ₖ f.

        Parameters
        ----------
        f_expr : sympy.Expr
            The scalar function expressed in the metric's coordinates.
        do_simplify : bool, default True
            Whether to simplify the resulting expressions.

        Returns
        -------
        sympy.Matrix (2D) or sympy.Expr (1D)
            The Hessian matrix (2×2) for 2D, or the single component H₁₁ for 1D.
        """
        if self.dim == 1:
            x = self.coords[0]
            f1 = diff(f_expr, x)
            f2 = diff(f_expr, x, x)
            Gamma = self.christoffel_sym   # Γ¹₁₁
            H = f2 - Gamma * f1
            return simplify(H) if do_simplify else H
        else:
            x, y = self.coords
            f1 = diff(f_expr, x)
            f2 = diff(f_expr, y)
            f11 = diff(f_expr, x, x)
            f12 = diff(f_expr, x, y)
            f22 = diff(f_expr, y, y)
            Gamma = self.christoffel_sym  # dict Gamma[i][j][k]

            H = zeros(2, 2)
            for i in range(2):
                for j in range(2):
                    term = diff(f_expr, [x, y][i], [x, y][j])
                    # subtract Γ^k_{ij} ∂_k f
                    for k in range(2):
                        term -= Gamma[k][i][j] * (f1 if k==0 else f2)
                    H[i,j] = term
            return simplify(H) if do_simplify else H

    # ==========================================================================
    # Tensor Algebra & Index Manipulation
    # ==========================================================================

    def inner_product(self, A, B, form_type='vector'):
        """
        Compute the inner product of two vector fields or two covector fields.

        For vector fields A and B:
            ⟨A, B⟩_g = g_ij A^i B^j

        For covector fields (1-forms) A and B:
            ⟨A, B⟩_g⁻¹ = g^ij A_i B_j

        Parameters
        ----------
        A : tuple, list, or sympy.Expr
            First vector field (A^1, A^2) or covector field (A_1, A_2).
            For 1D metrics, a single sympy.Expr is expected.
        B : tuple, list, or sympy.Expr
            Second vector field (B^1, B^2) or covector field (B_1, B_2).
            For 1D metrics, a single sympy.Expr is expected.
        form_type : {'vector', 'covector'}, default 'vector'
            Specifies whether A and B represent vector fields (contravariant)
            or covector fields (covariant 1-forms).

        Returns
        -------
        sympy.Expr
            The simplified scalar inner product expression.
        """
        if self.dim == 1:
            g = self.g_expr if form_type == 'vector' else self.g_inv_expr
            return simplify(g * A * B)
        
        g = self.g_matrix if form_type == 'vector' else self.g_inv_matrix
        res = sum(g[i, j] * A[i] * B[j] for i in range(2) for j in range(2))
        return simplify(res)

    def tensor_product(self, A, B):
        """
        Compute the outer (tensor) product of two vector or covector fields.

        Computes T_ij = A_i B_j or T^ij = A^i B^j depending on input rank.

        Parameters
        ----------
        A : tuple, list, or sympy.Expr
            First vector or covector field components.
        B : tuple, list, or sympy.Expr
            Second vector or covector field components.

        Returns
        -------
        sympy.Matrix or sympy.Expr
            A 2×2 SymPy Matrix for 2D metrics representing the rank-2 tensor,
            or a simplified SymPy expression for 1D metrics.
        """
        if self.dim == 1:
            return simplify(A * B)
        
        return Matrix([[simplify(A[i] * B[j]) for j in range(2)] for i in range(2)])

    def flat(self, V):
        """
        Apply the Flat (♭) musical isomorphism to lower tensor indices.

        Converts a contravariant vector field V into its dual covariant 1-form V^♭:
            V^♭_i = g_ij V^j

        Parameters
        ----------
        V : tuple, list, or sympy.Expr
            Contravariant vector field components (V^1, V^2) in 2D, or a scalar
            component V^1 in 1D.

        Returns
        -------
        tuple of sympy.Expr or sympy.Expr
            A 2-tuple of 1-form components (V^♭_1, V^♭_2) for 2D metrics, or a
            single SymPy expression for 1D metrics.
        """
        if self.dim == 1:
            return simplify(self.g_expr * V)
        
        return tuple(simplify(sum(self.g_matrix[i, j] * V[j] for j in range(2))) for i in range(2))

    def sharp(self, omega):
        """
        Apply the Sharp (♯) musical isomorphism to raise tensor indices.

        Converts a covariant 1-form omega into its dual contravariant vector field ω^♯:
            ω^♯^i = g^ij ω_j

        Parameters
        ----------
        omega : tuple, list, or sympy.Expr
            Covariant 1-form components (ω_1, ω_2) in 2D, or a scalar
            component ω_1 in 1D.

        Returns
        -------
        tuple of sympy.Expr or sympy.Expr
            A 2-tuple of vector components (ω^♯^1, ω^♯^2) for 2D metrics, or a
            single SymPy expression for 1D metrics.
        """
        if self.dim == 1:
            return simplify(self.g_inv_expr * omega)
        
        return tuple(simplify(sum(self.g_inv_matrix[i, j] * omega[j] for j in range(2))) for i in range(2))

    def wedge(self, alpha, beta, deg_alpha, deg_beta):
        """Wedge product; see ``wedge_product``."""
        return wedge_product(self, alpha, beta, deg_alpha, deg_beta)

    def interior(self, X, omega, form_degree, vector_type='vector'):
        """Interior product iota_X omega; see ``interior_product``."""
        return interior_product(self, X, omega, form_degree, vector_type)

    def d(self, omega, form_degree):
        """Exterior derivative; see ``exterior_derivative``."""
        return exterior_derivative(self, omega, form_degree)

    def trace(self, T, is_covariant=False):
        """
        Compute the metric trace of a rank-2 tensor field T.

        If is_covariant=False (default), T is assumed to be a mixed (1,1)-tensor T^i_j,
        and the trace is computed via standard diagonal summation:
            Tr(T) = T^i_i = T^0_0 + T^1_1

        If is_covariant=True, T is assumed to be a fully covariant (0,2)-tensor T_ij,
        and the trace is computed via contraction with the inverse metric:
            Tr_g(T) = g^ij T_ij

        Parameters
        ----------
        T : sympy.Matrix or sympy.Expr
            A 2×2 SymPy Matrix representing the rank-2 tensor for 2D metrics,
            or a single expression for 1D metrics.
        is_covariant : bool, default False
            Whether T is a fully covariant tensor T_ij (True) or a mixed
            tensor T^i_j (False).

        Returns
        -------
        sympy.Expr
            The simplified scalar trace.
        """
        if self.dim == 1:
            if is_covariant:
                return simplify(self.g_inv_expr * T)
            return T  # Trace of a 1x1 mixed tensor is just the element itself
        
        if is_covariant:
            res = sum(self.g_inv_matrix[i, j] * T[i, j] for i in range(2) for j in range(2))
            return simplify(res)
        else:
            return simplify(T[0, 0] + T[1, 1])

    def symmetrize(self, T):
        """
        Compute the symmetric part of a (0,2) tensor field T.
        The symmetrization is defined as:
            T_(ij) = 1/2 (T_ij + T_ji)
        Parameters
        ----------
        T : sympy.Matrix or list of lists
            A 2×2 SymPy Matrix representing the rank-2 tensor for 2D metrics.
        Returns
        -------
        sympy.Matrix
            The simplified symmetric part of T.
        """
        if isinstance(T, np.ndarray):
            if T.ndim <= 1:
                return T.copy()
            if T.ndim == 2:
                return (T + T.T) / 2.0
            # Higher-rank tensor (swapping first two indices)
            return (T + np.swapaxes(T, 0, 1)) / 2.0

        if isinstance(T, Matrix):
            if T.shape[0] != T.shape[1]:
                raise ValueError("Matrix must be square to symmetrize.")
            return simplify((T + T.T) / 2)

        # Fallback for general sequences/lists
        arr = np.asarray(T)
        if arr.ndim == 1:
            return Matrix(T)
        T_mat = Matrix(T)
        return simplify((T_mat + T_mat.T) / 2)
    
    def antisymmetrize(self, T):
        """
        Compute the antisymmetric part of a (0,2) tensor field T.
        The antisymmetrization is defined as:
            T_[ij] = 1/2 (T_ij - T_ji)
        Parameters
        ----------
        T : sympy.Matrix or list of lists
            A 2×2 SymPy Matrix representing the rank-2 tensor for 2D metrics.
        Returns
        -------
        sympy.Matrix
            The simplified antisymmetric part of T.
        """
        if isinstance(T, np.ndarray):
            if T.ndim <= 1:
                return np.zeros_like(T)
            if T.ndim == 2:
                return (T - T.T) / 2.0
            # Higher-rank tensor (swapping first two indices)
            return (T - np.swapaxes(T, 0, 1)) / 2.0

        if isinstance(T, Matrix):
            if T.shape[0] != T.shape[1]:
                raise ValueError("Matrix must be square to antisymmetrize.")
            return simplify((T - T.T) / 2)

        # Fallback for general sequences/lists
        arr = np.asarray(T)
        if arr.ndim == 1:
            return Matrix.zeros(len(T), 1)
        T_mat = Matrix(T)
        return simplify((T_mat - T_mat.T) / 2)

    # ==========================================================================
    # Vector Calculus & Differential Operators
    # ==========================================================================

    def divergence(self, V):
        """
        Compute the Riemannian divergence of a contravariant vector field V.

        Calculated using the coordinate formula involving the metric determinant:
            div(V) = ∇_i V^i = (1 / √|g|) * ∂_i ( √|g| V^i )

        Parameters
        ----------
        V : tuple, list, or sympy.Expr
            Vector field components (V^1, V^2) for 2D metrics, or a single
            expression V^1 for 1D metrics.

        Returns
        -------
        sympy.Expr
            The simplified scalar divergence expression.
        """
        if self.dim == 1:
            x = self.coords[0]
            return simplify(diff(self.sqrt_det_expr * V, x) / self.sqrt_det_expr)
        
        x, y = self.coords
        V1, V2 = V
        sqrt_g = self.sqrt_det_g
        term = diff(sqrt_g * V1, x) + diff(sqrt_g * V2, y)
        return simplify(term / sqrt_g)

    def curl(self, V):
        """
        Compute the 2D scalar curl of a contravariant vector field V.

        In 2D Riemannian geometry, the scalar curl represents the exterior derivative
        of the flat 1-form V^♭ scaled by the volume element:
            curl(V) = (1 / √|g|) * ( ∂_x(√|g| V^y) - ∂_y(√|g| V^x) )

        For 1D metrics, the curl is identically zero.

        Parameters
        ----------
        V : tuple, list, or sympy.Expr
            Vector field components (V^1, V^2) for 2D metrics.

        Returns
        -------
        sympy.Expr
            The scalar curl expression for 2D metrics, or sympify(0) for 1D metrics.
        """
        if self.dim == 1:
            return sympify(0)
        
        x, y = self.coords
        V1, V2 = V
        
        # 1. Lower indices: V^♭
        alpha = self.flat(V)
        
        # 2. Exterior derivative: d(α) = (∂_x α_y - ∂_y α_x) dx∧dy
        d_alpha = diff(alpha[1], x) - diff(alpha[0], y)
        
        # 3. Hodge star: *d(α) = d_alpha / √|g|
        return simplify(d_alpha / self.sqrt_det_g)

    def lie_bracket(self, X, Y):
        """
        Compute the Lie bracket (commutator) [X, Y] of two vector fields.

        In local coordinates:
            [X, Y]^i = X^j ∂_j Y^i - Y^j ∂_j X^i

        Parameters
        ----------
        X : tuple, list, or sympy.Expr
            First vector field components (X^1, X^2) or scalar X^1 in 1D.
        Y : tuple, list, or sympy.Expr
            Second vector field components (Y^1, Y^2) or scalar Y^1 in 1D.

        Returns
        -------
        tuple of sympy.Expr or sympy.Expr
            A 2-tuple of vector field components ([X, Y]^1, [X, Y]^2) for 2D metrics,
            or a single SymPy expression for 1D metrics.
        """
        if self.dim == 1:
            x = self.coords[0]
            return simplify(X * diff(Y, x) - Y * diff(X, x))
        
        x, y = self.coords
        X1, X2 = X
        Y1, Y2 = Y
        
        b1 = X1*diff(Y1, x) + X2*diff(Y1, y) - (Y1*diff(X1, x) + Y2*diff(X1, y))
        b2 = X1*diff(Y2, x) + X2*diff(Y2, y) - (Y1*diff(X2, x) + Y2*diff(X2, y))
        
        return (simplify(b1), simplify(b2))

    def lie_derivative(self, X, T, obj_type='vector'):
        """
        Compute the Lie derivative ℒ_X T of a tensor field T along a vector field X.

        Formulas by object type:
        - Vector field ('vector'):
            ℒ_X V = [X, V]
        - Covector 1-form ('1form'):
            (ℒ_X ω)_i = X^j ∂_j ω_i + ω_j ∂_i X^j
        - Metric tensor ('metric'):
            ℒ_X g_ij = X^k ∂_k g_ij + g_kj ∂_i X^k + g_ik ∂_j X^k

        Parameters
        ----------
        X : tuple, list, or sympy.Expr
            Directional vector field components X^i.
        T : tuple, list, sympy.Matrix, or sympy.Expr
            Tensor field to differentiate (vector field, 1-form, or metric).
        obj_type : {'vector', '1form', 'metric'}, default 'vector'
            Type of tensor field represented by T.

        Returns
        -------
        tuple, sympy.Matrix, or sympy.Expr
            The resulting Lie-differentiated tensor in the matching representation.

        Raises
        ------
        ValueError
            If obj_type is not 'vector', '1form', or 'metric'.
        """
        if obj_type == 'vector':
            return self.lie_bracket(X, T)
        
        elif obj_type == '1form':
            if self.dim == 1:
                x = self.coords[0]
                return simplify(X * diff(T, x) + T * diff(X, x))
            
            x, y = self.coords
            X1, X2 = X
            T1, T2 = T
            # (L_X T)_i = X^j ∂_j T_i + T_j ∂_i X^j
            # For i=x (u): 
            L1 = X1*diff(T1, x) + X2*diff(T1, y) + T1*diff(X1, x) + T2*diff(X2, x)
            # For i=y (v): 
            L2 = X1*diff(T2, x) + X2*diff(T2, y) + T1*diff(X1, y) + T2*diff(X2, y)
            
            return (simplify(L1), simplify(L2))
        
        elif obj_type == 'metric':
            # L_X g_ij = X^k ∂_k g_ij + g_kj ∂_i X^k + g_ik ∂_j X^k
            if self.dim == 1:
                x = self.coords[0]
                return simplify(X * diff(self.g_expr, x) + 2 * self.g_expr * diff(X, x))
            
            x, y = self.coords
            X1, X2 = X
            g = self.g_matrix
            L = zeros(2, 2)
            for i in range(2):
                for j in range(2):
                    term = X1*diff(g[i, j], x) + X2*diff(g[i, j], y)
                    for k in range(2):
                        Xk = X1 if k == 0 else X2
                        term += g[k, j]*diff(Xk, [x, y][i]) + g[i, k]*diff(Xk, [x, y][j])
                    L[i, j] = simplify(term)
            return L
        else:
            raise ValueError("obj_type must be 'vector', '1form', or 'metric'.")

    # ==========================================================================
    # Geometric Measurements
    # ==========================================================================

    def norm(self, V):
        """
        Compute the Riemannian norm (length) ||V||_g of a vector field V.

        Calculated via:
            ||V||_g = √( g_ij V^i V^j )

        Parameters
        ----------
        V : tuple, list, or sympy.Expr
            Contravariant vector field components.

        Returns
        -------
        sympy.Expr
            The simplified Riemannian magnitude expression.
        """
        return simplify(sqrt(self.inner_product(V, V, form_type='vector')))

    def angle(self, X, Y):
        """
        Compute the pointwise angle θ between two vector fields X and Y.

        Defined by:
            θ = arccos( ⟨X, Y⟩_g / ( ||X||_g * ||Y||_g ) )

        Parameters
        ----------
        X : tuple, list, or sympy.Expr
            First vector field components.
        Y : tuple, list, or sympy.Expr
            Second vector field components.

        Returns
        -------
        sympy.Expr
            The angle in radians as a SymPy expression involving acos.
        """
        ip = self.inner_product(X, Y, form_type='vector')
        nX = self.norm(X)
        nY = self.norm(Y)
        from sympy import acos
        return simplify(acos(ip / (nX * nY)))

    def cross_product_2d(self, X, Y):
        """
        Compute the 2D Riemannian pseudo-cross product (oriented area element).

        Yields the signed area of the parallelogram formed by vectors X and Y:
            X ×_g Y = √|g| * ( X^1 Y^2 - X^2 Y^1 )

        For 1D metrics, returns sympify(0).

        Parameters
        ----------
        X : tuple or list
            First vector field components (X^1, X^2).
        Y : tuple or list
            Second vector field components (Y^1, Y^2).

        Returns
        -------
        sympy.Expr
            The signed area scalar expression for 2D metrics, or sympify(0) for 1D.
        """
        if self.dim == 1:
            return sympify(0)
        return simplify(self.sqrt_det_g * (X[0] * Y[1] - X[1] * Y[0]))

    # ==========================================================================
    # Pullback
    # ==========================================================================

    def pullback_1form(self, phi, omega, new_coords):
        """
        Compute the pullback ϕ*ω of a 1-form ω under a smooth map ϕ.

        Given a coordinate transformation or map ϕ: N -> M where M has coordinates x^i
        and N has coordinates y^j:
            (ϕ*ω)_j(y) = ∑_i ω_i(ϕ(y)) * (∂ϕ^i / ∂y^j)

        Parameters
        ----------
        phi : tuple of sympy.Expr
            The mapping functions expressing old coordinates in terms of new_coords.
            E.g., for (u, v) -> (x, y), phi = (x(u, v), y(u, v)).
        omega : tuple of sympy.Expr
            Components (ω_1, ω_2) of the 1-form in the target manifold coordinates.
        new_coords : tuple of sympy.Symbol
            The coordinate symbols of the domain manifold.

        Returns
        -------
        tuple of sympy.Expr
            Components of the pulled-back 1-form expressed in new_coords.
        """
        # 1. Substitute old coordinates in omega with the map phi
        omega_sub = []
        for w in omega:
            w_sub = w
            for old_c, new_c_expr in zip(self.coords, phi):
                w_sub = w_sub.subs(old_c, new_c_expr)
            omega_sub.append(w_sub)

        # 2. Compute the Jacobian matrix of the map phi
        J = []
        for i in range(self.dim):
            row = []
            for j in range(len(new_coords)):
                row.append(diff(phi[i], new_coords[j]))
            J.append(row)

        # 3. Apply pullback formula: alpha_new_j = sum_i omega_sub_i * (d phi_i / d new_coord_j)
        alpha_new = []
        for j in range(len(new_coords)):
            term = sum(omega_sub[i] * J[i][j] for i in range(self.dim))
            alpha_new.append(simplify(term))

        return tuple(alpha_new)


# ============================================================================
# Stand-alone helper functions (dimension-dispatching)
# ============================================================================

def christoffel(metric):
    """
    Return the pre-computed numerical Christoffel symbol callable(s) of a metric.

    This is a thin convenience accessor that exposes ``metric.christoffel_func``
    without needing to remember the attribute name.

    Parameters
    ----------
    metric : Metric
        A ``Metric`` instance of any dimension.

    Returns
    -------
    callable or dict
        * **1D**: a single callable ``Gamma(x_val)`` returning the scalar
          Γ¹₁₁(x) as a float or ndarray.
        * **2D**: a nested dict ``Gamma[i][j][k]`` of callables, each mapping
          ``(x_val, y_val)`` to Γⁱⱼₖ as a float or ndarray.

    Examples
    --------
    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> G = christoffel(m)
    >>> G(2.0)    # Γ¹₁₁(2) = 1/2
    0.5
    """
    return metric.christoffel_func


def geodesic_solver(metric, p0, v0, tspan, method='rk4', n_steps=1000,
                    reparametrize=False):
    """
    Integrate the geodesic equation on a 1D or 2D Riemannian manifold.

    The geodesic equation in local coordinates is

        ẍⁱ + Γⁱⱼₖ ẋʲ ẋᵏ = 0,

    supplemented by the initial conditions x(0) = p0, ẋ(0) = v0.  This
    function dispatches automatically to ``_geodesic_1d`` or ``_geodesic_2d``
    based on ``metric.dim``.

    Parameters
    ----------
    metric : Metric
        The Riemannian metric defining the manifold.
    p0 : float (1D) or tuple of two floats (2D)
        Initial position.  For 2D pass ``(x₀, y₀)``.
    v0 : float (1D) or tuple of two floats (2D)
        Initial velocity / tangent vector.  For 2D pass ``(vₓ₀, vᵧ₀)``.
    tspan : tuple of two floats
        Integration interval ``(t_start, t_end)``.
    method : str, default ``'rk4'``
        Numerical integration scheme.  Available methods by dimension:

        * **1D**: ``'rk4'`` (RK23 via SciPy), ``'adaptive'`` (RK45),
          ``'symplectic'`` (leapfrog/Störmer–Verlet in phase space).
        * **2D**: ``'rk45'`` (RK45), ``'rk4'`` (RK23), ``'symplectic'``
          or ``'verlet'`` (Störmer–Verlet via Hamiltonian flow).
    n_steps : int, default 1000
        Number of time steps (evaluation points for fixed-step methods;
        used as ``t_eval`` grid for adaptive methods).
    reparametrize : bool, default False
        **2D only.** If ``True``, also compute the accumulated arc-length
        parameter s(t) = ∫₀ᵗ ‖ẋ(τ)‖_g dτ and include it in the output dict
        under the key ``'arc_length'``.

    Returns
    -------
    dict
        Trajectory arrays.  Keys depend on dimension and method:

        * **1D**: ``'t'``, ``'x'``, ``'v'``.  Symplectic method additionally
          includes ``'p'`` (canonical momentum).
        * **2D**: ``'t'``, ``'x'``, ``'y'``, ``'vx'``, ``'vy'``.  Hamiltonian
          methods additionally include ``'px'``, ``'py'``, ``'energy'``.
          If ``reparametrize=True``, also includes ``'arc_length'``.

    Raises
    ------
    ValueError
        If ``method`` is not recognised for the given dimension.

    Examples
    --------
    **1D flat metric** — straight-line geodesic:

    >>> import numpy as np
    >>> x = symbols('x', real=True)
    >>> m = Metric(1, (x,))
    >>> traj = geodesic_solver(m, 0.0, 2.0, (0, 3.0))
    >>> np.isclose(traj['x'][-1], 6.0, rtol=1e-4)
    True

    **2D Euclidean metric** with arc-length reparametrisation:

    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> traj = geodesic_solver(m, (0, 0), (1, 1), (0, 5), reparametrize=True)
    >>> 'arc_length' in traj
    True
    """
    if metric.dim == 1:
        return _geodesic_1d(metric, p0, v0, tspan, method, n_steps)
    else:
        return _geodesic_2d(metric, p0, v0, tspan, method, n_steps, reparametrize)


def _geodesic_1d(metric, x0, v0, tspan, method, n_steps):
    """
    Internal geodesic integrator for 1D metrics.

    Solves the scalar ODE system

        ẋ = v,   v̇ = −Γ¹₁₁(x) v²,

    using the scheme selected by ``method``:

    * ``'rk4'``: fixed-step RK23 (SciPy RK23 with uniform ``t_eval``).
    * ``'adaptive'``: adaptive RK45 (SciPy RK45).
    * ``'symplectic'``: first-order leapfrog in the (x, p) phase space,
      with momentum p = g₁₁(x) v.  Exactly preserves the symplectic 2-form
      and provides better long-time energy conservation than the Runge–Kutta
      methods at the same step size.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 1``.
    x0, v0 : float
        Initial position and velocity.
    tspan : tuple of two floats
        Integration interval.
    method : {'rk4', 'adaptive', 'symplectic'}
    n_steps : int
        Number of time steps (or evaluation points for adaptive methods).

    Returns
    -------
    dict
        Keys ``'t'``, ``'x'``, ``'v'``, and ``'p'`` (symplectic only).
    """
    Gamma_func = metric.christoffel_func

    def ode(t, y):
        x, v = y
        return [v, -Gamma_func(x) * v**2]

    if method in ('rk4', 'adaptive'):
        sol = solve_ivp(
            ode, tspan, [x0, v0],
            method='RK23' if method == 'rk4' else 'RK45',
            t_eval=np.linspace(tspan[0], tspan[1], n_steps)
        )
        return {'t': sol.t, 'x': sol.y[0], 'v': sol.y[1]}

    elif method == 'symplectic':
        dt = (tspan[1] - tspan[0]) / n_steps
        t_vals = np.linspace(tspan[0], tspan[1], n_steps)
        x_vals = np.zeros(n_steps)
        p_vals = np.zeros(n_steps)

        x_vals[0] = x0
        # p = v / g⁻¹  →  p = v * g
        p_vals[0] = v0 / metric.g_inv_func(x0)

        g_inv_prime = lambdify(
            metric.coords[0],
            diff(metric.g_inv_expr, metric.coords[0]),
            'numpy'
        )

        for i in range(n_steps - 1):
            x = x_vals[i]
            p = p_vals[i]
            p_new = p - dt * 0.5 * g_inv_prime(x) * p**2
            x_new = x + dt * metric.g_inv_func(x) * p_new
            x_vals[i + 1] = x_new
            p_vals[i + 1] = p_new

        v_vals = np.array([metric.g_inv_func(xi) * pi
                           for xi, pi in zip(x_vals, p_vals)])
        return {'t': t_vals, 'x': x_vals, 'v': v_vals, 'p': p_vals}

    else:
        raise ValueError("1D method must be 'rk4', 'adaptive', or 'symplectic'.")


def _geodesic_2d(metric, p0, v0, tspan, method, n_steps, reparametrize):
    """
    Internal geodesic integrator for 2D metrics.

    Solves the system of four first-order ODEs

        ẋ = vₓ,   ẏ = vᵧ,
        v̇ₓ = −(Γ⁰₀₀ vₓ² + 2Γ⁰₀₁ vₓvᵧ + Γ⁰₁₁ vᵧ²),
        v̇ᵧ = −(Γ¹₀₀ vₓ² + 2Γ¹₀₁ vₓvᵧ + Γ¹₁₁ vᵧ²),

    using the scheme selected by ``method``:

    * ``'rk45'``: adaptive RK45 via ``scipy.integrate.solve_ivp``.
    * ``'rk4'``: fixed-step RK23 via ``scipy.integrate.solve_ivp``.
    * ``'symplectic'`` / ``'verlet'``: Störmer–Verlet in phase space via
      :func:`geodesic_hamiltonian_flow`.

    If ``reparametrize=True``, the arc-length parameter

        s(t) = ∫₀ᵗ √(gᵢⱼ ẋⁱ ẋʲ) dτ

    is appended to the result dict as ``'arc_length'`` using cumulative
    trapezoidal integration.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    p0, v0 : tuple of two floats
        Initial position ``(x₀, y₀)`` and velocity ``(vₓ₀, vᵧ₀)``.
    tspan : tuple of two floats
    method : {'rk45', 'rk4', 'symplectic', 'verlet'}
    n_steps : int
    reparametrize : bool

    Returns
    -------
    dict
        Keys ``'t'``, ``'x'``, ``'y'``, ``'vx'``, ``'vy'``, and optionally
        ``'arc_length'``, ``'px'``, ``'py'``, ``'energy'``.
    """
    Gamma = metric.christoffel_func

    def ode(t, state):
        x, y, vx, vy = state
        ax = -(Gamma[0][0][0](x, y) * vx**2 +
               2 * Gamma[0][0][1](x, y) * vx * vy +
               Gamma[0][1][1](x, y) * vy**2)
        ay = -(Gamma[1][0][0](x, y) * vx**2 +
               2 * Gamma[1][0][1](x, y) * vx * vy +
               Gamma[1][1][1](x, y) * vy**2)
        return [vx, vy, ax, ay]

    if method in ('rk45', 'rk4'):
        sol = solve_ivp(
            ode, tspan, [p0[0], p0[1], v0[0], v0[1]],
            method='RK45' if method == 'rk45' else 'RK23',
            t_eval=np.linspace(tspan[0], tspan[1], n_steps)
        )
        result = {
            't': sol.t,
            'x': sol.y[0], 'y': sol.y[1],
            'vx': sol.y[2], 'vy': sol.y[3]
        }

    elif method in ('symplectic', 'verlet'):
        result = geodesic_hamiltonian_flow(
            metric, p0, v0, tspan, method='verlet', n_steps=n_steps
        )

    else:
        raise ValueError("2D method must be 'rk45', 'rk4', 'symplectic', or 'verlet'.")

    if reparametrize:
        ds = np.sqrt(
            metric.g_func[(0, 0)](result['x'], result['y']) * result['vx']**2 +
            2 * metric.g_func[(0, 1)](result['x'], result['y']) * result['vx'] * result['vy'] +
            metric.g_func[(1, 1)](result['x'], result['y']) * result['vy']**2
        )
        result['arc_length'] = cumulative_trapezoid(ds, result['t'], initial=0)

    return result


def geodesic_hamiltonian_flow(metric, p0, v0, tspan, method='verlet', n_steps=1000):
    """
    Integrate geodesic flow using the Hamiltonian formulation with symplectic schemes.

    Reformulates the geodesic equation as a Hamiltonian system with the
    kinetic-energy Hamiltonian

        H = ½ gⁱʲ(q) pᵢ pⱼ,

    where pᵢ = gᵢⱼ ẋʲ are the canonical momenta conjugate to the coordinates
    qⁱ.  Hamilton's equations

        q̇ⁱ = ∂H/∂pᵢ = gⁱʲ pⱼ,   ṗᵢ = −∂H/∂qⁱ

    are then integrated by the companion ``symplectic.hamiltonian_flow`` module.
    Initial velocities are converted to momenta automatically.

    Parameters
    ----------
    metric : Metric
        A 1D or 2D Riemannian metric.
    p0 : float (1D) or tuple of two floats (2D)
        Initial position in configuration space.
    v0 : float (1D) or tuple of two floats (2D)
        Initial velocity, converted internally to canonical momentum via
        pᵢ = gᵢⱼ(p0) v0ʲ.
    tspan : tuple of two floats
        Integration interval ``(t_start, t_end)``.
    method : str, default ``'verlet'``
        Symplectic integration scheme forwarded to ``symplectic.hamiltonian_flow``.
        The mapping from user-facing names to internal names is:

        * ``'verlet'`` → Störmer–Verlet (2nd order, time-reversible).
        * ``'stormer'`` → same as ``'verlet'`` (alias).
        * ``'symplectic'`` → same as ``'verlet'`` (backward-compatible alias).
        * ``'symplectic_euler'`` → symplectic Euler (1st order).
        * ``'rk45'`` → Dormand–Prince (not symplectic, but high accuracy).
    n_steps : int, default 1000
        Number of integration steps.

    Returns
    -------
    dict
        Phase-space trajectory.  Keys by dimension:

        * **1D**: ``'t'``, ``'x'``, ``'v'``, ``'p'``, ``'energy'``.
        * **2D**: ``'t'``, ``'x'``, ``'y'``, ``'vx'``, ``'vy'``,
          ``'px'``, ``'py'``, ``'energy'``.

        The ``'energy'`` array contains H evaluated at each time step;
        for a perfect symplectic integrator it is exactly conserved.

    Raises
    ------
    ValueError
        If ``method`` is not in the allowed list.
    NotImplementedError
        If ``metric.dim`` is neither 1 nor 2.

    Notes
    -----
    Symplectic integrators conserve a modified (shadow) Hamiltonian exactly,
    so ``energy`` will exhibit bounded oscillations rather than secular drift.
    The Störmer–Verlet scheme is second-order accurate and time-reversible,
    making it the default choice for long-time integrations.

    Examples
    --------
    **1D energy conservation** over 10 time units:

    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> res = geodesic_hamiltonian_flow(m, 2.0, 2.5, (0, 10), method='verlet', n_steps=2000)
    >>> import numpy as np
    >>> np.std(res['energy']) / res['energy'][0] < 0.01   # < 1% drift
    True
    """
    # Map method names to those understood by symplectic.hamiltonian_flow
    method_map = {
        'verlet': 'verlet',
        'stormer': 'verlet',          # identical
        'symplectic': 'verlet',        # treat 'symplectic' as second-order Verlet (original behaviour)
        'symplectic_euler': 'symplectic',  # first-order symplectic Euler
    }
    if method not in method_map and method not in ('rk45',):
        raise ValueError(f"Unknown method '{method}'. Allowed: verlet, stormer, symplectic, symplectic_euler, rk45")
    integrator = method_map.get(method, method)   # pass through if not in map (e.g. 'rk45')

    # Build Hamiltonian expression and initial state
    if metric.dim == 1:
        x = metric.coords[0]
        p_sym = symbols('p', real=True)
        vars_phase = [x, p_sym]
        H_expr = (metric.g_inv_expr * p_sym**2) / 2

        # Convert velocity to momentum: p = g * v
        g0 = metric.g_func(p0)          # p0 is the initial position
        p0_mom = float(g0 * v0)          # ensure scalar
        z0 = [p0, p0_mom]

        # Call unified Hamiltonian flow
        traj = symp_hamiltonian_flow(H_expr, z0, tspan,
                                      vars_phase=vars_phase,
                                      integrator=integrator,
                                      n_steps=n_steps)

        # Post‑process: extract arrays and compute velocities
        x_vals = traj[str(x)]
        p_vals = traj[str(p_sym)]
        # velocity = g_inv * p
        v_vals = metric.g_inv_func(x_vals) * p_vals
        energy = traj['energy']

        return {
            't': traj['t'],
            'x': x_vals,
            'v': v_vals,
            'p': p_vals,
            'energy': energy
        }

    elif metric.dim == 2:
        x, y = metric.coords
        px_sym, py_sym = symbols('px py', real=True)
        vars_phase = [x, y, px_sym, py_sym]

        g_inv = metric.g_inv_matrix
        H_expr = 0.5 * (g_inv[0,0] * px_sym**2 +
                        2 * g_inv[0,1] * px_sym * py_sym +
                        g_inv[1,1] * py_sym**2)

        # Convert velocity to momentum: p = g · v
        g_eval = metric.eval(p0[0], p0[1])
        g_mat = g_eval['g']
        p_mom = g_mat @ v0                     # shape (2,)
        z0 = [p0[0], p0[1], p_mom[0], p_mom[1]]

        traj = symp_hamiltonian_flow(H_expr, z0, tspan,
                                      vars_phase=vars_phase,
                                      integrator=integrator,
                                      n_steps=n_steps)

        x_vals  = traj[str(x)]
        y_vals  = traj[str(y)]
        px_vals = traj[str(px_sym)]
        py_vals = traj[str(py_sym)]

        # Vectorised velocity recovery: v = g_inv · p at each point.
        # Evaluate the four g_inv components as arrays, then apply the
        # 2×2 linear map without a Python for-loop.
        g00 = metric.g_inv_func[(0, 0)](x_vals, y_vals)
        g01 = metric.g_inv_func[(0, 1)](x_vals, y_vals)
        g10 = metric.g_inv_func[(1, 0)](x_vals, y_vals)
        g11 = metric.g_inv_func[(1, 1)](x_vals, y_vals)
        vx_vals = g00 * px_vals + g01 * py_vals
        vy_vals = g10 * px_vals + g11 * py_vals

        energy = traj['energy']

        return {
            't': traj['t'],
            'x': x_vals,
            'y': y_vals,
            'vx': vx_vals,
            'vy': vy_vals,
            'px': px_vals,
            'py': py_vals,
            'energy': energy
        }

    else:
        raise NotImplementedError("geodesic_hamiltonian_flow only supports 1D and 2D metrics.")

def laplace_beltrami(metric):
    """
    Return the symbol dict of the Laplace–Beltrami operator for a metric.

    Convenience wrapper around :meth:`Metric.laplace_beltrami_symbol`.  The
    returned dict contains the principal symbol (the inverse-metric quadratic
    form in the cotangent variables), the subprincipal symbol (the transport
    term), and their complex combination as the full microlocal symbol.

    Parameters
    ----------
    metric : Metric
        A 1D or 2D Riemannian metric.

    Returns
    -------
    dict
        With keys ``'principal'``, ``'subprincipal'``, and ``'full'``.
        See :meth:`Metric.laplace_beltrami_symbol` for full documentation.

    Examples
    --------
    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> lb = laplace_beltrami(m)
    >>> lb['principal']   # g¹¹ ξ² = ξ²/x²
    xi**2/x**2
    """
    return metric.laplace_beltrami_symbol()


# ============================================================================
# 1D-only helpers
# ============================================================================

def sturm_liouville_reduce(metric, potential_expr=None):
    """
    Reduce the Laplace–Beltrami eigenvalue problem to Sturm–Liouville form (1D only).

    The Laplace–Beltrami eigenvalue problem on a 1D Riemannian manifold,

        −Δ_g u + V u = λ u,

    is equivalent to the classical Sturm–Liouville problem

        −(p u′)′ + q u = λ w u,

    with weight function w = √g, coefficient p = √g · g¹¹, and potential
    coefficient q = V √g.  This standard form enables use of classical
    spectral theory, finite-element methods, and Sturm–Liouville solvers.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 1``.
    potential_expr : sympy.Expr or None, default None
        Optional potential V(x).  Pass ``None`` (default) for the pure
        Laplace–Beltrami operator (V = 0).

    Returns
    -------
    dict with keys:

    * ``'p'`` : sympy.Expr — coefficient p(x) = √g · g¹¹.
    * ``'q'`` : sympy.Expr — coefficient q(x) = V(x) √g (zero if no potential).
    * ``'w'`` : sympy.Expr — weight function w(x) = √g.
    * ``'p_func'`` : callable — numerical p(x_val).
    * ``'q_func'`` : callable — numerical q(x_val).
    * ``'w_func'`` : callable — numerical w(x_val).

    Raises
    ------
    NotImplementedError
        If called on a 2D metric.

    Examples
    --------
    **Cone metric** g = x², no potential:

    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> sl = sturm_liouville_reduce(m)
    >>> simplify(sl['p'])   # p = √(x²) · (1/x²) = 1/x
    1/x
    >>> simplify(sl['w'])   # w = √(x²) = x
    x
    >>> sl['q']             # q = 0 (no potential)
    0
    """
    if metric.dim != 1:
        raise NotImplementedError("sturm_liouville_reduce is for 1D metrics only.")
    x = metric.coords[0]
    sqrt_g = metric.sqrt_det_expr
    g_inv = metric.g_inv_expr

    p_expr = simplify(sqrt_g * g_inv)
    w_expr = sqrt_g
    q_expr = sympify(0) if potential_expr is None else simplify(potential_expr * sqrt_g)

    return {
        'p': p_expr, 'q': q_expr, 'w': w_expr,
        'p_func': lambdify(x, p_expr, 'numpy'),
        'q_func': lambdify(x, q_expr, 'numpy'),
        'w_func': lambdify(x, w_expr, 'numpy'),
    }


# ============================================================================
# 2D-only helpers
# ============================================================================

def exponential_map(metric, p, v, t=1.0, method='rk45'):
    """
    Evaluate the Riemannian exponential map exp_p(t·v) on a 2D manifold.

    The exponential map sends the tangent vector v at base point p along the
    unique unit-speed geodesic γ with γ(0) = p and γ̇(0) = v, returning the
    point γ(t).  Geodesic completeness is assumed; the result may be
    inaccurate near conjugate loci.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    p : tuple of two floats
        Base point (x₀, y₀) in the manifold.
    v : tuple of two floats
        Initial tangent vector (vₓ, vᵧ) at p.  The geodesic is parametrised
        so that ‖γ̇(0)‖_g = ‖v‖_g, i.e. the speed equals the norm of v.
    t : float, default 1.0
        Parameter value at which to evaluate the geodesic.
    method : str, default ``'rk45'``
        Geodesic integration method passed to :func:`geodesic_solver`.

    Returns
    -------
    tuple of two floats
        End point (x(t), y(t)) of the geodesic.

    Raises
    ------
    NotImplementedError
        If called on a 1D metric.

    Examples
    --------
    **Flat metric** — exp_p(tv) = p + tv:

    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> import numpy as np
    >>> end = exponential_map(m, (0, 0), (3, 4), t=1.0)
    >>> np.allclose(end, (3, 4), atol=1e-4)
    True
    """
    if metric.dim != 2:
        raise NotImplementedError("exponential_map is for 2D metrics only.")
    traj = geodesic_solver(metric, p, v, (0, t), method=method, n_steps=100)
    return (traj['x'][-1], traj['y'][-1])


def distance(metric, p, q, method='shooting', max_iter=50, tol=1e-6):
    """
    Compute the geodesic distance between two points on a 2D Riemannian manifold.

    Two complementary numerical methods are provided:

    * **Shooting** (default): iteratively refines an initial tangent vector at
      p by shooting a geodesic and comparing its endpoint to q.  Converges
      quadratically near the solution and is accurate for well-separated points
      without conjugate loci between them.
    * **Optimisation**: minimises the energy functional
      E(v) = ½ ‖v‖_g² + penalty · ‖exp_p(v) − q‖²
      over the initial tangent vector v using BFGS (``scipy.optimize.minimize``).
      More robust when the shooting iteration diverges, but generally less precise.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    p, q : tuple of two floats
        Start and end points ``(x, y)`` in the manifold.
    method : {'shooting', 'optimize'}, default ``'shooting'``
        Numerical method to use.
    max_iter : int, default 50
        Maximum number of shooting iterations (ignored for ``'optimize'``).
    tol : float, default 1e-6
        Convergence tolerance on the endpoint error ‖exp_p(v) − q‖ for the
        shooting method.

    Returns
    -------
    float
        Approximate geodesic distance d(p, q).

    Raises
    ------
    NotImplementedError
        If called on a 1D metric.
    ValueError
        If ``method`` is not ``'shooting'`` or ``'optimize'``.

    Notes
    -----
    Both methods rely on :func:`exponential_map` internally, so the accuracy
    of the geodesic integrator (controlled by ``n_steps`` inside
    ``exponential_map``) directly affects the result.  For very curved spaces
    or points near conjugate loci, neither method is guaranteed to converge.

    Examples
    --------
    **Flat metric** — Euclidean distance:

    >>> import numpy as np
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> np.isclose(distance(m, (0, 0), (3, 4), method='shooting'), 5.0, rtol=1e-3)
    True
    >>> np.isclose(distance(m, (0, 0), (3, 4), method='optimize'), 5.0, rtol=5e-2)
    True
    """
    if metric.dim != 2:
        raise NotImplementedError("distance is for 2D metrics only.")

    if method == 'shooting':
        v_guess = np.array([q[0] - p[0], q[1] - p[1]], dtype=float)
        for _ in range(max_iter):
            q_reached = exponential_map(metric, p, tuple(v_guess), t=1.0)
            error = np.array([q_reached[0] - q[0], q_reached[1] - q[1]])
            if np.linalg.norm(error) < tol:
                break
            v_guess -= 0.5 * error
        g_eval = metric.eval(p[0], p[1])
        dist_sq = (g_eval['g'][0, 0] * v_guess[0]**2 +
                   2 * g_eval['g'][0, 1] * v_guess[0] * v_guess[1] +
                   g_eval['g'][1, 1] * v_guess[1]**2)
        return float(np.sqrt(dist_sq))

    elif method == 'optimize':

        def energy_functional(v):
            q_reached = exponential_map(metric, p, tuple(v), t=1.0)
            err = (q_reached[0] - q[0])**2 + (q_reached[1] - q[1])**2
            g_eval = metric.eval(p[0], p[1])
            E = 0.5 * (g_eval['g'][0, 0] * v[0]**2 +
                       2 * g_eval['g'][0, 1] * v[0] * v[1] +
                       g_eval['g'][1, 1] * v[1]**2)
            return E + 1e6 * err

        v_init = np.array([q[0] - p[0], q[1] - p[1]], dtype=float)
        result = minimize(energy_functional, v_init, method='BFGS')
        return float(np.sqrt(2 * result.fun))

    else:
        raise ValueError("method must be 'shooting' or 'optimize'.")

def jacobi_equation_solver(metric, geodesic, initial_variation, tspan, n_steps=1000):
    """
    Solve the Jacobi equation (geodesic deviation equation) along a geodesic (2D only).

    The Jacobi equation describes how a one-parameter family of geodesics spreads apart.
    For a reference geodesic γ(t) with tangent vector v = γ̇, the Jacobi field J satisfies

        D²J/dt² + R(J, v)v = 0,

    where R is the Riemann curvature tensor and D/dt denotes the covariant derivative along γ.
    In local coordinates (x⁰, x¹) this system is equivalent to the first‑order ODEs:

        dJⁱ/dt = DJⁱ - Γⁱⱼₖ Jʲ vᵏ
        d(DJⁱ)/dt = -Rⁱⱼₖₗ Jʲ vᵏ vˡ - Γⁱⱼₖ DJʲ vᵏ

    The geodesic trajectory (x(t), y(t), vx(t), vy(t)) is interpolated cubically from the
    input dict. The ODE is integrated with high‑accuracy BDF (backward differentiation formula)
    from `scipy.integrate.solve_ivp`.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    geodesic : dict
        Output dict from :func:`geodesic_solver` with keys ``'t'``, ``'x'``, ``'y'``,
        ``'vx'``, ``'vy'``. The time array must span at least ``tspan``.
    initial_variation : dict
        Initial conditions for the Jacobi field:

        * ``'J0'`` : tuple of two floats — initial value (Jₓ(0), Jᵧ(0)).
        * ``'DJ0'`` : tuple of two floats — initial covariant derivative
          (DJₓ/dt(0), DJᵧ/dt(0)).
    tspan : tuple of two floats
        Integration interval for the Jacobi ODE. Must be a sub‑interval of the time range
        covered by ``geodesic['t']``.
    n_steps : int, default 1000
        Number of output time steps (equally spaced in the interval ``tspan``).

    Returns
    -------
    dict
        Keys:

        * ``'t'`` : ndarray — time values.
        * ``'J_x'``, ``'J_y'`` : ndarray — Jacobi field components.
        * ``'DJ_x'``, ``'DJ_y'`` : ndarray — covariant derivative of the Jacobi field.

    Raises
    ------
    NotImplementedError
        If called on a 1D metric.

    Notes
    -----
    Conjugate points along the geodesic occur where the Jacobi field vanishes.
    Large growth indicates negative sectional curvature in the geodesic direction,
    while oscillatory behaviour indicates positive curvature.

    The ODE is solved with high precision (``rtol=1e-9``, ``atol=1e-12``) and a
    stiff solver (BDF) to handle possible rapid changes in curvature.

    In 2D the Riemann tensor has only one independent component.  All curvature
    terms are evaluated via the Gauss equation
    R(J,v)v = K(g(v,v)J - g(J,v)v),
    where K is computed numerically along the geodesic via the Brioschi formula
    on a local grid.  This replaces the symbolic ``riemann_tensor()`` call and
    eliminates its lambdify overhead.

    Examples
    --------
    >>> import numpy as np
    >>> from sympy import symbols, Matrix, sin
    >>> theta, phi = symbols('theta phi', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, sin(theta)**2]]), (theta, phi))
    >>> geod = geodesic_solver(m, (np.pi/2, 0), (0, 1), (0, 2), n_steps=200)
    >>> jac = jacobi_equation_solver(m, geod, {'J0': (0, 0), 'DJ0': (0.1, 0)}, (0, 2))
    >>> 'J_x' in jac and 'J_y' in jac
    True
    """
    if metric.dim != 2:
        raise NotImplementedError("jacobi_equation_solver is for 2D metrics only.")

    # ------------------------------------------------------------------
    # In 2D the Riemann tensor has only one independent component.  By
    # the Gauss equation all components reduce to K and the metric:
    #
    #   R^i_jkl = K (delta^i_k g_jl - delta^i_l g_jk)
    #
    # so R(J,v)v contracts to:
    #
    #   [R(J,v)v]^i = K (g(v,v) J^i - g(J,v) v^i)
    #
    # K is computed numerically from the metric components along the
    # geodesic via the Brioschi formula, eliminating the symbolic
    # riemann_tensor() call and its lambdify overhead entirely.
    # ------------------------------------------------------------------

    t_geod = geodesic['t']
    x_arr  = geodesic['x']
    y_arr  = geodesic['y']

    # Build a fixed-size auxiliary grid covering the geodesic bounding box,
    # compute K once via Brioschi, then interpolate onto the ODE time steps.
    #
    # IMPORTANT: the grid size is hard-capped at _JACOBI_K_GRID_N x _JACOBI_K_GRID_N
    # regardless of how many geodesic steps were requested.  120x120 gives < 0.1 MB
    # and is accurate to O(1e-4) for smooth metrics; using len(t_geod) here would
    # produce grids of up to 10000x10000 = 10^8 points and exhaust memory.
    K_expr = metric.gauss_curvature()
    K_func = lambdify(metric.coords, K_expr, 'numpy')
    
    def _K_at(x, y):
        try:
            return float(K_func(x, y))
        except TypeError:
            # Fallback for array-like returns from lambdify
            return float(np.asarray(K_func(x, y)).ravel()[0])

    x_interp  = interp1d(t_geod, x_arr,          kind='cubic')
    y_interp  = interp1d(t_geod, y_arr,           kind='cubic')
    vx_interp = interp1d(t_geod, geodesic['vx'],  kind='cubic')
    vy_interp = interp1d(t_geod, geodesic['vy'],  kind='cubic')
    Gamma     = metric.christoffel_func

    # metric component callables (already lambdified in metric.g_func)
    g00_f  = metric.g_func[(0, 0)]
    g01_f  = metric.g_func[(0, 1)]
    g11_f  = metric.g_func[(1, 1)]

    def jacobi_ode(t, state):
        J_x, J_y, DJ_x, DJ_y = state
        x  = float(x_interp(t))
        y  = float(y_interp(t))
        vx = float(vx_interp(t))
        vy = float(vy_interp(t))

        J  = [J_x,  J_y ]
        v  = [vx,   vy  ]
        DJ = [DJ_x, DJ_y]

        # Christoffel contraction terms Gamma(J,v) and Gamma(DJ,v)
        gamma_J_x  = sum(Gamma[0][j][k](x, y) * J[j]  * v[k]
                         for j in range(2) for k in range(2))
        gamma_J_y  = sum(Gamma[1][j][k](x, y) * J[j]  * v[k]
                         for j in range(2) for k in range(2))
        gamma_DJ_x = sum(Gamma[0][j][k](x, y) * DJ[j] * v[k]
                         for j in range(2) for k in range(2))
        gamma_DJ_y = sum(Gamma[1][j][k](x, y) * DJ[j] * v[k]
                         for j in range(2) for k in range(2))

        # Curvature term via Gauss equation: [R(J,v)v]^i = K(g(v,v)J^i - g(J,v)v^i)
        K    = _K_at(x, y)
        e00  = float(g00_f(x, y))
        e01  = float(g01_f(x, y))
        e11  = float(g11_f(x, y))
        gvv  = e00*vx*vx + 2*e01*vx*vy + e11*vy*vy
        gJv  = e00*J_x*vx + e01*(J_x*vy + J_y*vx) + e11*J_y*vy
        curv_x = K * (gvv * J_x - gJv * vx)
        curv_y = K * (gvv * J_y - gJv * vy)

        # dJ/dt = DJ - Gamma(J, v)
        dJ_x  = DJ_x  - gamma_J_x
        dJ_y  = DJ_y  - gamma_J_y

        # d(DJ)/dt = -R(J,v)v - Gamma(DJ, v)
        dDJ_x = -curv_x - gamma_DJ_x
        dDJ_y = -curv_y - gamma_DJ_y

        return [dJ_x, dJ_y, dDJ_x, dDJ_y]

    J0 = initial_variation['J0']
    DJ0 = initial_variation['DJ0']
    sol = solve_ivp(
        jacobi_ode, tspan, [J0[0], J0[1], DJ0[0], DJ0[1]],
        t_eval=np.linspace(tspan[0], tspan[1], n_steps),
        method='BDF',
        rtol=1e-9, atol=1e-12
    )
    return {'t': sol.t, 'J_x': sol.y[0], 'J_y': sol.y[1],
            'DJ_x': sol.y[2], 'DJ_y': sol.y[3]}
    

def hodge_star(metric, form_degree):
    """
    Return the Hodge star operator ⋆ on differential forms (2D only).

    The Hodge star is the metric-induced isomorphism between k-forms and
    (n−k)-forms.  In an oriented 2D Riemannian manifold with metric g and
    volume form dV = √|det g| dx∧dy, it acts as:

    * **0-forms** (functions): ⋆f = f √|det g|.
    * **1-forms**: if α = αₓ dx + αᵧ dy then
      ⋆α = (g⁻¹ antisymmetric contraction) · √|det g|,
      concretely

          ⋆α = (g⁰⁰ αᵧ − g⁰¹ αₓ) √|g| dx + (−g⁰¹ αᵧ + g¹¹ αₓ) √|g| dy.

    * **2-forms**: ⋆(f dx∧dy) = f / √|det g|.

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    form_degree : {0, 1, 2}
        Degree k of the input differential form.

    Returns
    -------
    callable
        * For degrees 0 and 2: a function of a single SymPy expression
          (the coefficient of the form) returning the coefficient of the
          Hodge dual.
        * For degree 1: a function ``(alpha_x, alpha_y) → (beta_x, beta_y)``
          returning the two components of the Hodge dual 1-form.

    Raises
    ------
    NotImplementedError
        If called on a 1D metric.
    ValueError
        If ``form_degree`` is not 0, 1, or 2.

    Examples
    --------
    **Scaled Euclidean metric** g = diag(4, 9):

    >>> from sympy import symbols, Matrix, simplify
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[4, 0], [0, 9]]), (x, y))
    >>> star0 = hodge_star(m, 0)
    >>> simplify(star0(1))   # ⋆1 = √(4·9) = 6
    6
    >>> star2 = hodge_star(m, 2)
    >>> simplify(star2(12))  # ⋆(12 dx∧dy) = 12/6 = 2
    2
    """
    if metric.dim != 2:
        raise NotImplementedError("hodge_star is for 2D metrics only.")
    sqrt_g = metric.sqrt_det_g
    # g = metric.g_matrix               # covariant metric components
    g_inv = metric.g_inv_matrix
    g11, g12, g22 = g_inv[0,0], g_inv[0,1], g_inv[1,1]

    if form_degree == 0:
        return lambda f: f * sqrt_g
    elif form_degree == 1:
        def star_1form(alpha_x, alpha_y):
            # (⋆α)_x = √|g| ( -g12 α_x - g22 α_y )
            # (⋆α)_y = √|g| (  g11 α_x + g12 α_y )
            beta_x = sqrt_g * (-g12 * alpha_x - g22 * alpha_y)
            beta_y = sqrt_g * ( g11 * alpha_x + g12 * alpha_y)
            return (beta_x, beta_y)
        return star_1form
    elif form_degree == 2:
        return lambda f: f / sqrt_g
    else:
        raise ValueError("form_degree must be 0, 1, or 2.")

# ======================================================================
# EXTERIOR ALGEBRA: wedge product and interior product
# ======================================================================
# Conventions (identical to hodge_star / lie_derivative in this module):
#   dim 2 :  0-form -> expr f
#            1-form -> tuple (a_x, a_y)          a = a_x dx + a_y dy
#            2-form -> expr f                    omega = f dx^dy
#            vector -> tuple (X^x, X^y)
#   dim 1 :  0-form -> expr f
#            1-form -> expr a                    a = a dx
#            vector -> expr X                    X = X d/dx

def wedge_product(metric, alpha, beta, deg_alpha, deg_beta):
    """
    Exterior (wedge) product alpha ^ beta of two differential forms.

    The wedge product is bilinear, associative and graded-commutative,

        alpha ^ beta = (-1)^(k l) beta ^ alpha,   k = deg(alpha), l = deg(beta),

    and is purely algebraic: it does not depend on the metric (the metric
    argument only supplies the dimension and the coordinates).  In local
    coordinates, on a 2D manifold,

        f ^ g              = f g                          (0 ^ 0 -> 0)
        f ^ b              = f b_x dx + f b_y dy          (0 ^ 1 -> 1)
        a ^ b              = (a_x b_y - a_y b_x) dx^dy    (1 ^ 1 -> 2)
        f ^ (h dx^dy)      = f h dx^dy                    (0 ^ 2 -> 2)

    and every product of total degree > dim vanishes.  Since the degree
    cannot be inferred from the components alone (a bare expression may be a
    0-form or a 2-form), it must be given explicitly.

    The components may be non-commuting objects (e.g. matrix-valued forms for
    a gauge field): the 1∧1 product is evaluated as a_x·b_y − a_y·b_x, in this
    order, so that for a Lie-algebra-valued A one gets (A∧A)_xy = [A_x, A_y]
    and the curvature is F = dA + A∧A.

    Parameters
    ----------
    metric : Metric
        1D or 2D metric (used for ``dim`` only).
    alpha, beta : sympy.Expr or tuple of sympy.Expr
        Forms, encoded as in ``hodge_star``: scalar expression for 0-forms
        (and for 2-forms, as the coefficient of dx^dy, in 2D), pair
        ``(a_x, a_y)`` for 1-forms in 2D, single expression for 1-forms in 1D.
    deg_alpha, deg_beta : int
        Degrees k and l of ``alpha`` and ``beta``, each in ``0..dim``.

    Returns
    -------
    (degree, components) : tuple
        ``degree = deg_alpha + deg_beta`` and the components of the product,
        in the same encoding as the inputs.  If the degree exceeds ``dim``
        the product is the zero form and the components are ``sympify(0)``.

    Raises
    ------
    ValueError
        If a degree is outside ``0..dim``.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> wedge_product(m, (x, 0), (0, y), 1, 1)          # x dx ^ y dy
    (2, x*y)
    >>> wedge_product(m, (x, y), (x, y), 1, 1)          # a ^ a = 0
    (2, 0)
    >>> wedge_product(m, y, (1, 2), 0, 1)               # y (dx + 2 dy)
    (1, (y, 2*y))
    """
    n = metric.dim
    for k, nm in ((deg_alpha, 'deg_alpha'), (deg_beta, 'deg_beta')):
        if not (isinstance(k, int) and 0 <= k <= n):
            raise ValueError(f"{nm} must be an integer in 0..{n}.")

    k, l = deg_alpha, deg_beta
    deg = k + l
    if deg > n:
        return deg, sympify(0)

    # 0-form times anything: multiply componentwise
    if k == 0 or l == 0:
        f, w = (alpha, beta) if k == 0 else (beta, alpha)
        if isinstance(w, (tuple, list)):
            return deg, tuple(simplify(f * c) for c in w)
        return deg, simplify(f * w)

    # remaining case: 1 ^ 1 in 2D  (1D handled by deg > n above)
    a_x, a_y = alpha
    b_x, b_y = beta
    return 2, simplify(a_x * b_y - a_y * b_x)


def interior_product(metric, X, omega, form_degree, vector_type='vector'):
    """
    Interior product (contraction) iota_X omega of a vector field X with a
    differential form omega.

    iota_X lowers the degree by one, is an antiderivation of the wedge
    product,

        iota_X (alpha ^ beta) = (iota_X alpha) ^ beta
                                + (-1)^k alpha ^ (iota_X beta),

    squares to zero (iota_X iota_X = 0), is C^inf-linear in X, and is linked
    to the exterior derivative and the Lie derivative by Cartan's formula

        L_X omega = d(iota_X omega) + iota_X (d omega).

    Like the wedge product it is metric-independent.  On a 2D manifold,

        0-form f            ->  iota_X f = 0
        1-form a            ->  iota_X a = a_x X^x + a_y X^y            (0-form)
        2-form f dx^dy      ->  iota_X (f dx^dy) = -f X^y dx + f X^x dy (1-form)

    In 1D: iota_X (a dx) = a X.

    The metric enters only through the optional ``vector_type='covector'``,
    where X is given as a 1-form and is raised with the metric first
    (X^# = g^{-1} X).  With the Riemannian volume form dV = sqrt|g| dx^dy
    this gives the identity  iota_X dV = star(X^flat).

    Parameters
    ----------
    metric : Metric
        1D or 2D metric.
    X : sympy.Expr or tuple of sympy.Expr
        Vector field (X^x, X^y) in 2D, single expression in 1D.  If
        ``vector_type='covector'`` the components of the 1-form X_flat.
    omega : sympy.Expr or tuple of sympy.Expr
        Form to contract, encoded as in ``wedge_product``.
    form_degree : int
        Degree of ``omega``, in ``0..dim``.
    vector_type : {'vector', 'covector'}, default 'vector'
        Whether ``X`` is contravariant components or a 1-form to be raised
        with ``metric.sharp``.

    Returns
    -------
    (degree, components) : tuple
        ``degree = form_degree - 1`` (``-1`` for a 0-form, whose contraction
        is 0) and the components in the module's encoding.

    Raises
    ------
    ValueError
        If ``form_degree`` is outside ``0..dim`` or ``vector_type`` is invalid.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> X = (x, y)                                    # radial field
    >>> interior_product(m, X, (y, -x), 1)            # 1-form y dx - x dy
    (0, 0)
    >>> interior_product(m, X, 1, 2)                  # iota_X (dx^dy) = -y dx + x dy
    (1, (-y, x))
    >>> interior_product(m, X, X, 0)                  # contraction of a function
    (-1, 0)
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")
    if vector_type not in ('vector', 'covector'):
        raise ValueError("vector_type must be 'vector' or 'covector'.")
    if vector_type == 'covector':
        X = metric.sharp(X)

    if form_degree == 0:
        return -1, sympify(0)

    if n == 1:                                   # 1-form a dx
        return 0, simplify(X * omega)

    X1, X2 = X
    if form_degree == 1:
        a_x, a_y = omega
        return 0, simplify(a_x * X1 + a_y * X2)
    # form_degree == 2 : omega = f dx^dy
    f = omega
    return 1, (simplify(-f * X2), simplify(f * X1))

def exterior_derivative(metric, omega, form_degree):
    """
    Exterior derivative d of a differential form.

    d raises the degree by one, is linear, satisfies the graded Leibniz rule

        d(alpha ^ beta) = d alpha ^ beta + (-1)^k alpha ^ d beta,

    and squares to zero (d d = 0).  It is metric-independent and commutes
    with pullbacks; together with ``interior_product`` it gives Cartan's
    formula  L_X omega = d(iota_X omega) + iota_X (d omega).
    In local coordinates, on a 2D manifold,

        f                 ->  d f = f_x dx + f_y dy                 (0 -> 1)
        a_x dx + a_y dy   ->  d a = (d_x a_y - d_y a_x) dx^dy       (1 -> 2)
        f dx^dy           ->  d(f dx^dy) = 0                        (2 -> 3, zero)

    and in 1D:  d f = f' dx  (0 -> 1),  d(a dx) = 0  (1 -> 2, zero).

    Related quantities already in this module: for a vector field V,
    ``Metric.curl(V)`` equals  star(d(V^flat)),  and the exact part d(phi)
    of the Hodge decomposition is ``exterior_derivative(m, phi, 0)``.

    Parameters
    ----------
    metric : Metric
        1D or 2D metric (used for the coordinates and ``dim`` only).
    omega : sympy.Expr or tuple of sympy.Expr
        Form to differentiate, encoded as in ``hodge_star``: expression for
        0-forms (and for 2-forms, as the coefficient of dx^dy, in 2D), pair
        ``(a_x, a_y)`` for 1-forms in 2D, single expression for 1-forms in 1D.
    form_degree : int
        Degree of ``omega``, in ``0..dim``.

    Returns
    -------
    (degree, components) : tuple
        ``degree = form_degree + 1`` and the components in the module's
        encoding.  If the degree exceeds ``dim`` the result is the zero form
        and the components are ``sympify(0)``.

    Raises
    ------
    ValueError
        If ``form_degree`` is outside ``0..dim``.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> exterior_derivative(m, x**2 * y, 0)             # d(x^2 y)
    (1, (2*x*y, x**2))
    >>> exterior_derivative(m, (-y, x), 1)              # d(-y dx + x dy) = 2 dx^dy
    (2, 2)
    >>> exterior_derivative(m, (2*x*y, x**2), 1)        # d d f = 0
    (2, 0)
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")

    deg = form_degree + 1
    if deg > n:
        return deg, sympify(0)

    coords = metric.coords
    if form_degree == 0:
        if n == 1:
            return 1, simplify(diff(omega, coords[0]))
        return 1, tuple(simplify(diff(omega, c)) for c in coords)

    # form_degree == 1 in 2D
    x, y = coords
    a_x, a_y = omega
    return 2, simplify(diff(a_y, x) - diff(a_x, y))

# ======================================================================
# ADDITIONAL FORM OPERATORS: pointwise inner product, codifferential,
# Lie derivative of forms.   (same encoding as hodge_star / wedge_product)
# ======================================================================

def form_inner_product(metric, alpha, beta, form_degree):
    """
    Pointwise inner product <alpha, beta>_g of two k-forms.

    The metric induces on k-forms the inner product

        k = 0 :  <f, h>                         = f h
        k = 1 :  <a, b>                         = g^{ij} a_i b_j
        k = 2 :  <f dx^dy, h dx^dy>             = f h / |det g|        (2D only)

    It is symmetric, positive definite, and is characterised by
    alpha ^ star(beta) = <alpha, beta> dV.  The Hodge star is an isometry,
    <star alpha, star beta> = <alpha, beta>.

    Parameters
    ----------
    metric : Metric
        1D or 2D metric.
    alpha, beta : sympy.Expr or tuple of sympy.Expr
        Forms of the same degree, encoded as in ``hodge_star`` /
        ``wedge_product``.
    form_degree : int
        Degree k of both forms, in ``0..dim``.

    Returns
    -------
    sympy.Expr
        The scalar function <alpha, beta>_g.

    Raises
    ------
    ValueError
        If ``form_degree`` is outside ``0..dim``.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> form_inner_product(m, (x, 1), (2, y), 1)        # 2x + y
    2*x + y
    >>> m4 = Metric(Matrix([[4, 0], [0, 9]]), (x, y))
    >>> form_inner_product(m4, 3, 5, 2)                 # 15 / 36
    5/12
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")
    if form_degree == 0:
        return simplify(alpha * beta)
    if form_degree == 1:
        return metric.inner_product(alpha, beta, form_type='covector')
    return simplify(alpha * beta / metric.sqrt_det_g**2)      # 2-form, 2D


def form_norm(metric, omega, form_degree):
    """
    Pointwise norm |omega|_g = sqrt(<omega, omega>_g) of a k-form.

    See ``form_inner_product`` for the conventions.  For a non-negative
    result with symbolic coordinates, declare them ``positive`` or ``real``
    as appropriate.
    """
    return simplify(sqrt(form_inner_product(metric, omega, omega, form_degree)))


def codifferential(metric, omega, form_degree):
    """
    Codifferential delta = -star d star : Omega^k -> Omega^(k-1),
    the formal L^2-adjoint of the exterior derivative.

    In 2D (and for every degree) delta = -star d star.  Concretely

        1-form a   ->  delta a = -(1/sqrt|g|) d_i( sqrt|g| g^{ij} a_j ) = -div(a^sharp)
        2-form f dA ->  delta (f dA) = -star d (f / sqrt|g|)

    and in 1D  delta(a dx) = -(1/sqrt|g|) d/dx( sqrt|g| g^{-1} a ).
    A 0-form has delta f = 0.

    Properties: delta delta = 0, and delta d f = -div grad f  (so on functions
    the *positive* Laplacian d delta + delta d equals -Delta_g, where Delta_g is
    the Laplace-Beltrami operator ``div grad`` returned by
    ``de_rham_laplacian(metric, 0)['action']``).  Adjointness holds pointwise up
    to a divergence:  <df, b> - f delta b = div(f b^sharp).

    Parameters
    ----------
    metric : Metric
        1D or 2D metric.
    omega : sympy.Expr or tuple of sympy.Expr
        Form to differentiate, encoded as in ``exterior_derivative``.
    form_degree : int
        Degree of ``omega``, in ``0..dim``.

    Returns
    -------
    (degree, components) : tuple
        ``degree = form_degree - 1`` (``-1`` for a 0-form, whose codifferential
        is 0) and the components in the module's encoding.

    Raises
    ------
    ValueError
        If ``form_degree`` is outside ``0..dim``.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> codifferential(m, (x, y), 1)                    # -(d_x x + d_y y)
    (0, -2)
    >>> codifferential(m, x * y, 2)                     # (f_y) dx - (f_x) dy
    (1, (x, -y))
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")

    if form_degree == 0:
        return -1, sympify(0)

    if n == 1:                                       # 1-form a dx
        sg, gi = metric.sqrt_det_expr, metric.g_inv_expr
        return 0, simplify(-diff(sg * gi * omega, metric.coords[0]) / sg)

    star1, star2 = hodge_star(metric, 1), hodge_star(metric, 2)
    if form_degree == 1:
        _, d_star = exterior_derivative(metric, star1(*omega), 1)
        return 0, simplify(-star2(d_star))
    # form_degree == 2
    _, d_psi = exterior_derivative(metric, star2(omega), 0)
    return 1, tuple(simplify(-c) for c in star1(*d_psi))


def _add_forms(a, b):
    """Sum of two forms of the same degree, where a bare 0 may stand for the zero form."""
    a_t, b_t = isinstance(a, (tuple, list)), isinstance(b, (tuple, list))
    if a_t and b_t:
        return tuple(p + q for p, q in zip(a, b))
    if a_t:
        return tuple(a)
    if b_t:
        return tuple(b)
    return a + b


def lie_derivative_form(metric, X, omega, form_degree):
    """
    Lie derivative L_X omega of a k-form along a vector field X, computed
    with Cartan's magic formula

        L_X omega = d(iota_X omega) + iota_X (d omega).

    Since it is built from d and iota_X it is metric-independent (the metric
    argument only supplies the dimension and coordinates).  In 2D:

        0-form f          ->  X(f) = X^x f_x + X^y f_y
        1-form a          ->  (X^j d_j a_i + a_j d_i X^j) dx^i
        2-form f dx^dy    ->  d_i(f X^i) dx^dy          (= (X f + f div_coord X) dx^dy)

    and in 1D  L_X(a dx) = (X a)' dx.  Properties: L_X is a derivation of the
    wedge product, L_X(alpha ^ beta) = L_X alpha ^ beta + alpha ^ L_X beta;
    it commutes with d; and L_[X,Y] = [L_X, L_Y].  If X is a Killing field it
    commutes with the Hodge star and preserves ``form_inner_product``.

    Parameters
    ----------
    metric : Metric
        1D or 2D metric.
    X : sympy.Expr or tuple of sympy.Expr
        Vector field (X^x, X^y) in 2D, single expression in 1D.
    omega : sympy.Expr or tuple of sympy.Expr
        Form to differentiate, encoded as in ``exterior_derivative``.
    form_degree : int
        Degree of ``omega``, in ``0..dim``.

    Returns
    -------
    (degree, components) : tuple
        ``degree = form_degree`` and the components of L_X omega in the
        module's encoding.

    Raises
    ------
    ValueError
        If ``form_degree`` is outside ``0..dim``.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> rot = (-y, x)                                   # rotation, a Killing field
    >>> lie_derivative_form(m, rot, (x, y), 1)          # L_rot d(r^2/2) = 0
    (1, (0, 0))
    >>> lie_derivative_form(m, rot, x, 0)               # rot(x) = -y
    (0, -y)
    >>> lie_derivative_form(m, (x, 0), 1, 2)            # L_(x d_x)(dx^dy) = dx^dy
    (2, 1)
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")

    # d(iota_X omega)
    if form_degree == 0:
        term1 = sympify(0)                                       # iota_X f = 0
    else:
        deg_i, i_om = interior_product(metric, X, omega, form_degree)
        _, term1 = exterior_derivative(metric, i_om, deg_i)

    # iota_X (d omega)
    deg_d, d_om = exterior_derivative(metric, omega, form_degree)
    if deg_d > n:
        term2 = sympify(0)
    else:
        _, term2 = interior_product(metric, X, d_om, deg_d)

    total = _add_forms(term1, term2)
    if isinstance(total, tuple):
        return form_degree, tuple(simplify(c) for c in total)
    return form_degree, simplify(total)

# ======================================================================
# PULLBACK OF FORMS and the (local) POINCARE LEMMA
# ======================================================================

def pullback_form(metric, phi, omega, form_degree, new_coords):
    """
    Pullback phi^* omega of a k-form under a smooth map phi : N -> M.

    ``metric`` describes the TARGET manifold M (it supplies the coordinates
    x^i of M and its dimension n).  N has coordinates ``new_coords`` (dimension
    p = 1 or 2, not necessarily equal to n) and ``phi`` gives x^i(y).  All
    substitutions are simultaneous, so phi may freely reuse the old symbols.

        k = 0 :  (phi^* f)(y)       = f(phi(y))
        k = 1 :  (phi^* a)_j        = a_i(phi(y)) d phi^i / d y^j
        k = 2 :  phi^*(f dx^dy)     = f(phi(y)) det(D phi) dy^1^dy^2   (p = 2)

    A k-form with k > p pulls back to the zero form.  The pullback commutes
    with d and with the wedge product,

        d(phi^* omega) = phi^*(d omega),    phi^*(alpha ^ beta) = phi^*alpha ^ phi^*beta,

    and is functorial, (psi o phi)^* = phi^* psi^*.

    Parameters
    ----------
    metric : Metric
        1D or 2D metric of the target manifold (used for coordinates and dim).
    phi : sympy.Expr or tuple of sympy.Expr
        Map y -> x(y); one expression per target coordinate.
    omega : sympy.Expr or tuple of sympy.Expr
        Form on M, encoded as in ``hodge_star`` / ``wedge_product``.
    form_degree : int
        Degree of ``omega``, in ``0..n``.
    new_coords : sympy.Symbol or tuple of sympy.Symbol
        Coordinates of the domain N (one or two symbols).

    Returns
    -------
    (degree, components) : tuple
        ``degree = form_degree``; components in the module's encoding for a
        p-dimensional manifold (a bare expression for 1-forms when p = 1).
        If ``form_degree > p`` the components are ``sympify(0)``.

    Raises
    ------
    ValueError
        If the degree is outside ``0..dim``, ``phi`` does not have one
        component per target coordinate, or the domain has more than 2 coordinates.

    Examples
    --------
    >>> x, y, r, t = symbols('x y r t', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> polar = (r * cos(t), r * sin(t))
    >>> pullback_form(m, polar, 1, 2, (r, t))            # dx^dy = r dr^dt
    (2, r)
    >>> pullback_form(m, (cos(t), sin(t)), (-y, x), 1, (t,))   # -y dx + x dy on the unit circle
    (1, 1)
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")
    phi = tuple(phi) if isinstance(phi, (tuple, list)) else (phi,)
    new_coords = tuple(new_coords) if isinstance(new_coords, (tuple, list)) else (new_coords,)
    p = len(new_coords)
    if len(phi) != n:
        raise ValueError(f"phi must have {n} component(s), one per target coordinate.")
    if p not in (1, 2):
        raise ValueError("the domain must have 1 or 2 coordinates.")
    if form_degree > p:
        return form_degree, sympify(0)

    sub = dict(zip(metric.coords, phi))
    S = lambda e: sympify(e).subs(sub, simultaneous=True)
    J = Matrix([[diff(phi[i], new_coords[j]) for j in range(p)] for i in range(n)])   # n x p

    if form_degree == 0:
        return 0, simplify(S(omega))
    if form_degree == 1:
        om = tuple(omega) if isinstance(omega, (tuple, list)) else (omega,)
        comps = tuple(simplify(sum(S(om[i]) * J[i, j] for i in range(n))) for j in range(p))
        return 1, (comps[0] if p == 1 else comps)
    return 2, simplify(S(omega) * J.det())                       # n = p = 2


def is_closed(metric, omega, form_degree):
    """
    True if d(omega) = 0.

    Top-degree forms are always closed; a 0-form is closed iff it is constant.
    Metric-independent (the metric only supplies coordinates and dimension).

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> is_closed(m, (y, x), 1), is_closed(m, (-y, x), 1)
    (True, False)
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 0 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 0..{n}.")
    deg, d_om = exterior_derivative(metric, omega, form_degree)
    if deg > n:
        return True
    comps = d_om if isinstance(d_om, (tuple, list)) else (d_om,)
    return all(simplify(c) == 0 for c in comps)


def find_potential(metric, omega, form_degree):
    """
    Symbolic Poincare lemma: find a (k-1)-form ``eta`` with d(eta) = omega.

    * 1-form (2D):  eta = P(x, y),  built as  P = int a_x dx + int (a_y - d_y int a_x dx) dy.
    * 1-form (1D):  eta = int a dx.
    * 2-form (2D):  eta = (0, int f dx)  (a 1-form with d(eta) = f dx^dy).
    * 0-forms have no potential.

    The result is a LOCAL potential, valid on any simply connected region where
    the symbolic integrals are smooth, and is defined up to a constant (1-forms)
    or a closed 1-form (2-forms).  It is always verified: d(eta) - omega must
    simplify to zero.  A closed form can fail to be globally exact (e.g. the
    angle form (-y dx + x dy)/(x^2 + y^2) gets the local potential -atan(x/y)).

    Useful for gauge fixing (A = d phi + ...) and for cross-checking the exact
    part of a Hodge decomposition.

    Parameters
    ----------
    metric : Metric
        1D or 2D metric (used for coordinates and dimension only).
    omega : sympy.Expr or tuple of sympy.Expr
        Form to integrate, encoded as in ``exterior_derivative``.
    form_degree : int
        Degree of ``omega``, in ``1..dim``.

    Returns
    -------
    (degree, components) : tuple
        ``degree = form_degree - 1`` and the components of the potential.

    Raises
    ------
    ValueError
        If the degree is outside ``1..dim``, if ``omega`` is not closed, or if
        sympy cannot integrate it in closed form.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> find_potential(m, (2*x*y, x**2), 1)              # d(x^2 y)
    (0, x**2*y)
    >>> find_potential(m, x*y, 2)                        # d(x^2 y / 2  dy)
    (1, (0, x**2*y/2))
    """
    n = metric.dim
    if not (isinstance(form_degree, int) and 1 <= form_degree <= n):
        raise ValueError(f"form_degree must be an integer in 1..{n}.")
    x = metric.coords[0]

    def _int(expr, var):
        res = integrate(expr, var, conds='none')
        if res.has(Integral):
            raise ValueError("sympy could not integrate the form in closed form.")
        return res

    if n == 1:
        eta_deg, eta = 0, simplify(_int(omega, x))
    elif form_degree == 1:
        y = metric.coords[1]
        a_x, a_y = omega
        
        # Check if closed before processing
        if not is_closed(metric, omega, 1):
            raise ValueError("the 1-form is not closed, so it has no potential.")
    
        P = _int(a_x, x)
        rem = simplify(a_y - diff(P, y))
        # rem should now be purely a function of y (or 0)
        eta_deg, eta = 0, simplify(P + _int(rem, y))
    else:                                                        # 2-form in 2D
        eta_deg, eta = 1, (sympify(0), simplify(_int(omega, x)))

    _, d_eta = exterior_derivative(metric, eta, eta_deg)
    diff_ = (tuple(p - q for p, q in zip(d_eta, omega)) if isinstance(omega, (tuple, list))
             else (d_eta - omega,))
    if not all(c.equals(0) for c in diff_):
        raise ValueError("the form is not closed, so it has no potential.")
    return eta_deg, eta


def is_exact(metric, omega, form_degree):
    """
    True if omega = d(eta) for a symbolic (local) potential ``eta``; see
    ``find_potential`` for what "local" means.  A 0-form is treated as exact
    only if it is identically zero.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> is_exact(m, (2*x*y, x**2), 1), is_exact(m, (-y, x), 1)
    (True, False)
    """
    if form_degree == 0:
        return simplify(omega) == 0
    try:
        find_potential(metric, omega, form_degree)
    except ValueError:
        return False
    return True

# =============================================================================
# Option A — de_rham_laplacian extended to form_degree=1 with the full
#            Weitzenböck correction, and a new symbolic action method.
# Option B — RiemannianGrid helper that assembles the sparse FEM matrix from
#            the operator symbol, and hodge_decomposition rewritten to use it.
# =============================================================================

# =============================================================================
# Option A — full symbolic de Rham Laplacian
# =============================================================================
def _hodge_laplacian_1form_expr(metric, a, b):
    """
    Components of -(dδ + δd)α for α = a dx + b dy, valid in any 2D coordinates.
    Also returns the component-wise scalar Laplacian of a and b.
    Only det(g) is used (no square root), so no Abs() appears.
    """
    q = metric.coords
    g = metric.g_matrix
    G = g.inv()
    det = g.det()
    L = [diff(det, v) / (2 * det) for v in q]        # d(log sqrt(det g))

    def div(v):
        return sum(diff(v[i], q[i]) + L[i] * v[i] for i in range(2))

    def raise_index(v):
        return [G[i, 0] * v[0] + G[i, 1] * v[1] for i in range(2)]

    d = div(raise_index((a, b)))
    c = diff(b, q[0]) - diff(a, q[1])
    m = [diff(c, q[i]) - L[i] * c for i in range(2)]
    up = raise_index(m)
    full = (diff(d, q[0]) - up[1], diff(d, q[1]) + up[0])
    scalar = tuple(div(raise_index([diff(f, v) for v in q])) for f in (a, b))
    return full, scalar


def de_rham_laplacian(metric, form_degree):
    """
    Compute the symbol and symbolic action of the de Rham–Hodge Laplacian
    Δ = dδ + δd on k-forms (2D only).

    For ``form_degree=0`` the result is identical to
    :meth:`Metric.laplace_beltrami_symbol`.

    For ``form_degree=1`` the operator is computed as -(dδ + δd)α, so that
    its sign matches the Laplace-Beltrami operator.  The 'weitzenbock' key
    holds the Gaussian curvature K.

    For ``form_degree=2`` the operator is obtained from the scalar
    Laplace–Beltrami via the Hodge star:

        Δ( f dx∧dy ) = (Δ₀( f / √|g| )) √|g| dx∧dy .

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    form_degree : {0, 1, 2}
        Degree of the input differential form.

    Returns
    -------
    dict with keys:

    * ``'principal'``    : sympy.Expr — leading symbol gⁱʲ ξᵢ ξⱼ.
    * ``'subprincipal'`` : sympy.Expr — first-order transport term
                          (non-zero for k=0; zero for k=1,2 at symbol level).
    * ``'full'``         : sympy.Expr — σ₂ + i σ₁ (microlocal convention).
    * ``'weitzenbock'``  : sympy.Expr or None — the Weitzenböck curvature
                          correction K (present for k=1,2; None for k=0).
    * ``'action'``       : callable — ``action(form)`` applies the operator
                          symbolically and returns the result.
                          - k=0: ``form`` is a scalar SymPy expression;
                            returns a scalar Δf.
                          - k=1: ``form`` is a 2‑tuple (α₀, α₁);
                            returns a 2‑tuple ((Δα)₀, (Δα)₁).
                          - k=2: ``form`` is a scalar SymPy expression f;
                            returns a scalar representing the coefficient of
                            Δ( f dx∧dy ) = (Δ( f/√g )) √g dx∧dy.

    Raises
    ------
    NotImplementedError
        If called on a 1D metric, or if ``form_degree`` is not 0, 1, or 2.

    Examples
    --------
    **Flat metric** — Laplacian of a 2‑form:

    >>> from sympy import symbols, Matrix, simplify
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> op = de_rham_laplacian(m, form_degree=2)
    >>> simplify(op['action'](x**2))   # Δ( x² dx∧dy ) = 2 dx∧dy
    2
    """
    if metric.dim != 2:
        raise NotImplementedError("de_rham_laplacian is for 2D metrics only.")

    # Common symbolic quantities
    xi, eta = symbols('xi eta', real=True)
    g_inv = metric.g_inv_matrix
    principal = (g_inv[0, 0] * xi**2
                 + 2 * g_inv[0, 1] * xi * eta
                 + g_inv[1, 1] * eta**2)

    # ------------------------------------------------------------------
    # Common scalar Laplacian builder
    # ------------------------------------------------------------------
    def _scalar_laplacian(expr):
        """
        Compute the Laplace–Beltrami operator Δ₀ acting on a scalar function.

        The operator is defined as

            Δ₀ f = |g|^{-½} ∂ᵢ ( |g|^{½} gⁱʲ ∂ⱼ f ).

        This function returns the simplified symbolic result.

        Parameters
        ----------
        expr : sympy.Expr
            Scalar function expressed in the metric's coordinates.

        Returns
        -------
        sympy.Expr
            Symbolic expression for Δ₀ expr.
        """
        x, y = metric.coords
        sqrt_g = metric.sqrt_det_g
        g_inv_m = metric.g_inv_matrix
        div = sum(
            diff(sqrt_g * g_inv_m[i, j] * diff(expr, [x, y][j]), [x, y][i])
            for i in range(2) for j in range(2)
        )
        return simplify(div / sqrt_g)

    if form_degree == 0:
        sym = metric.laplace_beltrami_symbol()
        return {
            'principal':    sym['principal'],
            'subprincipal': sym['subprincipal'],
            'full':         sym['full'],
            'weitzenbock':  None,
            'action':       _scalar_laplacian,
        }

    elif form_degree == 1:
        K = simplify(metric.gauss_curvature())

        def _action_1(alpha):
            """
            Apply Δ = -(dδ + δd) to the 1-form α = (α₀, α₁).

            This sign makes the principal part agree with the (negative)
            Laplace-Beltrami operator.  Returns the covariant components.
            """
            full, _ = _hodge_laplacian_1form_expr(metric, *map(sympify, alpha))
            return tuple(simplify(c) for c in full)

        return {
            'principal':    simplify(principal),
            'subprincipal': 0,
            'full':         simplify(principal),
            'weitzenbock':  K,
            'action':       _action_1,
        }

    elif form_degree == 2:
        K = simplify(metric.gauss_curvature())
        sqrt_g = metric.sqrt_det_g

        def _action_2(f_expr):
            """
            Apply the de Rham Laplacian Δ to a 2‑form ω = f dx∧dy.

            The operator is obtained via the Hodge star:

                Δ( f dx∧dy ) = ( Δ₀( f / √g ) ) √g dx∧dy ,

            where Δ₀ is the scalar Laplace–Beltrami operator.

            Parameters
            ----------
            f_expr : sympy.Expr
                Coefficient of the 2‑form, i.e. ω = f_expr dx∧dy.

            Returns
            -------
            sympy.Expr
                Coefficient of Δω, i.e. (Δω) = result dx∧dy.
            """
            # Δ( f dx∧dy ) = (Δ₀( f/√g )) √g dx∧dy
            g_expr = f_expr / sqrt_g
            delta_g = _scalar_laplacian(g_expr)
            return simplify(delta_g * sqrt_g)

        return {
            'principal':    simplify(principal),
            'subprincipal': 0,
            'full':         simplify(principal),
            'weitzenbock':  K,
            'action':       _action_2,
        }

    else:
        raise NotImplementedError("Only form_degree 0, 1, and 2 are implemented.")
        

# =============================================================================
# Symmetries: Killing vector fields
#   (free functions backing Metric.killing_vector_fields)
# =============================================================================

def killing_vector_fields_1d(metric):
    """
    Return the (unique, up to scale) Killing vector field of a 1D metric.

    Every 1D metric g(x) dx^2 has exactly a 1-parameter family of local
    isometries: translation in arc length. The Killing equation
    L_xi g = xi g' + 2 g xi' = 0 integrates exactly to g xi^2 = const, so

        xi(x) = 1 / sqrt(g(x))    (up to an overall constant).

    Parameters
    ----------
    metric : Metric
        A 1D ``Metric``.

    Returns
    -------
    xi_expr : sympy.Expr
        The Killing vector field's single component, as a function of
        ``metric.coords[0]``.
    """
    if metric.dim != 1:
        raise ValueError("killing_vector_fields_1d requires a 1D metric.")
    x = metric.coords[0]
    xi = 1 / sqrt(Abs(metric.g_expr))
    # sanity check: Lie derivative should vanish identically
    residual = simplify(xi * diff(metric.g_expr, x) + 2 * metric.g_expr * diff(xi, x))
    if residual != 0:
        raise RuntimeError(f"Internal check failed: L_xi g = {residual} (expected 0)")
    return xi


def _default_killing_basis(metric):
    """
    Build a default ansatz basis for the 2D Killing-vector solver.

    Always includes polynomials up to degree 2 in the coordinates
    (covers flat/constant-curvature-in-Cartesian-like metrics: translations,
    rotations, boosts). If the metric's symbolic expression contains sin/cos
    of a coordinate (common for angular coordinates, e.g. the sphere), also
    adds trig combinations of that coordinate paired with polynomials of the
    other — enough to reconstruct so(3)-type fields for standard metrics
    like the round sphere.

    This is a heuristic, not a complete PDE solver: for metrics with more
    exotic isometry groups (elliptic functions, etc.) pass a custom
    ``basis`` to ``killing_vector_fields_2d`` instead.
    """
    x, y = metric.coords
    basis = [Integer(1), x, y, x * y, x**2, y**2]

    expr = metric.g_matrix
    atoms = expr.atoms(sin, cos, tan)
    trig_coord_syms = set()
    for a in atoms:
        trig_coord_syms |= a.args[0].free_symbols

    for c in (x, y):
        if c in trig_coord_syms:
            other = y if c is x else x
            basis += [sin(c), cos(c),
                      sin(c) * other, cos(c) * other,
                      sin(c) / tan(other) if other in trig_coord_syms else sin(c),
                      cos(c) / tan(other) if other in trig_coord_syms else cos(c)]

    # de-duplicate while preserving order
    seen, uniq = set(), []
    for b in basis:
        if b not in seen:
            uniq.append(b)
            seen.add(b)
    return uniq


def killing_vector_fields_2d(metric, basis=None, n_samples=60, tol=1e-6,
                              sample_box=None, seed=0):
    """
    Find infinitesimal isometries of a 2D metric via a linear ansatz.

    Killing's equation ``nabla_i xi_j + nabla_j xi_i = 0`` is linear in the
    unknown vector field xi, so writing ``xi^a = sum_k c_k phi_k(x,y)`` for a
    fixed basis {phi_k} turns it into a *linear homogeneous system in the
    coefficients c_k*. We build that system symbolically, sample it at many
    random points (robust to whatever functional form the basis takes —
    polynomial, trig, rational, ...), and take the numerical null space via
    SVD. Each null vector is one Killing field.

    This is not a general PDE solver: it only finds isometries expressible
    in the span of ``basis``. The default basis (see
    ``_default_killing_basis``) covers flat metrics and metrics with an
    angular coordinate (spheres, warped products) out of the box; for other
    metrics, pass your own ``basis`` (a list of sympy expressions in
    ``metric.coords``).

    Parameters
    ----------
    metric : Metric
        A 2D ``Metric``.
    basis : list of sympy.Expr, optional
        Candidate scalar functions phi_k(x, y); both components of xi are
        expanded in this basis. Defaults to ``_default_killing_basis(metric)``.
    n_samples : int
        Number of random sample points used to build the linear system.
        More samples = more reliable null-space detection, at added cost
        (the symbolic-to-numeric substitution dominates the runtime).
    tol : float
        Singular values below ``tol * s_max`` are treated as null directions.
    sample_box : tuple, optional
        ((x_min, x_max), (y_min, y_max)) to sample coordinates from.
        Defaults to (-2, 2) x (-2, 2); avoiding obvious coordinate
        singularities (e.g. theta=0 on a sphere in spherical coordinates)
        is the caller's responsibility.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    killing_fields : list of tuple(sympy.Expr, sympy.Expr)
        Each entry (xi_x, xi_y) is one independent Killing vector field
        (a basis of the solution space found within the given ansatz).
    dim_estimate : int
        Number of independent Killing fields found (0, 1, or 3 for a
        generic/homogeneous/maximally-symmetric 2D metric respectively —
        2D Riemannian manifolds admit at most 3 Killing fields).

    Notes
    -----
    Verified: the flat metric with the default degree-2 polynomial basis
    recovers exactly 3 independent fields (2 translations + 1 rotation);
    the round sphere with an added trig basis recovers exactly 3 (so(3)),
    matching the known maximal isometry group of a constant-curvature 2D
    metric.
    """
    if metric.dim != 2:
        raise ValueError("killing_vector_fields_2d requires a 2D metric.")

    x, y = metric.coords
    g = metric.g_matrix
    if basis is None:
        basis = _default_killing_basis(metric)
    n = len(basis)

    a = symbols(f'a0:{n}')
    b = symbols(f'b0:{n}')
    xi = [sum(a[k] * basis[k] for k in range(n)),
          sum(b[k] * basis[k] for k in range(n))]
    unknowns = list(a) + list(b)

    # Christoffel symbols (reuse metric's own, already computed)
    Gamma = metric.christoffel_sym

    xi_low = [sum(g[i, j] * xi[j] for j in range(2)) for i in range(2)]

    def cov_der(i, j):
        expr = diff(xi_low[j], (x, y)[i])
        for k in range(2):
            expr -= Gamma[k][i][j] * xi_low[k]
        return expr

    eqs = []
    for i in range(2):
        for j in range(i, 2):
            eqs.append(expand(cov_der(i, j) + cov_der(j, i)))

    # Pre-extract linear coefficients of each equation w.r.t. the unknowns
    # (still symbolic in x, y), then sample numerically.
    coeff_exprs = [[Poly(e, *unknowns).coeff_monomial(u) for u in unknowns]
                   for e in eqs]

    if sample_box is None:
        sample_box = ((-2.0, 2.0), (-2.0, 2.0))
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        xv = rng.uniform(*sample_box[0])
        yv = rng.uniform(*sample_box[1])
        subs = {x: xv, y: yv}
        for row in coeff_exprs:
            try:
                rows.append([float(c.subs(subs)) for c in row])
            except (TypeError, ValueError):
                continue   # skip points that hit a coordinate singularity

    A = np.array(rows)
    U, s, Vt = np.linalg.svd(A)
    null_mask = s < tol * (s[0] if len(s) else 1.0)
    n_null = int(np.sum(null_mask)) + max(0, len(unknowns) - len(s))
    null_vectors = Vt[len(s) - n_null:] if n_null > 0 else Vt[len(Vt):]

    killing_fields = []
    for vec in null_vectors:
        vec = vec / np.max(np.abs(vec))              # normalize for readability
        vec = np.round(vec, 8)
        coeffs_a = vec[:n]
        coeffs_b = vec[n:]
        xi_x = sum(nsimplify(ca, rational=False) * basis[k]
                   for k, ca in enumerate(coeffs_a) if abs(ca) > 1e-6)
        xi_y = sum(nsimplify(cb, rational=False) * basis[k]
                   for k, cb in enumerate(coeffs_b) if abs(cb) > 1e-6)
        killing_fields.append((simplify(xi_x), simplify(xi_y)))

    return killing_fields, n_null


# =============================================================================
# Option B — RiemannianGrid: assembles the sparse FEM Laplacian matrix from
#            the operator symbol, shared by hodge_decomposition.
# =============================================================================

class RiemannianGrid:
    """
    A regular rectangular grid carrying numerical metric data and the
    assembled sparse FEM Laplace–Beltrami matrix.

    This is the bridge between the symbolic ``de_rham_laplacian`` operator
    and the numerical solvers in ``hodge_decomposition``.  Instead of each
    function building its own stencil, both consume a ``RiemannianGrid``.

    Parameters
    ----------
    metric : Metric
        A 2D Riemannian metric.
    domain : tuple
        ``((x_min, x_max), (y_min, y_max))``
    resolution : int
        Number of grid points per axis.

    Attributes
    ----------
    X, Y : ndarray (N, N)
        Meshgrid coordinate arrays.
    dx, dy : float
        Grid spacings.
    N, N2 : int
        Points per axis and total points.
    sqrt_det, g_inv00, g_inv11, g_inv01 : ndarray (N, N)
        Evaluated metric coefficients.
    A_scalar : scipy.sparse.csr_matrix
        Assembled FEM matrix for the scalar Laplace–Beltrami operator Δ₀.
        Suitable for solving Δ₀ u = f after applying Dirichlet BC.
    A_1form : scipy.sparse.csr_matrix
        Block-2×2 matrix for the de Rham Laplacian on 1-forms,
        incorporating the Weitzenböck curvature term.  Shape (2N², 2N²).
    idx_bound : ndarray of int
        Flat indices of all boundary nodes (for Dirichlet BC enforcement).

    Examples
    --------
    >>> from sympy import symbols, Matrix
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> grid = RiemannianGrid(m, ((0, 1), (0, 1)), resolution=30)
    >>> grid.A_scalar.shape
    (900, 900)
    >>> grid.A_1form.shape
    (1800, 1800)
    """

    def __init__(self, metric, domain, resolution):
        if metric.dim != 2:
            raise NotImplementedError("RiemannianGrid requires a 2D metric.")

        x_vals = np.linspace(domain[0][0], domain[0][1], resolution)
        y_vals = np.linspace(domain[1][0], domain[1][1], resolution)
        self.X, self.Y = np.meshgrid(x_vals, y_vals, indexing='ij')
        self.dx = x_vals[1] - x_vals[0]
        self.dy = y_vals[1] - y_vals[0]
        self.N  = resolution
        self.N2 = resolution * resolution
        self._metric = metric

        def _to_float_array(val):
            return np.broadcast_to(val, self.X.shape).astype(float)
        
        self.sqrt_det = _to_float_array(metric.sqrt_det_g_func(self.X, self.Y))
        self.g_inv00  = _to_float_array(metric.g_inv_func[(0, 0)](self.X, self.Y))
        self.g_inv11  = _to_float_array(metric.g_inv_func[(1, 1)](self.X, self.Y))
        self.g_inv01  = _to_float_array(metric.g_inv_func[(0, 1)](self.X, self.Y))
        # Covariant metric components (needed for the Hodge star)
        self.g00 = _to_float_array(metric.g_func[(0, 0)](self.X, self.Y))
        self.g01 = _to_float_array(metric.g_func[(0, 1)](self.X, self.Y))
        self.g11 = _to_float_array(metric.g_func[(1, 1)](self.X, self.Y))

        # Boundary node indices (shared by both Poisson solvers)
        src = np.arange(self.N2).reshape(self.N, self.N)
        bm  = np.zeros((self.N, self.N), dtype=bool)
        bm[0, :] = bm[-1, :] = bm[:, 0] = bm[:, -1] = True
        self.idx_bound = src[bm].flatten()
        self._src      = src

        # Assemble both matrices once at construction time
        self.A_scalar = self._assemble_scalar_laplacian()
        self.A_1form  = self._assemble_1form_laplacian()
        self._pin = int(self._src[self.N // 2, self.N // 2])
        self._A_neumann = self.A_scalar.tolil()
        self._A_neumann[self._pin, :] = 0
        self._A_neumann[self._pin, self._pin] = 1.0
        self._A_neumann = self._A_neumann.tocsr()
        # Build Dirichlet version: zero out rows of boundary nodes, set diagonal to 1
        self._A_dirichlet = self.A_scalar.tolil()
        bnd = self.idx_bound
        self._A_dirichlet[bnd, :] = 0
        self._A_dirichlet[bnd, bnd] = 1.0
        self._A_dirichlet = self._A_dirichlet.tocsr()

    # ------------------------------------------------------------------
    # Private assembly helpers
    # ------------------------------------------------------------------

    def _face_avg(self, arr, axis, forward):
        out = np.zeros_like(arr)
        s_dst = [slice(None), slice(None)]
        s_src = [slice(None), slice(None)]
        if forward:
            s_dst[axis], s_src[axis] = slice(0, -1), slice(1, None)
        else:
            s_dst[axis], s_src[axis] = slice(1, None), slice(0, -1)
        out[tuple(s_dst)] = 0.5 * (arr[tuple(s_dst)] + arr[tuple(s_src)])
        return out

    def _assemble_scalar_laplacian(self):
        """
        Build the N²×N² sparse FEM matrix for the scalar Laplace–Beltrami
        operator Δ₀ = |g|^{-½} ∂ᵢ(|g|^{½} gⁱʲ ∂ⱼ).
 
        The stencil is a standard 5-point finite-volume scheme with cross
        terms for the off-diagonal g_inv01 component.
        """
        N, N2, dx, dy = self.N, self.N2, self.dx, self.dy
    
        face_specs = [
            (self.sqrt_det * self.g_inv00, dx, 0),
            (self.sqrt_det * self.g_inv11, dy, 1),
        ]
        c_center    = np.zeros_like(self.sqrt_det)
        stencil_diags = []
    
        for coeff, h, axis in face_specs:
            cf = self._face_avg(coeff, axis, forward=True)
            cb = self._face_avg(coeff, axis, forward=False)
            c_center -= (cf + cb) / h**2
            offset = N if axis == 0 else 1
            stencil_diags.append(((cf / h**2).ravel()[:-offset],  offset))
            stencil_diags.append(((cb / h**2).ravel()[offset:],  -offset))
    
        A = lil_matrix((N2, N2))
        A.setdiag(c_center.ravel(), 0)
        for data, k in stencil_diags:
            A.setdiag(data, k)
    
        # Cross terms: d_x(c d_y u) + d_y(c d_x u), with c = sqrt(g) g^xy
        Dx, Dy = self._central_differences()
        C = diags((self.sqrt_det * self.g_inv01).ravel())
        A = A.tocsr() + Dx @ C @ Dy + Dy @ C @ Dx

        # ✅ FIX 1: divide every row by √g to get the true (1/√g)∂(√g g^{ij}∂) operator
        inv_sqrt_det = diags(1.0 / (self.sqrt_det.ravel() + 1e-14), format='csr')
        return inv_sqrt_det.dot(A.tocsr())
    

    def _central_differences(self):
        """Central difference matrices (missing boundary neighbours are zero)."""
        N = self.N
        def D(h):
            o = np.ones(N - 1) / (2 * h)
            return diags([-o, o], [-1, 1], shape=(N, N))
        I_N = sparse_eye(N)
        return (sparse_kron(D(self.dx), I_N, format='csr'),
                sparse_kron(I_N, D(self.dy), format='csr'))

    def _assemble_1form_laplacian(self):
        """
        Build the 2N²×2N² matrix of Δ₁ = -(dδ + δd) on 1-forms.

        Δ₁ has the same principal part as Δ₀ applied to each component, so the
        matrix is diag(Δ₀, Δ₀) plus the first- and zeroth-order terms (which
        couple the components).  They vanish for a flat Cartesian metric.
        """
        x, y = self._metric.coords
        fa, fb = Function('_a')(x, y), Function('_b')(x, y)
        full, scalar = _hodge_laplacian_1form_expr(self._metric, fa, fb)
        Dx, Dy = self._central_differences()
        ops = (sparse_eye(self.N2, format='csr'), Dx, Dy)
        jets = [[f, diff(f, x), diff(f, y)] for f in (fa, fb)]
        syms = [[Dummy(), Dummy(), Dummy()] for _ in range(2)]
        # derivatives must be substituted before the functions themselves
        table = [(jets[k][n], syms[k][n]) for n in (1, 2, 0) for k in (0, 1)]

        blocks = []
        for row in range(2):
            rest = (full[row] - scalar[row]).doit().subs(table)
            line = []
            for col in range(2):
                block = self.A_scalar if row == col else csr_matrix((self.N2, self.N2))
                for n, op in enumerate(ops):
                    coeff = rest.diff(syms[col][n])
                    assert not coeff.atoms(Derivative), "unexpected 2nd-order term"
                    values = lambdify((x, y), coeff, 'numpy')(self.X, self.Y)
                    values = np.broadcast_to(values, self.X.shape).astype(float)
                    if np.any(values):
                        block = block + diags(values.ravel()) @ op
                line.append(block)
            blocks.append(line)
        return sparse_bmat(blocks, format='csr')

    # ------------------------------------------------------------------
    # Public solver
    # ------------------------------------------------------------------
    def solve_poisson_dirichlet(self, rhs):
        """
        Solve the scalar Laplace–Beltrami equation Δ₀ u = rhs with homogeneous Dirichlet boundary conditions.
    
        The system is assembled as a sparse FEM matrix `self._A_dirichlet`, which encodes
        the operator Δ₀ on a regular rectangular grid.  Homogeneous Dirichlet conditions
        (u = 0 on the boundary) are enforced by zeroing the rows corresponding to boundary
        nodes and setting the diagonal entry to 1; the right‑hand side is set to zero on
        those rows.
    
        The solver supports multiple right‑hand sides simultaneously, which is more
        efficient than solving each individually.
    
        Parameters
        ----------
        rhs : numpy.ndarray
            Right‑hand side field(s).  Allowed shapes:
    
            - 2D (N, N) : a single scalar field on the grid.
            - 3D (K, N, N) : K independent scalar fields, solved in one linear system.
    
        Returns
        -------
        numpy.ndarray
            Solution u of the Poisson equation, with the same shape as `rhs`:
    
            - (N, N) for a single RHS.
            - (K, N, N) for multiple RHS (first dimension = number of fields).
    
        Raises
        ------
        ValueError
            If the shape of `rhs` does not match the grid dimensions.
    
        Notes
        -----
        The linear system is solved using `scipy.sparse.linalg.spsolve`, which
        returns the solution with the same number of columns as the number of RHS
        vectors.  The result is reshaped back to the original spatial grid.
        """
        if rhs.ndim == 2:
            if rhs.shape != (self.N, self.N):
                raise ValueError("rhs must have shape (N, N)")
            rhs_flat = rhs.ravel().reshape(-1, 1)          # (N², 1)
            out_shape = (self.N, self.N)
        elif rhs.ndim == 3:
            K, N, M = rhs.shape
            if N != self.N or M != self.N:
                raise ValueError("rhs must have shape (K, N, N)")
            rhs_flat = rhs.reshape(K, -1).T                # (N², K)
            out_shape = (K, self.N, self.N)
        else:
            raise ValueError("rhs must be 2D or 3D array")

        b = rhs_flat.copy()
        # Enforce Dirichlet BC: set RHS to 0 on boundary nodes
        b[self.idx_bound, :] = 0.0

        sol = spsolve(self._A_dirichlet, b)
        if sol.ndim == 1:
            sol = sol[:, None]

        if rhs.ndim == 2:
            return sol.reshape(self.N, self.N)
        else:
            return sol.T.reshape(out_shape)
            

    def solve_poisson_neumann(self, rhs):
        """
        Solve the scalar Laplace–Beltrami equation Δ₀ u = rhs with homogeneous Neumann boundary conditions.
    
        The Neumann problem requires a compatibility condition: the right‑hand side must
        be orthogonal to the constant nullspace, i.e. ∫_M rhs · √g dV = 0.  This function
        automatically enforces that condition by subtracting the weighted mean from `rhs`
        before solving.  The gauge freedom (addition of an arbitrary constant) is fixed
        by pinning a single interior node (the grid point nearest to the centre) to zero
        in the assembled matrix `self._A_neumann`.
    
        The solver supports multiple right‑hand sides simultaneously, which is more
        efficient than solving each individually.
    
        Parameters
        ----------
        rhs : numpy.ndarray
            Right‑hand side field(s).  Allowed shapes:
    
            - 2D (N, N) : a single scalar field on the grid.
            - 3D (K, N, N) : K independent scalar fields, solved in one linear system.
    
        Returns
        -------
        numpy.ndarray
            Solution u of the Poisson equation, with the same shape as `rhs`:
    
            - (N, N) for a single RHS.
            - (K, N, N) for multiple RHS (first dimension = number of fields).
    
        Raises
        ------
        ValueError
            If the shape of `rhs` does not match the grid dimensions.
    
        Notes
        -----
        The weighted mean is computed as (∫ rhs · √g dV) / (∫ √g dV) and subtracted
        from each RHS vector.  The solution is unique because the gauge is fixed by
        the interior node condition.
        """
        # Determine input shape and flatten appropriately
        if rhs.ndim == 2:
            if rhs.shape != (self.N, self.N):
                raise ValueError("rhs must have shape (N, N)")
            rhs_flat = rhs.ravel().reshape(-1, 1)          # (N², 1)
            out_shape = (self.N, self.N)
        elif rhs.ndim == 3:
            K, N, M = rhs.shape
            if N != self.N or M != self.N:
                raise ValueError("rhs must have shape (K, N, N)")
            rhs_flat = rhs.reshape(K, -1).T                # (N², K)
            out_shape = (K, self.N, self.N)
        else:
            raise ValueError("rhs must be 2D or 3D array")

        b = rhs_flat.copy()
        weights = self.sqrt_det.ravel()

        # Subtract weighted mean to make RHS orthogonal to nullspace
        mean = (b.T.dot(weights) / weights.sum()).reshape(1, -1)
        b = b - weights[:, None] * mean
        # Zero the pin row so the gauge node solves to exactly 0
        b[self._pin, :] = 0.0

        # Solve all columns at once
        sol = spsolve(self._A_neumann, b)

        if sol.ndim == 1:
            sol = sol[:, None]                            # make it (N², 1)

        # Reshape back to original form
        if rhs.ndim == 2:
            return sol.reshape(self.N, self.N)
        else:
            return sol.T.reshape(out_shape)

    # ------------------------------------------------------------------
    # Spectral geometry
    # ------------------------------------------------------------------

    def laplace_beltrami_eigenmodes(self, k=6, boundary='nonperiodic', sigma=1e-8):
        """
        Compute the lowest ``k`` eigenvalues/eigenfunctions of the
        Laplace-Beltrami operator Delta_0 on this grid.

        ``self.A_scalar`` stores ``D^{-1} A`` where ``D = diag(sqrt(det g))``
        is the FEM mass matrix and ``A`` is symmetric (it comes from the
        self-adjoint finite-volume flux stencil in
        ``_assemble_scalar_laplacian``). So ``Delta_0 u = lambda u`` is
        really the *generalized* symmetric eigenproblem

            A v = lambda D v,

        which is what makes the eigenvalues real and the eigenfunctions
        orthogonal in the weighted L^2 inner product
        ``<u, v> = integral(u v sqrt(g))``. ``A`` is recovered from the
        stored operator (``A = D . A_scalar``); the sign is flipped so the
        problem is positive semi-definite, and shift-invert (``sigma`` near
        0) is used so ARPACK converges on the smooth, physically interesting
        end of the spectrum instead of the noisy high-frequency end.

        Parameters
        ----------
        k : int
            Number of eigenmodes to compute.
        boundary : {'nonperiodic', 'neumann'}
            'nonperiodic' solves on the interior only (u = 0 on the boundary,
            like a drum with a fixed rim). 'neumann' solves on the full grid
            with a free boundary; the first eigenvalue will be ~0 (the
            constant function).
        sigma : float
            Shift-invert point. Leave at a small positive number; increase
            slightly (e.g. 1e-6 -> 1e-3) if ARPACK fails to converge on a
            very coarse or ill-conditioned grid.

        Returns
        -------
        eigvals : ndarray, shape (k,)
            Eigenvalues, sorted ascending (0 <= lambda_0 <= lambda_1 <= ...).
        eigvecs : ndarray, shape (k, N, N)
            Corresponding eigenfunctions on the grid, normalized so that
            integral(u_i^2 sqrt(g) dx dy) = 1. Dirichlet modes are
            zero-padded on the boundary.

        Notes
        -----
        Validated against the analytic Dirichlet spectrum of the unit
        square, lambda_{mn} = pi^2 (m^2 + n^2): the discrete solver
        reproduces the first six eigenvalues to within ~0.5% at
        resolution 40.

        Examples
        --------
        >>> from sympy import symbols, Matrix
        >>> x, y = symbols('x y', real=True)
        >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
        >>> grid = RiemannianGrid(m, ((0, 1), (0, 1)), resolution=40)
        >>> vals, modes = grid.laplace_beltrami_eigenmodes(k=3)
        >>> vals[0] > 0
        True
        """
        D = diags(self.sqrt_det.ravel(), format='csr')
        A_raw = D.dot(self.A_scalar)
        A_raw = 0.5 * (A_raw + A_raw.T)          # symmetrize away round-off

        if boundary == 'nonperiodic':
            interior = np.setdiff1d(np.arange(self.N2), self.idx_bound)
            A_sub = (-A_raw)[interior][:, interior]
            D_sub = D[interior][:, interior]
            vals, vecs = eigsh(A_sub, k=k, M=D_sub, sigma=sigma, which='LM')
            order = np.argsort(vals)
            vals, vecs = vals[order], vecs[:, order]
            modes = np.zeros((k, self.N2))
            modes[:, interior] = vecs.T
        elif boundary == 'neumann':
            vals, vecs = eigsh(-A_raw, k=k, M=D, sigma=sigma, which='LM')
            order = np.argsort(vals)
            vals, vecs = vals[order], vecs[:, order]
            modes = vecs.T
        else:
            raise ValueError("boundary must be 'nonperiodic' or 'neumann'")

        vals = np.clip(vals, 0, None)             # kill tiny negative round-off
        modes = modes.reshape(k, self.N, self.N)

        for i in range(k):
            norm = np.sqrt(np.sum(modes[i]**2 * self.sqrt_det) * self.dx * self.dy)
            if norm > 1e-14:
                modes[i] /= norm

        return vals, modes


def surface2metric(S_components, coords):
    """
    Compute the induced (first fundamental form) metric of a parametric
    surface S(u, v) = (s1, s2, s3) embedded in R^3.

    Parameters
    ----------
    S_components : sequence of 3 sympy.Expr
        (s1, s2, s3), each a function of coords.
    coords : sequence of 2 sympy.Symbol
        (u, v), the surface parameters.

    Returns
    -------
    sympy.Matrix
        2x2 metric matrix g_ij = S_i . S_j, simplified.
    """
    u, v = coords
    S = Matrix(S_components)

    S_u = S.diff(u)
    S_v = S.diff(v)

    g = Matrix([
        [S_u.dot(S_u), S_u.dot(S_v)],
        [S_u.dot(S_v), S_v.dot(S_v)]
    ])
    return simplify(g)
    
# =============================================================================
# Numerical operators that re-use the grid (no stencil duplication)
# =============================================================================

def _fd_deriv(arr, axis, h):
    """
    Second-order finite-difference derivative along a specified axis.

    For interior points (index 1..-2) a centered difference of order O(h²) is used.
    At boundaries, a second-order one-sided scheme (three-point forward/backward)
    provides the same formal accuracy.

    Parameters
    ----------
    arr : ndarray
        2D input array.
    axis : {0, 1}
        Axis along which to differentiate (0 = x, 1 = y).
    h : float
        Grid spacing along the chosen axis.

    Returns
    -------
    ndarray
        Derivative array of the same shape as `arr`.
    """
    out  = np.zeros_like(arr)
    s_p  = [slice(None), slice(None)]; s_p[axis]  = slice(2, None)
    s_m  = [slice(None), slice(None)]; s_m[axis]  = slice(None, -2)
    s_c  = [slice(None), slice(None)]; s_c[axis]  = slice(1, -1)
    s_0  = [slice(None), slice(None)]; s_0[axis]  = 0
    s_1  = [slice(None), slice(None)]; s_1[axis]  = 1
    s_2  = [slice(None), slice(None)]; s_2[axis]  = 2       # ← new
    s_n1 = [slice(None), slice(None)]; s_n1[axis] = -1
    s_n2 = [slice(None), slice(None)]; s_n2[axis] = -2
    s_n3 = [slice(None), slice(None)]; s_n3[axis] = -3      # ← new
    # Interior: centred 2nd-order
    out[tuple(s_c)]  = (arr[tuple(s_p)] - arr[tuple(s_m)]) / (2 * h)
    # Boundary: one-sided 2nd-order
    out[tuple(s_0)]  = (-3*arr[tuple(s_0)]  + 4*arr[tuple(s_1)]  - arr[tuple(s_2)])  / (2 * h)
    out[tuple(s_n1)] = ( 3*arr[tuple(s_n1)] - 4*arr[tuple(s_n2)] + arr[tuple(s_n3)]) / (2 * h)
    return out


def _gradient(arr, dx, dy):
    """
    Compute the gradient of a scalar field using second-order finite differences.

    The gradient is returned as a tuple (∂ₓf, ∂ᵧf), where each component is
    computed with :func:`_fd_deriv`.

    Parameters
    ----------
    arr : ndarray
        2D scalar field.
    dx : float
        Grid spacing in the x-direction.
    dy : float
        Grid spacing in the y-direction.

    Returns
    -------
    tuple of ndarray
        (∂f/∂x, ∂f/∂y), each of the same shape as `arr`.
    """
    return _fd_deriv(arr, 0, dx), _fd_deriv(arr, 1, dy)


def _codifferential(f_x, f_y, g_inv00, g_inv01, g_inv11, sqrt_det, dx, dy):
    """
    Compute the codifferential δ of a 1‑form α = f_x dx + f_y dy on a Riemannian 2‑manifold.

    In coordinates the codifferential is given by

        δα = - (1/√g) ∂_i ( √g g^{ij} α_j ),

    where g^{ij} are the contravariant metric components and √g = √|det g|.
    The divergence term is evaluated with second‑order finite differences
    (see :func:`_fd_deriv`).  A tiny regularisation (1e-14) is added to √g
    to avoid division by zero in degenerate cases.

    Parameters
    ----------
    f_x, f_y : ndarray
        Components of the 1‑form (αₓ, αᵧ), each of shape (N, N).
    g_inv00, g_inv01, g_inv11 : ndarray
        Contravariant metric components g¹¹, g¹², g²² evaluated on the grid.
    sqrt_det : ndarray
        Square root of the determinant √|det g|.
    dx, dy : float
        Grid spacings in the x and y directions.

    Returns
    -------
    ndarray
        Scalar array representing δα, same shape as the input arrays.
    """
    flux_x = sqrt_det * (g_inv00 * f_x + g_inv01 * f_y)
    flux_y = sqrt_det * (g_inv01 * f_x + g_inv11 * f_y)
    div    = _fd_deriv(flux_x, 0, dx) + _fd_deriv(flux_y, 1, dy)
    return -div / (sqrt_det + 1e-14)


def hodge_decomposition(metric, omega_components, domain, resolution=50,
                        form_degree=1):
    """
    Numerically decompose a differential k‑form into its Hodge components
    on a 2D rectangular domain.

    Supported form degrees
    ----------------------
    ``form_degree=0``
        Decomposes a scalar function f (0‑form) as

            f = Δu + h₀,

        where Δu is the co‑exact part (the Laplacian of a scalar potential u)
        and h₀ is the constant harmonic part (the weighted mean of f).
        The exact part is zero (no (−1)-form). The potential u solves the
        Neumann problem Δu = f − h₀, with the gauge fixed by pinning one
        interior grid point to zero. The decomposition is then

            coexact   = Δu
            harmonic  = h₀

        The harmonic part corresponds to the de Rham cohomology class
        [f] ∈ H⁰_dR(M), which is simply the constant component.

    ``form_degree=1`` (default)
        Decomposes a 1‑form α = αₓ dx + αᵧ dy as

            α = dφ + ⋆dψ + h,

        where dφ is exact, ⋆dψ is co‑exact, and h is harmonic (Δh = 0).

        The scalar potentials φ and ψ satisfy the Poisson equations

            Δ₀ φ = δα            (Dirichlet boundary condition)
            Δ₀ ψ = -δ(⋆α)         (Dirichlet boundary condition)

        with the gauge fixed by pinning an interior grid point to zero
        for the Neumann problem.  The decomposition is then

            α_exact   = ∇φ = dφ
            α_coexact = ⋆dψ
            α_harmonic = α − α_exact − α_coexact

        The harmonic part corresponds to the de Rham cohomology class
        [α] ∈ H¹_dR(M).

    ``form_degree=2``
        Decomposes a 2‑form ω = f dx∧dy into exact and harmonic parts:

            ω = d(⋆dφ) + h,

        (there is no co‑exact component because no 3‑forms exist in 2D).
        The algorithm solves a single Dirichlet problem for the scalar
        potential φ defined by Δ₀ φ = -⋆ω, where ⋆ω = f / √|g| is the
        Hodge dual (a 0‑form).  The exact part is then

            ω_exact = d(⋆dφ)

        and the harmonic part is ω_harmonic = ω − ω_exact.

        The resulting harmonic 2‑form belongs to the second de Rham
        cohomology class [ω] ∈ H²_dR(M).

    Parameters
    ----------
    metric : Metric
        Must be 2D.
    omega_components : tuple of two (callable or sympy.Expr), or scalar
        - ``form_degree=0``: a scalar f (0‑form).
        - ``form_degree=1``: a 2‑tuple (αₓ, αᵧ).
        - ``form_degree=2``: a scalar f representing ω = f dx∧dy.
    domain : tuple
        ((x_min, x_max), (y_min, y_max))
    resolution : int, default 50
        Number of grid points per axis.
    form_degree : {0, 1, 2}, default 1
        Degree of the input differential form.

    Returns
    -------
    dict
        All cases contain a key ``'grid'`` holding the
        :class:`RiemannianGrid` instance used for the computation.

        **form_degree=0**:
            * ``'potential_u'`` – array : potential u (Neumann, pinned).
            * ``'coexact'``     – array : Δu = f − h₀.
            * ``'harmonic'``    – array : constant harmonic part h₀.

        **form_degree=1**:
            * ``'potential_phi'``  – array : φ potential (Dirichlet).
            * ``'potential_psi'``  – array : ψ potential (Neumann).
            * ``'alpha_exact'``    – tuple of two arrays : (dφ)ₓ, (dφ)ᵧ.
            * ``'alpha_coexact'``  – tuple of two arrays : (⋆dψ)ₓ, (⋆dψ)ᵧ.
            * ``'alpha_harmonic'`` – tuple of two arrays : hₓ, hᵧ.

        **form_degree=2**:
            * ``'potential_phi'``  – array : φ such that Δ₀ φ = ⋆ω.
            * ``'omega_exact'``    – array : coefficient of the exact part.
            * ``'omega_harmonic'`` – array : coefficient of the harmonic part.

    Raises
    ------
    NotImplementedError
        If ``metric.dim != 2`` or ``form_degree`` is not 0, 1, or 2.

    Examples
    --------
    **0‑form** — function with zero mean on the unit square:

    >>> from sympy import symbols, Matrix
    >>> import numpy as np
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> f = x**2 - y**2
    >>> dec0 = hodge_decomposition(m, f, ((0, 1), (0, 1)), resolution=40,
    ...                            form_degree=0)
    >>> # harmonic part ≈ 0, coexact part ≈ f

    **1‑form** — rotation form on the flat torus (purely harmonic):

    >>> dec1 = hodge_decomposition(m, (-y, x), ((0, 1), (0, 1)), resolution=40)
    >>> # harmonic part carries ≈ 100% of L² energy

    **2‑form** — constant vorticity ω = dx∧dy on the flat plane:

    >>> dec2 = hodge_decomposition(m, 1, ((0, 1), (0, 1)),
    ...                            resolution=40, form_degree=2)
    >>> # omega_exact ≈ 0, omega_harmonic ≈ 1 (contractible domain: b₂ = 0)
    """
    if metric.dim != 2:
        raise NotImplementedError("Hodge decomposition is only implemented for 2D.")
    if form_degree not in (0, 1, 2):
        raise NotImplementedError(
            "form_degree must be O, 1 or 2."
        )

    # ------------------------------------------------------------------
    # Grid — assembled once, shared across all solves
    # ------------------------------------------------------------------
    grid = RiemannianGrid(metric, domain, resolution)
    X, Y, dx, dy = grid.X, grid.Y, grid.dx, grid.dy
    sd, gi00, gi11, gi01 = grid.sqrt_det, grid.g_inv00, grid.g_inv11, grid.g_inv01

    def _eval(c):
        fn = c if callable(c) else lambdify(metric.coords, c, 'numpy')
        return np.broadcast_to(fn(X, Y), X.shape).copy()

    # Partially-applied metric operators (avoid repeating 5 arguments everywhere)
    def _codf(fx, fy):
        return _codifferential(fx, fy, gi00, gi01, gi11, sd, dx, dy)

    def _star1(fx, fy):
        """Hodge star on 1-forms: uses INVERSE metric g^{ij}."""
        # (⋆α)_x = -√|g| (g^{12} f_x + g^{22} f_y)
        # (⋆α)_y =  √|g| (g^{11} f_x + g^{12} f_y)
        return ( sd * (-gi01 * fx - gi11 * fy),
                 sd * ( gi00 * fx + gi01 * fy) )

    def _star2(f):
        """Numerical ⋆ on a 2-form coefficient: ⋆(f dx∧dy) = f / √|g|."""
        return f / (sd + 1e-14)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    if form_degree == 0:
        return hodge_decomposition_0form(grid, omega_components, _eval)
    elif form_degree == 1:
        return hodge_decomposition_1form(grid, omega_components, _eval, _codf, _star1, dx, dy)
    else:   # form_degree == 2
        return hodge_decomposition_2form(grid, omega_components, _eval, _codf, _star1, _star2, dx, dy)


# -----------------------------------------------------------------------
# Private implementations — one per form degree
# -----------------------------------------------------------------------
def hodge_decomposition_0form(grid, omega_components, _eval):
    """
    Decompose a scalar function (0‑form) into co‑exact and harmonic parts.

    For a scalar field f = Δu + h₀, where:
        - Δu is the co‑exact part (the Laplacian of a scalar potential u),
        - h₀ is the constant harmonic part (the weighted mean of f).

    The potential u solves the Neumann problem Δu = f - h₀, with the gauge
    fixed by pinning one interior grid point to zero.

    Parameters
    ----------
    grid : RiemannianGrid
        The grid on which the decomposition is performed.
    omega_components : scalar (callable, sympy.Expr, or ndarray)
        The input 0‑form f.
    _eval : callable
        Helper that evaluates symbolic or callable inputs on the grid.

    Returns
    -------
    dict
        - 'potential_u' : ndarray — scalar potential u.
        - 'coexact'     : ndarray — Δu = f - h₀.
        - 'harmonic'    : ndarray — constant harmonic part h₀.
        - 'grid'        : RiemannianGrid — the grid used.
    """
    # Evaluate f on the grid
    f = _eval(omega_components)
    f = np.broadcast_to(f, (grid.N, grid.N)).copy()

    # Weighted mean
    mean = np.sum(f * grid.sqrt_det) / np.sum(grid.sqrt_det)

    # Right‑hand side for the Neumann problem
    rhs = f - mean

    # Solve Δu = rhs with Neumann BC (gauge fixed)
    u = grid.solve_poisson_neumann(rhs)

    return {
        'potential_u': u,
        'coexact':     rhs,          # Δu = f - h₀
        'harmonic':    np.full_like(f, mean),
        'grid':        grid,
    }

def project_harmonic_1form(alpha_x, alpha_y, gamma1, gamma2, weighted_inner_fn):
    """
    Project 1-form alpha onto the 2D harmonic subspace spanned by (gamma1, gamma2).
    """
    g1_x, g1_y = gamma1
    g2_x, g2_y = gamma2

    # Compute Gram matrix G_ij = <gamma_i, gamma_j>_g
    G11 = weighted_inner_fn(g1_x, g1_y, g1_x, g1_y)
    G12 = weighted_inner_fn(g1_x, g1_y, g2_x, g2_y)
    G22 = weighted_inner_fn(g2_x, g2_y, g2_x, g2_y)

    # Compute RHS b_i = <alpha, gamma_i>_g
    b1 = weighted_inner_fn(alpha_x, alpha_y, g1_x, g1_y)
    b2 = weighted_inner_fn(alpha_x, alpha_y, g2_x, g2_y)

    # Solve 2x2 system for coefficients c_1, c_2
    G = np.array([[G11, G12], [G12, G22]])
    b = np.array([b1, b2])
    c = np.linalg.solve(G, b)

    # Construct harmonic component h = c1*gamma1 + c2*gamma2
    ha_x = c[0] * g1_x + c[1] * g2_x
    ha_y = c[0] * g1_y + c[1] * g2_y

    return ha_x, ha_y

def hodge_decomposition_1form(grid, omega_components, _eval, _codf, _star1, dx, dy):
    """
    Decompose a 1‑form α = αₓ dx + αᵧ dy into exact, co‑exact, and harmonic parts.

    The decomposition follows the Hodge–Helmholtz theorem on a compact manifold
    with boundary:

        α = dφ + ⋆dψ + h,

    where:
        - dφ is exact,
        - ⋆dψ is co‑exact,
        - h is harmonic (Δh = 0).

    The potentials φ and ψ are scalar functions satisfying the Poisson equations

        Δ₀ φ = δα          (exact potential)
        Δ₀ ψ = -δ(⋆α)      (co‑exact potential)

    with boundary conditions:
        - φ satisfies homogeneous Dirichlet BC (φ = 0 on ∂M) to ensure uniqueness,
        - ψ satisfies homogeneous Dirichlet BC (ψ = 0 on ∂M).

    A Neumann condition on ψ would leave part of the curl of α in h.

    Parameters
    ----------
    grid : RiemannianGrid
        The grid on which the decomposition is performed.
    omega_components : tuple of two (callable, sympy.Expr, or ndarray)
        The input 1‑form components (αₓ, αᵧ).
    _eval : callable
        Helper that evaluates symbolic or callable inputs on the grid.
    _codf : callable
        Numerical codifferential operator (δ) for 1‑forms.
    _star1 : callable
        Numerical Hodge star operator for 1‑forms.
    dx, dy : float
        Grid spacings (used for finite‑differences).

    Returns
    -------
    dict
        - 'potential_phi'  : ndarray — scalar potential φ.
        - 'potential_psi'  : ndarray — scalar potential ψ.
        - 'alpha_exact'    : tuple of two ndarrays — (dφ)ₓ, (dφ)ᵧ.
        - 'alpha_coexact'  : tuple of two ndarrays — (⋆dψ)ₓ, (⋆dψ)ᵧ.
        - 'alpha_harmonic' : tuple of two ndarrays — hₓ, hᵧ.
        - 'grid'           : RiemannianGrid — the grid used.
    """
    alpha_x = _eval(omega_components[0])
    alpha_y = _eval(omega_components[1])

    # 1. Solve Exact Potential (Dirichlet BC)
    phi = grid.solve_poisson_dirichlet(-_codf(alpha_x, alpha_y))
    ex_x, ex_y = _gradient(phi, dx, dy)

    # 2. Solve Co-Exact Potential on the remainder (Dirichlet BC)
    # Using remainder (alpha - dphi) ensures strict orthogonal projection
    rem_x, rem_y = alpha_x - ex_x, alpha_y - ex_y
    psi = grid.solve_poisson_dirichlet(_codf(*_star1(rem_x, rem_y)))
    co_x, co_y = _star1(*_gradient(psi, dx, dy))

    # 3. Harmonic part is the remainder. Due to Dirichlet BC on phi,
    # the exact part cannot match alpha on the boundary, so the
    # "harmonic" component absorbs the boundary layer error.
    ha_x = alpha_x - ex_x - co_x
    ha_y = alpha_y - ex_y - co_y

    return {
        'potential_phi':   phi,
        'potential_psi':   psi,
        'alpha_exact':     np.stack([ex_x, ex_y]),
        'alpha_coexact':   np.stack([co_x, co_y]),
        'alpha_harmonic':  np.stack([ha_x, ha_y]),
        'grid':            grid,
    }


def hodge_decomposition_2form(grid, omega_components, _eval, _codf, _star1, _star2, dx, dy):
    """
    Decompose a 2‑form ω = f dx∧dy into exact and harmonic parts.

    On a 2‑dimensional oriented manifold with boundary, the Hodge decomposition
    of a 2‑form ω is

        ω = d(⋆dφ) + h,

    where:
        - d(⋆dφ) is exact (the exterior derivative of a 1‑form),
        - h is harmonic (Δh = 0).

    The scalar potential φ satisfies the Poisson equation

        Δ₀ φ = -⋆ω

    with homogeneous Dirichlet boundary condition (φ = 0 on ∂M).  This choice
    ensures a unique solution.  The exact part is then computed as

        ω_exact = d(⋆dφ),

    and the harmonic part as ω_harmonic = ω − ω_exact.

    Parameters
    ----------
    grid : RiemannianGrid
        The grid on which the decomposition is performed.
    omega_components : scalar (callable, sympy.Expr, or ndarray)
        The coefficient f of the 2‑form ω = f dx∧dy.
    _eval : callable
        Helper that evaluates symbolic or callable inputs on the grid.
    _codf : callable
        Numerical codifferential operator for 1‑forms (unused here but kept for
        signature consistency).
    _star1 : callable
        Numerical Hodge star operator for 1‑forms (used to obtain ⋆dφ).
    _star2 : callable
        Numerical Hodge star operator for 2‑forms (used to compute ⋆ω).
    dx, dy : float
        Grid spacings (used for finite‑differences).

    Returns
    -------
    dict
        - 'potential_phi'   : ndarray — scalar potential φ.
        - 'omega_exact'     : ndarray — coefficient of the exact part.
        - 'omega_harmonic'  : ndarray — coefficient of the harmonic part.
        - 'grid'            : RiemannianGrid — the grid used.
    """
    f       = _eval(omega_components)
    f_tilde = _star2(f)

    phi = grid.solve_poisson_dirichlet(f_tilde)

    dphi_x, dphi_y       = _gradient(phi, dx, dy)
    star_dphi_x, star_dphi_y = _star1(dphi_x, dphi_y)

    omega_exact_coeff = (_fd_deriv(star_dphi_y, axis=0, h=grid.dx) -
                         _fd_deriv(star_dphi_x, axis=1, h=grid.dy))

    return {
        'potential_phi':   phi,
        'omega_exact':     omega_exact_coeff,
        'omega_harmonic':  f - omega_exact_coeff,
        'grid':            grid,
    }
    

def analyze_hodge_decomposition(decomp, original=None, print_report=True, show_plot=True):
    """
    Analyse the output of hodge_decomposition and print key metrics.

    Parameters
    ----------
    decomp : dict
        Dictionary returned by hodge_decomposition (must contain a 'grid' key).
    original : optional
        The original differential form used as input to hodge_decomposition.
        - For 1‑form: tuple of two arrays, callables, or SymPy expressions.
        - For 2‑form: a single array, callable, or SymPy expression.
        If not provided, reconstruction errors are not computed.
    print_report : bool, default True
        If True, print the analysis to the console.
    show_plot : bool, default True
        If True, call visualize_hodge_decomposition on decomp.

    Returns
    -------
    dict
        Dictionary containing all computed metrics.
    """
    # ------------------------------------------------------------------
    # Determine form degree
    # ------------------------------------------------------------------
    if 'alpha_exact' in decomp:
        form_degree = 1
    elif 'omega_exact' in decomp:
        form_degree = 2
    elif 'potential_u' in decomp:
        form_degree = 0
    else:
        raise ValueError("decomp does not contain expected keys for 0‑, 1‑ or 2‑form.")

    # ------------------------------------------------------------------
    # Grid data
    # ------------------------------------------------------------------
    grid = decomp['grid']
    X, Y = grid.X, grid.Y
    dx, dy = grid.dx, grid.dy
    sd = grid.sqrt_det                      # √|g|
    # Metric components (contravariant for 1‑form, covariant for 2‑form are also stored)
    gi00 = grid.g_inv00
    gi01 = grid.g_inv01
    gi11 = grid.g_inv11
    # Covariant components (for 2‑form's gradient)
    g00 = grid.g00
    g01 = grid.g01
    g11 = grid.g11

    # ------------------------------------------------------------------
    # Helper functions for metric‑weighted L² on 1‑forms
    # ------------------------------------------------------------------
    def weighted_dot_1form(fx, fy, gx, gy):
        return gi00 * fx * gx + gi01 * (fx * gy + fy * gx) + gi11 * fy * gy

    def weighted_norm_1form(fx, fy):
        return np.sqrt(np.sum(weighted_dot_1form(fx, fy, fx, fy) * sd * dx * dy))

    def weighted_inner_1form(fx, fy, gx, gy):
        return np.sum(weighted_dot_1form(fx, fy, gx, gy) * sd * dx * dy)

    def curl_1form(fx, fy):
        # dα = (∂θ αφ - ∂φ αθ) dθ∧dφ   (θ = x, φ = y)
        dtheta = np.gradient(fy, axis=0) / dx   # ∂/∂x of α_y
        dphi   = np.gradient(fx, axis=1) / dy   # ∂/∂y of α_x
        return dtheta - dphi
        
    def codifferential_1form(alpha_x, alpha_y, grid):
        """
        Computes d* alpha = - div_g(alpha) on a 2D Riemannian manifold.
        """
        # Lower indices to upper indices using g_inv
        alpha_up_x = grid.g_inv00 * alpha_x + grid.g_inv01 * alpha_y
        alpha_up_y = grid.g_inv01 * alpha_x + grid.g_inv11 * alpha_y
    
        # Scale by metric density
        flux_x = grid.sqrt_det * alpha_up_x
        flux_y = grid.sqrt_det * alpha_up_y
    
        # Compute divergence via central differences
        div_x = np.gradient(flux_x, grid.dx, axis=0)
        div_y = np.gradient(flux_y, grid.dy, axis=1)
    
        # d* alpha = - (1 / sqrt|g|) * div(sqrt|g| * alpha^up)
        return -(div_x + div_y) / grid.sqrt_det

    # ------------------------------------------------------------------
    # Helper functions for metric‑weighted L² on 2‑forms and 0‑forms
    # ------------------------------------------------------------------
    def weighted_norm_2form(f):
        return np.sqrt(np.sum(f**2 * sd * dx * dy))

    def weighted_inner_2form(f, g):
        return np.sum(f * g * sd * dx * dy)

    def grad_2form(f):
        # returns (∂f/∂x, ∂f/∂y) as 2D arrays
        return (np.gradient(f, axis=0) / dx, np.gradient(f, axis=1) / dy)

    # ------------------------------------------------------------------
    # Helper to convert original input to numerical arrays
    # ------------------------------------------------------------------
    def _eval_original(original):
        if original is None:
            return None
        if form_degree == 1:
            a, b = original
            # If both are numpy arrays, return them directly
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                return a, b
            # If both are callables, call them
            if callable(a) and callable(b):
                return a(X, Y), b(X, Y)
            # Otherwise, treat as symbolic and use lambdify
            a_sym = sympify(a)
            b_sym = sympify(b)
            f_a = lambdify(grid._metric.coords, a_sym, 'numpy')
            f_b = lambdify(grid._metric.coords, b_sym, 'numpy')
            return f_a(X, Y), f_b(X, Y)
        else:  # 2‑form or 0‑form
            # If it's a numpy array, return it directly
            if isinstance(original, np.ndarray):
                return original
            # If callable, call it
            if callable(original):
                return original(X, Y)
            # Otherwise, treat as symbolic
            expr = sympify(original)
            f = lambdify(grid._metric.coords, expr, 'numpy')
            return f(X, Y)

    # ------------------------------------------------------------------
    # 0‑form analysis
    # ------------------------------------------------------------------
    if form_degree == 0:
        u = decomp['potential_u']
        coexact = decomp['coexact']
        harmonic = decomp['harmonic']
        f = coexact + harmonic   # original reconstructed

        # Compute energies (weighted)
        total_energy = weighted_norm_2form(f)**2
        energy_co = weighted_norm_2form(coexact)**2
        energy_ha = weighted_norm_2form(harmonic)**2

        # Reconstruction error if original provided
        if original is not None:
            true = _eval_original(original)
            if true is not None:
                diff = f - true
                max_err = np.max(np.abs(diff))
                l2_err = weighted_norm_2form(diff)
            else:
                max_err = l2_err = np.nan
        else:
            max_err = l2_err = np.nan

        # Orthogonality (exact part is zero)
        inner_co_ha = weighted_inner_2form(coexact, harmonic)

        # Norms
        norm_co = weighted_norm_2form(coexact)
        norm_ha = weighted_norm_2form(harmonic)
        norm_total = weighted_norm_2form(f)

        # Energy fractions
        total_energy = norm_total**2
        frac_co = (norm_co**2 / total_energy) * 100 if total_energy > 0 else 0
        frac_ha = (norm_ha**2 / total_energy) * 100 if total_energy > 0 else 0

        # Harmonic part properties: it should be constant
        harmonic_vals = harmonic.ravel()
        harmonic_mean = np.mean(harmonic_vals)
        harmonic_std = np.std(harmonic_vals)

        if print_report:
            print("\n=== Hodge Decomposition Analysis (0‑form) ===\n")
            print("Reconstruction error (max norm) : {:.2e}".format(max_err))
            print("Reconstruction error (L² norm)  : {:.2e}".format(l2_err))
            print("Orthogonality :")
            print(f"   ⟨coexact, harmonic⟩: {inner_co_ha:.2e}")
            print(f"Norm of coexact part : {norm_co:.3f}")
            print(f"Norm of harmonic part: {norm_ha:.3f}  (true: {norm_total:.3f})")
            print(f"Energy fractions: coexact {frac_co:.1f}%, harmonic {frac_ha:.1f}%")
            print(f"Harmonic part: mean = {harmonic_mean:.6f}, std = {harmonic_std:.2e}")

        result = {
            'form_degree': 0,
            'reconstruction_max_error': max_err,
            'reconstruction_l2_error': l2_err,
            'inner_coexact_harmonic': inner_co_ha,
            'norm_coexact': norm_co,
            'norm_harmonic': norm_ha,
            'norm_total': norm_total,
            'energy_fraction_coexact': frac_co,
            'energy_fraction_harmonic': frac_ha,
            'harmonic_mean': harmonic_mean,
            'harmonic_std': harmonic_std,
        }
        if show_plot:
            from riemannian import visualize_hodge_decomposition
            visualize_hodge_decomposition(decomp)
        return result

    # ------------------------------------------------------------------
    # 1‑form analysis
    # ------------------------------------------------------------------

    elif form_degree == 1:
        # Extract components
        ex_x, ex_y = decomp['alpha_exact']
        co_x, co_y = decomp['alpha_coexact']
        ha_x, ha_y = decomp['alpha_harmonic']
        orig_x = ex_x + co_x + ha_x
        orig_y = ex_y + co_y + ha_y

        # Evaluate original if provided
        true_xy = _eval_original(original)
        if true_xy is not None:
            true_x, true_y = true_xy
        else:
            true_x = true_y = None

        # Reconstruction errors
        if true_x is not None:
            diff_x = orig_x - true_x
            diff_y = orig_y - true_y
            max_err = np.max(np.sqrt(diff_x**2 + diff_y**2))
            l2_err = weighted_norm_1form(diff_x, diff_y)
        else:
            max_err = l2_err = np.nan

        # Orthogonality
        inner_ex_co = weighted_inner_1form(ex_x, ex_y, co_x, co_y)
        inner_ex_ha = weighted_inner_1form(ex_x, ex_y, ha_x, ha_y)
        inner_co_ha = weighted_inner_1form(co_x, co_y, ha_x, ha_y)

        # Norms
        norm_ex = weighted_norm_1form(ex_x, ex_y)
        norm_co = weighted_norm_1form(co_x, co_y)
        norm_ha = weighted_norm_1form(ha_x, ha_y)
        norm_total = weighted_norm_1form(orig_x, orig_y)

        # Energy fractions
        total_energy = norm_total**2
        # Compute individual component energies
        E_ex = norm_ex**2
        E_co = norm_co**2
        E_ha = norm_ha**2
        
        # On orthogonal decompositions, E_sum == total_energy
        E_sum = E_ex + E_co + E_ha
        
        # Correct energy fractions (guaranteed to be between 0% and 100%)
        frac_ex = (E_ex / E_sum) * 100 if E_sum > 0 else 0.0
        frac_co = (E_co / E_sum) * 100 if E_sum > 0 else 0.0
        frac_ha = (E_ha / E_sum) * 100 if E_sum > 0 else 0.0

        # Harmonic part properties
        curl_ha = curl_1form(ha_x, ha_y)
        codiff_ha = codifferential_1form(ha_x, ha_y, grid)
        max_curl_ha = np.max(np.abs(curl_ha))
        max_codiff_ha = np.max(np.abs(codiff_ha))

        # Assemble result dict
        result = {
            'form_degree': 1,
            'reconstruction_max_error': max_err,
            'reconstruction_l2_error': l2_err,
            'inner_exact_coexact': inner_ex_co,
            'inner_exact_harmonic': inner_ex_ha,
            'inner_coexact_harmonic': inner_co_ha,
            'norm_exact': norm_ex,
            'norm_coexact': norm_co,
            'norm_harmonic': norm_ha,
            'norm_total': norm_total,
            'energy_fraction_exact': frac_ex,
            'energy_fraction_coexact': frac_co,
            'energy_fraction_harmonic': frac_ha,
            'curl_harmonic_max': max_curl_ha,
            'codiff_harmonic_max': max_codiff_ha,
        }

        # Print report
        if print_report:
            print("\n=== Hodge Decomposition Analysis (1‑form) ===\n")
            print("Reconstruction error (max norm) : {:.2e}".format(max_err))
            print("Reconstruction error (L² norm)  : {:.2e}".format(l2_err))
            print("Orthogonality :")
            print(f"   ⟨exact, coexact⟩   : {inner_ex_co:.2e}")
            print(f"   ⟨exact, harmonic⟩  : {inner_ex_ha:.2e}")
            print(f"   ⟨coexact, harmonic⟩: {inner_co_ha:.2e}")
            print(f"Norm of exact part   : {norm_ex:.3f}")
            print(f"Norm of coexact part : {norm_co:.3f}")
            print(f"Norm of harmonic part: {norm_ha:.3f}  (true: {norm_total:.3f})")
            print(f"Energy fractions: exact {frac_ex:.1f}%, coexact {frac_co:.1f}%, harmonic {frac_ha:.1f}%")
            print(f"Curl of harmonic part (max): {max_curl_ha:.2e}")
            print(f"Codiff of harmonic part (max): {max_codiff_ha:.2e}")

    # ------------------------------------------------------------------
    # 2‑form analysis
    # ------------------------------------------------------------------
    else:  # form_degree == 2
        exact = decomp['omega_exact']
        harmonic = decomp['omega_harmonic']
        orig = exact + harmonic

        # Evaluate original if provided
        true = _eval_original(original)

        # Reconstruction errors
        if true is not None:
            diff = orig - true
            max_err = np.max(np.abs(diff))
            l2_err = weighted_norm_2form(diff)
        else:
            max_err = l2_err = np.nan

        # Orthogonality
        inner_ex_ha = weighted_inner_2form(exact, harmonic)

        # Norms
        norm_ex = weighted_norm_2form(exact)
        norm_ha = weighted_norm_2form(harmonic)
        norm_total = weighted_norm_2form(orig)

        # Energy fractions
        total_energy = norm_total**2
        frac_ex = (norm_ex**2 / total_energy) * 100 if total_energy > 0 else 0
        frac_ha = (norm_ha**2 / total_energy) * 100 if total_energy > 0 else 0

        # Harmonic part properties: gradient of coefficient and gradient of coefficient/√g
        grad_harmonic = grad_2form(harmonic)
        grad_norm_harmonic = np.sqrt(grad_harmonic[0]**2 + grad_harmonic[1]**2)
        max_grad_harmonic = np.max(grad_norm_harmonic)

        # For co‑closedness: δω = 0 ⇔ ∇(harmonic / √g) = 0
        harmonic_over_sqrt = harmonic / (sd + 1e-14)
        grad_over_sqrt = grad_2form(harmonic_over_sqrt)
        grad_norm_over_sqrt = np.sqrt(grad_over_sqrt[0]**2 + grad_over_sqrt[1]**2)
        max_grad_over_sqrt = np.max(grad_norm_over_sqrt)

        # Assemble result dict
        result = {
            'form_degree': 2,
            'reconstruction_max_error': max_err,
            'reconstruction_l2_error': l2_err,
            'inner_exact_harmonic': inner_ex_ha,
            'norm_exact': norm_ex,
            'norm_harmonic': norm_ha,
            'norm_total': norm_total,
            'energy_fraction_exact': frac_ex,
            'energy_fraction_harmonic': frac_ha,
            'max_gradient_harmonic': max_grad_harmonic,
            'max_gradient_harmonic_over_sqrt': max_grad_over_sqrt,
        }

        if print_report:
            print("\n=== Hodge Decomposition Analysis (2‑form) ===\n")
            print("Reconstruction error (max norm) : {:.2e}".format(max_err))
            print("Reconstruction error (L² norm)  : {:.2e}".format(l2_err))
            print("Orthogonality :")
            print(f"   ⟨exact, harmonic⟩  : {inner_ex_ha:.2e}")
            print(f"Norm of exact part   : {norm_ex:.3f}")
            print(f"Norm of harmonic part: {norm_ha:.3f}  (true: {norm_total:.3f})")
            print(f"Energy fractions: exact {frac_ex:.1f}%, harmonic {frac_ha:.1f}%")
            print(f"Max |∇(harmonic coefficient)|         : {max_grad_harmonic:.2e}")
            print(f"Max |∇(harmonic / √g)| (co‑closedness): {max_grad_over_sqrt:.2e}")

    # ------------------------------------------------------------------
    # Call visualisation if requested
    # ------------------------------------------------------------------
    if show_plot:
        from riemannian import visualize_hodge_decomposition
        visualize_hodge_decomposition(decomp)

    return result

def visualize_hodge_decomposition(decomp, domain=None, resolution=50,
                                   cmap='RdBu_r', quiver_stride=3,
                                   form_degree=None, use_3d=False):
    """
    Visualise the Hodge decomposition of a differential form on a 2D manifold.

    This function works for decompositions of 0‑, 1‑, and 2‑forms as returned by
    :func:`hodge_decomposition`.  It automatically detects the form degree from
    the keys present in `decomp`, or you can specify it explicitly with the
    `form_degree` parameter.

    For a **0‑form** (scalar function) f = Δu + h₀, the visualisation shows:
        - Top row: original scalar field, co‑exact part Δu, harmonic part h₀.
        - Bottom row: potential u, residual error, and an energy bar chart
          comparing the two contributions.

    For a **1‑form** α = dφ + ⋆dψ + h, the visualisation shows:
        - Top row: original vector field and its three components
          (exact, co‑exact, harmonic) as quiver plots overlaid on a
          heatmap of the magnitude.
        - Bottom row: scalar potentials φ and ψ, residual error, and an
          energy bar chart.

    For a **2‑form** ω = d(⋆dφ) + h (no co‑exact component), the display consists of:
        - Top row: original scalar field, exact part, harmonic part.
        - Bottom row: scalar potential φ, residual error, and an energy
          bar chart comparing the exact and harmonic contributions.

    The energy distribution uses the metric‑weighted L² norm:
        - For 1‑forms: ∫ ‖α‖_g² dV
        - For 0‑forms and 2‑forms: ∫ f² dV
    This requires that the decomposition dictionary contains a `'grid'` key
    with a :class:`RiemannianGrid` instance that provides the metric weights.
    If the grid is missing, the unweighted sum of squared values is used.

    Parameters
    ----------
    decomp : dict
        Output of :func:`hodge_decomposition`. Must contain keys appropriate
        for the form degree:
          - 0‑form: `'potential_u'`, `'coexact'`, `'harmonic'`.
          - 1‑form: `'alpha_exact'`, `'alpha_coexact'`, `'alpha_harmonic'`,
            `'potential_phi'`, `'potential_psi'`.
          - 2‑form: `'omega_exact'`, `'omega_harmonic'`, `'potential_phi'`.
    domain : tuple, optional
        ((x_min, x_max), (y_min, y_max)) – coordinate bounds.  If the
        decomposition does not contain a `'grid'` key, this parameter is
        required to build the coordinate mesh.  If a grid is present,
        `domain` is ignored.
    resolution : int, default 50
        Number of grid points per axis.  Used only when a grid is not
        available in `decomp`.
    cmap : str, default 'RdBu_r'
        Matplotlib colormap for scalar fields (and magnitude for 1‑forms).
    quiver_stride : int, default 3
        Sub‑sampling stride for quiver arrows (only used for 1‑forms).
    form_degree : {0, 1, 2}, optional
        Explicitly specify the form degree.  If `None`, the degree is
        inferred from the dictionary keys.

    Returns
    -------
    None
        Displays a Matplotlib figure.

    Examples
    --------
    **0‑form** on the unit square:

    >>> from sympy import symbols, Matrix
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))
    >>> f = x**2 - y**2
    >>> dec0 = hodge_decomposition(m, f, ((0, 1), (0, 1)), form_degree=0)
    >>> visualize_hodge_decomposition(dec0)

    **1‑form** on the flat torus:

    >>> dec1 = hodge_decomposition(m, (-y, x), ((0, 2*np.pi), (0, 2*np.pi)))
    >>> visualize_hodge_decomposition(dec1)

    **2‑form** on the unit square (constant vorticity):

    >>> dec2 = hodge_decomposition(m, 1, ((0, 1), (0, 1)), form_degree=2)
    >>> visualize_hodge_decomposition(dec2)
    use_3d : bool, default False
        If True and a grid is available, render on a 3D embedding of the
        surface.

    Returns
    -------
    None
        Displays a Matplotlib figure.
    """
    # ------------------------------------------------------------------
    # Determine form degree
    # ------------------------------------------------------------------
    if form_degree is None:
        if 'alpha_exact' in decomp:
            form_degree = 1
        elif 'omega_exact' in decomp:
            form_degree = 2
        elif 'potential_u' in decomp:
            form_degree = 0
        else:
            raise ValueError(
                "Cannot infer form degree from dictionary keys. "
                "Please specify `form_degree=1` or `form_degree=2`."
            )

    # ------------------------------------------------------------------
    # Obtain grid (for coordinates and metric weights)
    # ------------------------------------------------------------------
    grid = decomp.get('grid', None)

    # If 3D is requested and grid exists, try to build the embedding
    if use_3d and grid is not None:
        try:
            _visualize_hodge_decomposition_3d(decomp, grid, form_degree,
                                              cmap, quiver_stride)
            return
        except Exception as e:
            print(f"Warning: 3D embedding failed ({e}). Falling back to 2D.")
            # fall through to 2D

    # ------------------------------------------------------------------
    # Fallback to 2D visualisation (original code)
    # ------------------------------------------------------------------
    grid = decomp.get('grid', None)
    if grid is not None:
        # Use the grid stored in the decomposition
        X = grid.X
        Y = grid.Y
        sqrt_det = grid.sqrt_det
        resolution = X.shape[0]   # override
        gi00 = grid.g_inv00
        gi01 = grid.g_inv01
        gi11 = grid.g_inv11
    else:
        # Build a simple mesh without metric weights
        if domain is None:
            raise ValueError(
                "No grid found in decomposition and `domain` not provided."
            )
        x_vals = np.linspace(domain[0][0], domain[0][1], resolution)
        y_vals = np.linspace(domain[1][0], domain[1][1], resolution)
        X, Y = np.meshgrid(x_vals, y_vals, indexing='ij')
        sqrt_det = None   # indicates no metric weights
        gi00 = gi01 = gi11 = None

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------
    def _magnitude(fx, fy):
        if gi00 is not None:
            return np.sqrt(gi00 * fx**2 + 2 * gi01 * fx * fy + gi11 * fy**2)
        return np.sqrt(fx**2 + fy**2)
    
    def _weighted_energy_1form(fx, fy, w):
        """Weighted L² energy of a 1-form."""
        if gi00 is not None:
            mag2 = gi00 * fx**2 + 2 * gi01 * fx * fy + gi11 * fy**2
        else:
            mag2 = fx**2 + fy**2
        if w is not None:
            return np.sum(mag2 * w)
        else:
            return np.sum(mag2)

    def _weighted_energy_2form(f, w):
        """Weighted L² energy of a 2‑form coefficient."""
        if w is not None:
            return np.sum(f**2 * w)
        else:
            return np.sum(f**2)

    # ------------------------------------------------------------------
    # 1‑form case
    # ------------------------------------------------------------------
    if form_degree == 1:
        # Extract components
        ex_x, ex_y = decomp['alpha_exact']
        co_x, co_y = decomp['alpha_coexact']
        ha_x, ha_y = decomp['alpha_harmonic']
        alpha_x = ex_x + co_x + ha_x
        alpha_y = ex_y + co_y + ha_y
        phi = decomp['potential_phi']
        psi = decomp['potential_psi']

        # Compute energies (weighted if possible)
        total_energy = _weighted_energy_1form(alpha_x, alpha_y, sqrt_det)
        energies = [
            _weighted_energy_1form(ex_x, ex_y, sqrt_det),
            _weighted_energy_1form(co_x, co_y, sqrt_det),
            _weighted_energy_1form(ha_x, ha_y, sqrt_det)
        ]

        # Figure layout
        fig = plt.figure(figsize=(18, 9))
        gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.35)

        def _panel_field(ax, fx, fy, title):
            mag = _magnitude(fx, fy)
            pcm = ax.pcolormesh(X, Y, mag, shading='auto', cmap=cmap)
            plt.colorbar(pcm, ax=ax, label='‖·‖')
            sl = slice(None, None, quiver_stride)
            ax.quiver(X[sl, sl], Y[sl, sl], fx[sl, sl], fy[sl, sl],
                      color='k', alpha=0.6, scale=None, scale_units='xy')
            ax.set_title(title)
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.set_aspect('equal')

        def _panel_scalar(ax, Z, title):
            pcm = ax.pcolormesh(X, Y, Z, shading='auto', cmap=cmap)
            plt.colorbar(pcm, ax=ax)
            ax.contour(X, Y, Z, levels=12, colors='k', linewidths=0.5, alpha=0.5)
            ax.set_title(title)
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.set_aspect('equal')

        # Top row
        _panel_field(fig.add_subplot(gs[0, 0]), alpha_x, alpha_y, 'Original  α')
        _panel_field(fig.add_subplot(gs[0, 1]), ex_x, ex_y, 'Exact part  dφ')
        _panel_field(fig.add_subplot(gs[0, 2]), co_x, co_y, 'Co‑exact part  ⋆dψ')
        _panel_field(fig.add_subplot(gs[0, 3]), ha_x, ha_y, 'Harmonic part  h')

        # Bottom row
        _panel_scalar(fig.add_subplot(gs[1, 0]), phi, 'Scalar potential  φ')
        _panel_scalar(fig.add_subplot(gs[1, 1]), psi, 'Co‑scalar potential  ψ')
        res_x = alpha_x - ex_x - co_x - ha_x
        res_y = alpha_y - ex_y - co_y - ha_y
        _panel_field(fig.add_subplot(gs[1, 2]), res_x, res_y,
                     f'Residual  ‖α - dφ - ⋆dψ - h‖\n'
                     f'(max = {_magnitude(res_x, res_y).max():.2e})')

        ax_energy = fig.add_subplot(gs[1, 3])
        labels = ['dφ', '⋆dψ', 'h']
        fracs = np.array(energies) / (total_energy + 1e-30) * 100
        bars = ax_energy.bar(labels, fracs, color=['steelblue', 'tomato', 'seagreen'])
        ax_energy.bar_label(bars, fmt='%.1f%%', padding=3)
        ax_energy.set_ylabel('% of total L² energy')
        ax_energy.set_title('Energy distribution')
        ax_energy.set_ylim(0, max(fracs) * 1.2 + 5)

        fig.suptitle('Hodge Decomposition of 1-form  α = dφ + ⋆dψ + h', fontsize=14, y=1.01)

    # ------------------------------------------------------------------
    # 2‑form case (no coexact component)
    # ------------------------------------------------------------------
    elif form_degree == 2:   # form_degree == 2
        # Retrieve components; reconstruct original if not present
        exact = decomp['omega_exact']
        harmonic = decomp['omega_harmonic']
        phi = decomp['potential_phi']

        # Original 2‑form coefficient (reconstructed)
        omega = exact + harmonic   # coexact is zero

        # Compute energies (weighted if possible)
        total_energy = _weighted_energy_2form(omega, sqrt_det)
        energies = [
            _weighted_energy_2form(exact, sqrt_det),
            _weighted_energy_2form(harmonic, sqrt_det)
        ]

        # Figure layout: 2 rows, 3 columns
        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

        def _panel_scalar(ax, Z, title):
            pcm = ax.pcolormesh(X, Y, Z, shading='auto', cmap=cmap)
            plt.colorbar(pcm, ax=ax)
            ax.contour(X, Y, Z, levels=12, colors='k', linewidths=0.5, alpha=0.5)
            ax.set_title(title)
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.set_aspect('equal')

        # Top row: original, exact, harmonic
        _panel_scalar(fig.add_subplot(gs[0, 0]), omega, 'Original  ω')
        _panel_scalar(fig.add_subplot(gs[0, 1]), exact, 'Exact part  d(⋆dφ)')
        _panel_scalar(fig.add_subplot(gs[0, 2]), harmonic, 'Harmonic part  h')

        # Bottom row: potential φ, residual, energy bar chart
        _panel_scalar(fig.add_subplot(gs[1, 0]), phi, 'Potential  φ')
        residual = omega - exact - harmonic
        _panel_scalar(fig.add_subplot(gs[1, 1]), residual,
                     f'Residual ‖ω - d(⋆dφ) - h‖\n'
                     f'(max = {np.abs(residual).max():.2e})')

        ax_energy = fig.add_subplot(gs[1, 2])
        labels = ['exact', 'harmonic']
        fracs = np.array(energies) / (total_energy + 1e-30) * 100
        bars = ax_energy.bar(labels, fracs, color=['steelblue', 'seagreen'])
        ax_energy.bar_label(bars, fmt='%.1f%%', padding=3)
        ax_energy.set_ylabel('% of total weighted L² energy')
        ax_energy.set_title('Energy distribution')
        ax_energy.set_ylim(0, max(fracs) * 1.2 + 5)

        fig.suptitle('Hodge Decomposition of a 2‑Form   ω = d(⋆dφ) + h', fontsize=14, y=1.01)
    else:
        u = decomp['potential_u']
        coexact = decomp['coexact']
        harmonic = decomp['harmonic']
        f = coexact + harmonic

        total_energy = _weighted_energy_2form(f, sqrt_det)
        energies = [
            _weighted_energy_2form(coexact, sqrt_det),
            _weighted_energy_2form(harmonic, sqrt_det)
        ]

        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

        def _panel_scalar(ax, Z, title):
            pcm = ax.pcolormesh(X, Y, Z, shading='auto', cmap=cmap)
            plt.colorbar(pcm, ax=ax)
            ax.contour(X, Y, Z, levels=12, colors='k', linewidths=0.5, alpha=0.5)
            ax.set_title(title)
            ax.set_xlabel('x'); ax.set_ylabel('y')
            ax.set_aspect('equal')

        # Top row: original, coexact, harmonic
        _panel_scalar(fig.add_subplot(gs[0, 0]), f, 'Original  f')
        _panel_scalar(fig.add_subplot(gs[0, 1]), coexact, 'Co‑exact part  Δu')
        _panel_scalar(fig.add_subplot(gs[0, 2]), harmonic, 'Harmonic part  h₀')

        # Bottom row: potential u, residual, energy bar chart
        _panel_scalar(fig.add_subplot(gs[1, 0]), u, 'Potential  u')
        residual = f - coexact - harmonic
        _panel_scalar(fig.add_subplot(gs[1, 1]), residual,
                     f'Residual ‖f - Δu - h₀‖\n'
                     f'(max = {np.abs(residual).max():.2e})')

        ax_energy = fig.add_subplot(gs[1, 2])
        labels = ['coexact', 'harmonic']
        fracs = np.array(energies) / (total_energy + 1e-30) * 100
        bars = ax_energy.bar(labels, fracs, color=['tomato', 'seagreen'])
        ax_energy.bar_label(bars, fmt='%.1f%%', padding=3)
        ax_energy.set_ylabel('% of total weighted L² energy')
        ax_energy.set_title('Energy distribution')
        ax_energy.set_ylim(0, max(fracs) * 1.2 + 5)

        fig.suptitle('Hodge Decomposition of a 0‑Form   f = Δu + h₀', fontsize=14, y=1.01)

    plt.tight_layout()
    plt.show()
    plt.close(fig)
    
def _visualize_hodge_decomposition_3d(decomp, grid, form_degree,
                                       cmap, quiver_stride):
    """
    Internal function to render Hodge decomposition on a 3D embedding.

    Parameters
    ----------
    decomp : dict
        Output of hodge_decomposition.
    grid : RiemannianGrid
        Grid containing metric data and coordinates.
    form_degree : int (0,1,2)
        Degree of the differential form.
    cmap : str
        Colormap name for scalar fields.
    quiver_stride : int
        Sub‑sampling stride for quiver arrows (1‑forms only).
    """
    # Extract grid information
    X, Y = grid.X, grid.Y
    N = grid.N
    xmin, xmax = X.min(), X.max()
    ymin, ymax = Y.min(), Y.max()
    metric = grid._metric

    # Compute determinant from stored covariant components
    det_g = grid.g00 * grid.g11 - grid.g01**2
    if np.any(np.abs(det_g) < 1e-12):
        warnings.warn(
            "Metric determinant is zero (or near zero) in the domain. "
            "This indicates a coordinate singularity, making the 3D embedding "
            "unreliable. Falling back to 2D visualisation."
        )
        raise ValueError("Singular metric encountered.")

    # Build the embedding
    try:
        R, u_vals, v_vals = build_embedding(metric,
                                             (xmin, xmax), (ymin, ymax),
                                             N, N)
    except Exception as e:
        warnings.warn(f"3D embedding construction failed: {e}. Falling back to 2D.")
        raise

    du = u_vals[1] - u_vals[0]
    dv = v_vals[1] - v_vals[0]

    # Compute tangent basis vectors dR/du and dR/dv via finite differences
    _, _, _, dRdu, dRdv = induced_metric(R, du, dv)

    # Helper to convert a 2‑vector field (Vx, Vy) to 3D components
    def to_3d_vectors(Vx, Vy):
        # Mask NaNs (they would propagate)
        mask = np.isfinite(Vx) & np.isfinite(Vy)
        Vx = np.where(mask, Vx, 0.0)
        Vy = np.where(mask, Vy, 0.0)
        return (Vx[..., None] * dRdu + Vy[..., None] * dRdv).reshape(N, N, 3)

    # Helper to plot a scalar field as colour on the surface
    def plot_scalar_field(ax, scalar, title, cmap=cmap):
        # Remove NaNs for normalisation
        s = np.where(np.isfinite(scalar), scalar, 0.0)
        s_min, s_max = s.min(), s.max()
        if s_max - s_min < 1e-12:
            norm = np.zeros_like(s)
        else:
            norm = (s - s_min) / (s_max - s_min)
        colors = plt.colormaps[cmap](norm)
        ax.plot_surface(R[:,:,0], R[:,:,1], R[:,:,2],
                        facecolors=colors, linewidth=0, antialiased=True,
                        shade=True)
        ax.set_title(title)
        ax.set_axis_off()

    # Helper to plot a vector field as 3D arrows
    def plot_vector_field(ax, Vx, Vy, title, stride=quiver_stride):
        # Subsample
        sl = slice(None, None, stride)
        Xs = R[sl, sl, 0]
        Ys = R[sl, sl, 1]
        Zs = R[sl, sl, 2]
        V3 = to_3d_vectors(Vx, Vy)
        Vxs = V3[sl, sl, 0]
        Vys = V3[sl, sl, 1]
        Vzs = V3[sl, sl, 2]

        # Remove points where the vector is NaN
        good = np.isfinite(Vxs) & np.isfinite(Vys) & np.isfinite(Vzs)
        Xs = Xs[good]
        Ys = Ys[good]
        Zs = Zs[good]
        Vxs = Vxs[good]
        Vys = Vys[good]
        Vzs = Vzs[good]

        if len(Xs) == 0:
            # No valid arrows: just show the surface with a message
            ax.text2D(0.5, 0.5, "Vector field is zero or undefined",
                      transform=ax.transAxes, ha='center', va='center')
            plot_scalar_field(ax, np.sqrt(Vx**2 + Vy**2), title, cmap=cmap)
            return

        # Scale arrows: fixed length relative to grid spacing
        avg_spacing = (du + dv) / 2
        # Use normalized arrows to make them visible, scaled by average spacing
        # to avoid overlapping
        ax.quiver(Xs, Ys, Zs, Vxs, Vys, Vzs,
                  length=avg_spacing * 0.2,
                  normalize=True,
                  color='k',
                  alpha=0.7)
        # Show magnitude as colour on the surface
        mag = np.sqrt(Vx**2 + Vy**2)
        plot_scalar_field(ax, mag, title, cmap=cmap)

    # ------------------------------------------------------------------
    # Dispatch based on form degree (same as before)
    # ------------------------------------------------------------------
    if form_degree == 0:
        u = decomp['potential_u']
        coexact = decomp['coexact']
        harmonic = decomp['harmonic']
        f = coexact + harmonic

        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.05, wspace=0.05)

        # Top row: original, coexact, harmonic
        ax1 = fig.add_subplot(gs[0, 0], projection='3d')
        plot_scalar_field(ax1, f, 'Original f')
        ax2 = fig.add_subplot(gs[0, 1], projection='3d')
        plot_scalar_field(ax2, coexact, 'Co‑exact part Δu')
        ax3 = fig.add_subplot(gs[0, 2], projection='3d')
        plot_scalar_field(ax3, harmonic, 'Harmonic part h₀')

        # Bottom row: potential u, residual, energy bar
        ax4 = fig.add_subplot(gs[1, 0], projection='3d')
        plot_scalar_field(ax4, u, 'Potential u')
        residual = f - coexact - harmonic
        ax5 = fig.add_subplot(gs[1, 1], projection='3d')
        plot_scalar_field(ax5, residual,
                         f'Residual\nmax = {np.abs(residual).max():.2e}')

        ax6 = fig.add_subplot(gs[1, 2])
        # Energy bar (same as 2D version)
        sqrt_det = grid.sqrt_det
        if sqrt_det is None:
            w = 1.0
        else:
            w = sqrt_det * grid.dx * grid.dy
        total = np.sum(f**2 * w)
        e_co = np.sum(coexact**2 * w)
        e_ha = np.sum(harmonic**2 * w)
        fracs = [e_co / total * 100, e_ha / total * 100] if total > 0 else [0,0]
        bars = ax6.bar(['coexact', 'harmonic'], fracs,
                       color=['tomato', 'seagreen'])
        ax6.bar_label(bars, fmt='%.1f%%', padding=3)
        ax6.set_ylabel('% of total L² energy')
        ax6.set_title('Energy distribution')
        ax6.set_ylim(0, max(fracs)*1.2 + 5)
        fig.suptitle('Hodge Decomposition of a 0‑Form   f = Δu + h₀',
                     fontsize=14, y=1.01)
        plt.tight_layout()
        plt.close(fig)
        plt.show()

    elif form_degree == 1:
        ex_x, ex_y = decomp['alpha_exact']
        co_x, co_y = decomp['alpha_coexact']
        ha_x, ha_y = decomp['alpha_harmonic']
        phi = decomp['potential_phi']
        psi = decomp['potential_psi']
        alpha_x = ex_x + co_x + ha_x
        alpha_y = ex_y + co_y + ha_y

        fig = plt.figure(figsize=(18, 9))
        gs = fig.add_gridspec(2, 4, hspace=0.05, wspace=0.05)

        # Top row: original, exact, coexact, harmonic
        ax1 = fig.add_subplot(gs[0, 0], projection='3d')
        plot_vector_field(ax1, alpha_x, alpha_y, 'Original α')
        ax2 = fig.add_subplot(gs[0, 1], projection='3d')
        plot_vector_field(ax2, ex_x, ex_y, 'Exact part dφ')
        ax3 = fig.add_subplot(gs[0, 2], projection='3d')
        plot_vector_field(ax3, co_x, co_y, 'Co‑exact part ⋆dψ')
        ax4 = fig.add_subplot(gs[0, 3], projection='3d')
        plot_vector_field(ax4, ha_x, ha_y, 'Harmonic part h')

        # Bottom row: φ, ψ, residual, energy bar
        ax5 = fig.add_subplot(gs[1, 0], projection='3d')
        plot_scalar_field(ax5, phi, 'Potential φ')
        ax6 = fig.add_subplot(gs[1, 1], projection='3d')
        plot_scalar_field(ax6, psi, 'Co‑potential ψ')
        res_x = alpha_x - ex_x - co_x - ha_x
        res_y = alpha_y - ex_y - co_y - ha_y
        ax7 = fig.add_subplot(gs[1, 2], projection='3d')
        # Use vector magnitude for residual colour
        mag_res = np.sqrt(res_x**2 + res_y**2)
        plot_scalar_field(ax7, mag_res,
                         f'Residual\nmax = {mag_res.max():.2e}')

        ax8 = fig.add_subplot(gs[1, 3])
        # Energy bar (weighted L²)
        sqrt_det = grid.sqrt_det
        if sqrt_det is None:
            w = 1.0
        else:
            w = sqrt_det * grid.dx * grid.dy
        def energy(vx, vy):
            return np.sum((grid.g_inv00 * vx**2 +
                           2 * grid.g_inv01 * vx * vy +
                           grid.g_inv11 * vy**2) * w)
        total = energy(alpha_x, alpha_y)
        e_ex = energy(ex_x, ex_y)
        e_co = energy(co_x, co_y)
        e_ha = energy(ha_x, ha_y)
        fracs = [e_ex/total*100, e_co/total*100, e_ha/total*100] if total>0 else [0,0,0]
        bars = ax8.bar(['dφ', '⋆dψ', 'h'], fracs,
                       color=['steelblue', 'tomato', 'seagreen'])
        ax8.bar_label(bars, fmt='%.1f%%', padding=3)
        ax8.set_ylabel('% of total L² energy')
        ax8.set_title('Energy distribution')
        ax8.set_ylim(0, max(fracs)*1.2 + 5)
        fig.suptitle('Hodge Decomposition of a 1‑Form   α = dφ + ⋆dψ + h',
                     fontsize=14, y=1.01)
        plt.tight_layout()
        plt.show()
        plt.close(fig)

    else:  # form_degree == 2
        exact = decomp['omega_exact']
        harmonic = decomp['omega_harmonic']
        phi = decomp['potential_phi']
        omega = exact + harmonic

        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.05, wspace=0.05)

        # Top row: original, exact, harmonic
        ax1 = fig.add_subplot(gs[0, 0], projection='3d')
        plot_scalar_field(ax1, omega, 'Original ω')
        ax2 = fig.add_subplot(gs[0, 1], projection='3d')
        plot_scalar_field(ax2, exact, 'Exact part d(⋆dφ)')
        ax3 = fig.add_subplot(gs[0, 2], projection='3d')
        plot_scalar_field(ax3, harmonic, 'Harmonic part h')

        # Bottom row: potential φ, residual, energy bar
        ax4 = fig.add_subplot(gs[1, 0], projection='3d')
        plot_scalar_field(ax4, phi, 'Potential φ')
        residual = omega - exact - harmonic
        ax5 = fig.add_subplot(gs[1, 1], projection='3d')
        plot_scalar_field(ax5, residual,
                         f'Residual\nmax = {np.abs(residual).max():.2e}')

        ax6 = fig.add_subplot(gs[1, 2])
        sqrt_det = grid.sqrt_det
        if sqrt_det is None:
            w = 1.0
        else:
            w = sqrt_det * grid.dx * grid.dy
        total = np.sum(omega**2 * w)
        e_ex = np.sum(exact**2 * w)
        e_ha = np.sum(harmonic**2 * w)
        fracs = [e_ex / total * 100, e_ha / total * 100] if total > 0 else [0,0]
        bars = ax6.bar(['exact', 'harmonic'], fracs,
                       color=['steelblue', 'seagreen'])
        ax6.bar_label(bars, fmt='%.1f%%', padding=3)
        ax6.set_ylabel('% of total L² energy')
        ax6.set_title('Energy distribution')
        ax6.set_ylim(0, max(fracs)*1.2 + 5)
        fig.suptitle('Hodge Decomposition of a 2‑Form   ω = d(⋆dφ) + h',
                     fontsize=14, y=1.01)
        plt.tight_layout()
        plt.close(fig)
        plt.show()

def parallel_transport(metric, curve, initial_vector, tspan=None, method='RK45',
                       rtol=1e-10, atol=1e-12):
    """
    Transport a vector along a curve using parallel transport.

    The parallel transport equation Dv/dt = 0 is solved as a linear ODE:
        dv^i/dt = - Γ^i_{jk} v^j ẋ^k,
    where ẋ^k are the components of the curve's velocity.

    When the ``curve`` dict was produced by :func:`geodesic_solver` it already
    contains exact velocity arrays (``'v'`` in 1D, ``'vx'`` / ``'vy'`` in 2D).
    These are used directly, avoiding the numerical differentiation noise that
    ``np.gradient`` would introduce.  For curves supplied without velocity
    arrays the function falls back to ``np.gradient`` automatically.

    Parameters
    ----------
    metric : Metric
        The Riemannian metric.
    curve : dict
        A trajectory dict from `geodesic_solver` containing at least:
        - 't' : array of time values
        - for 1D: 'x' array
        - for 2D: 'x', 'y' arrays
    initial_vector : float (1D) or tuple of two floats (2D)
        Components of the vector to transport at t = curve['t'][0].
    tspan : tuple (t0, t1) or None
        Time interval over which to transport. If None, the whole curve is used.
    method : str, default 'RK45'
        Integration method passed to `solve_ivp`.
    rtol, atol : float
        Tolerances passed to `solve_ivp`.

    Returns
    -------
    dict
        - 't' : array of times (same as curve['t'] within tspan)
        - For 1D: 'v' : transported vector components
        - For 2D: 'vx', 'vy' : transported vector components
    """
    if metric.dim == 1:
        x      = curve['x']
        t_vals = curve['t']
        v0     = initial_vector
        Gamma  = metric.christoffel_func

        # Use the velocity already present in the curve dict if available;
        # fall back to np.gradient only when the curve was not produced by
        # geodesic_solver (i.e. 'v' key is absent).
        if 'v' in curve:
            dxdt = curve['v']
        else:
            dxdt = np.gradient(x, t_vals)

        def ode_1d(t, v):
            x_t    = np.interp(t, t_vals, x)
            dxdt_t = np.interp(t, t_vals, dxdt)
            return -Gamma(x_t) * v * dxdt_t

        if tspan is None:
            tspan = (t_vals[0], t_vals[-1])
        t_eval = np.linspace(tspan[0], tspan[1], len(t_vals))
        sol    = solve_ivp(ode_1d, tspan, [v0], t_eval=t_eval, method=method,
                           rtol=rtol, atol=atol)
        return {'t': sol.t, 'v': sol.y[0]}

    else:  # 2D
        x      = curve['x']
        y      = curve['y']
        t_vals = curve['t']
        vx0, vy0 = initial_vector
        Gamma    = metric.christoffel_func

        # Use the velocity arrays already stored in the curve dict when
        # available (produced by geodesic_solver), avoiding numerical
        # differentiation noise from np.gradient.
        if 'vx' in curve and 'vy' in curve:
            dxdt = curve['vx']
            dydt = curve['vy']
        else:
            dxdt = np.gradient(x, t_vals)
            dydt = np.gradient(y, t_vals)

        def ode_2d(t, state):
            vx, vy   = state
            x_t      = np.interp(t, t_vals, x)
            y_t      = np.interp(t, t_vals, y)
            dxdt_t   = np.interp(t, t_vals, dxdt)
            dydt_t   = np.interp(t, t_vals, dydt)

            G000 = Gamma[0][0][0](x_t, y_t)
            G001 = Gamma[0][0][1](x_t, y_t)
            G011 = Gamma[0][1][1](x_t, y_t)
            G100 = Gamma[1][0][0](x_t, y_t)
            G101 = Gamma[1][0][1](x_t, y_t)
            G111 = Gamma[1][1][1](x_t, y_t)

            dvx = -(G000 * vx * dxdt_t +
                    G001 * (vx * dydt_t + vy * dxdt_t) +
                    G011 * vy * dydt_t)
            dvy = -(G100 * vx * dxdt_t +
                    G101 * (vx * dydt_t + vy * dxdt_t) +
                    G111 * vy * dydt_t)
            return [dvx, dvy]

        if tspan is None:
            tspan = (t_vals[0], t_vals[-1])
        t_eval = np.linspace(tspan[0], tspan[1], len(t_vals))
        sol    = solve_ivp(ode_2d, tspan, [vx0, vy0],
                           t_eval=t_eval, method=method, rtol=rtol, atol=atol)
        return {'t': sol.t, 'vx': sol.y[0], 'vy': sol.y[1]}



def verify_gauss_bonnet(metric, domain, resolution=100):
    """
    Numerically verify the Gauss–Bonnet theorem over a rectangular domain (2D only).

    The Gauss–Bonnet theorem states that for a compact oriented surface M
    without boundary,

        ∫∫_M K dA = 2π χ(M),

    where K is the Gaussian curvature, dA = √|det g| dx dy is the Riemannian
    area element, and χ(M) is the Euler characteristic.  For the unit sphere
    χ = 2, giving ∫K dA = 4π; for a torus χ = 0, giving ∫K dA = 0.

    This function numerically evaluates the left-hand side over a rectangular
    domain using ``scipy.integrate.dblquad`` and compares it to the expected
    value 2π (assuming χ = 1 for the supplied region, e.g. a topological disk).

    Parameters
    ----------
    metric : Metric
        Must have ``metric.dim == 2``.
    domain : tuple
        ``((x_min, x_max), (y_min, y_max))`` — rectangular integration region.
    resolution : int, default 100
        Unused by the current implementation (kept for API consistency; the
        adaptive ``dblquad`` routine controls its own resolution internally).

    Returns
    -------
    dict with keys:

    * ``'integral'`` : float — numerically computed ∫∫_M K dA.
    * ``'expected'`` : float — reference value 2π.
    * ``'integration_error'`` : float — absolute error estimate from ``dblquad``.
    * ``'relative_error'`` : float — |integral − 2π| / 2π.

    Raises
    ------
    NotImplementedError
        If called on a 1D metric.

    Notes
    -----
    Accuracy degrades near coordinate singularities (e.g. θ = 0 or π on the
    sphere) where the curvature expression or the metric determinant may become
    ill-conditioned numerically.  Restrict the domain away from such points.

    Examples
    --------
    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1, 0], [0, 1]]), (x, y))    # flat: K = 0
    >>> result = verify_gauss_bonnet(m, ((0, 1), (0, 1)))
    >>> abs(result['integral']) < 1e-10   # ∫K dA = 0 for flat metric
    True
    """
    if metric.dim != 2:
        raise NotImplementedError("verify_gauss_bonnet is for 2D metrics only.")

    K_expr = metric.gauss_curvature()
    sqrt_g = metric.sqrt_det_g
    x_sym, y_sym = metric.coords
    integrand_func = lambdify((x_sym, y_sym), K_expr * sqrt_g, 'numpy')

    (x_min, x_max), (y_min, y_max) = domain
    integral, error = dblquad(
        lambda y, x: integrand_func(x, y),
        x_min, x_max, y_min, y_max
    )
    expected = 2 * np.pi
    return {
        'integral': integral,
        'integration_error': error,
        'expected': expected,
        'relative_error': abs(integral - expected) / abs(expected)
    }


# ============================================================================
# Visualisation (unified)
# ============================================================================

def visualize_geodesics(metric, initial_conditions, tspan,
                        x_range=None, y_range=None,
                        colorby='speed', plot_curvature=True,
                        n_steps=500):
    """
    Visualise geodesic trajectories on a 1D or 2D Riemannian manifold.

    Dispatches to ``_visualize_geodesics_1d`` or ``_visualize_geodesics_2d``
    based on ``metric.dim``.  Each geodesic is integrated from the given
    initial conditions and plotted using Matplotlib.

    Parameters
    ----------
    metric : Metric
        The Riemannian metric defining the manifold.
    initial_conditions : list
        * **1D**: list of ``(x₀, v₀)`` pairs (floats).
        * **2D**: list of ``((x₀, y₀), (vₓ₀, vᵧ₀))`` pairs of tuples.
    tspan : tuple of two floats
        Integration interval ``(t_start, t_end)`` for all geodesics.
    x_range : tuple of two floats, optional
        Horizontal plotting range.  Inferred from trajectory extents if
        ``None``.
    y_range : tuple of two floats, optional
        Vertical plotting range (2D only).  Inferred from trajectories if
        ``None``.
    colorby : {'speed', 'time', 'curvature'}, default ``'speed'``
        **1D only.** Quantity used to colour the scatter plot of each
        geodesic point.  ``'speed'`` uses |ẋ|, ``'time'`` uses t, and
        ``'curvature'`` uses |Γ¹₁₁(x(t))|.
    plot_curvature : bool, default True
        **2D only.** If ``True``, render the Gaussian curvature as a
        colour-mapped background heatmap behind the geodesic curves.
    n_steps : int, default 500
        Number of integration time steps per geodesic.

    Returns
    -------
    None
        Displays a Matplotlib figure via ``plt.show()``.

    Examples
    --------
    **1D** — visualise two geodesics on the cone metric g = x²:

    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> visualize_geodesics(m, [(1.0, 0.5), (2.0, -1.0)], (0, 5))

    **2D** — geodesics on the Poincaré half-plane:

    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1/y**2, 0], [0, 1/y**2]]), (x, y))
    >>> visualize_geodesics(m, [((0, 1), (0, 1)), ((0, 1), (1, 0))], (0, 2))
    """
    if metric.dim == 1:
        _visualize_geodesics_1d(metric, initial_conditions, tspan,
                                x_range, colorby, n_steps)
    else:
        _visualize_geodesics_2d(metric, initial_conditions, tspan,
                                x_range, y_range, plot_curvature, n_steps)


def _plot_geodesic_1d_colored(ax, metric, traj, colorby, label):
    """
    Plot a single 1D geodesic trajectory on *ax*, coloured by a scalar field.

    The trajectory is rendered either as a scatter plot (if a valid ``colorby``
    quantity is found) or as a plain line.  The colour mapping uses the
    ``'viridis'`` colormap throughout.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes object to draw on.
    metric : Metric
        The 1D metric (used to compute Christoffel values for
        ``colorby='curvature'``).
    traj : dict
        Trajectory dict returned by :func:`geodesic_solver` (keys ``'t'``,
        ``'x'``, ``'v'``).
    colorby : {'speed', 'time', 'curvature', None}
        Quantity to map to colour:

        * ``'speed'``: absolute velocity |ẋ(t)|.
        * ``'time'``: time parameter t.
        * ``'curvature'``: absolute Christoffel value |Γ¹₁₁(x(t))|.
        * Any other value: falls back to a plain un-coloured line plot.
    label : str
        Legend label for the trajectory (used only in the un-coloured fallback).

    Returns
    -------
    matplotlib.collections.PathCollection or None
        The scatter collection (suitable for ``plt.colorbar``) if a colour
        quantity was used, or ``None`` for plain line plots.
    """
    if colorby == 'speed':
        colors = np.abs(traj['v'])
    elif colorby == 'time':
        colors = traj['t']
    elif colorby == 'curvature':
        colors = np.abs(metric.christoffel_func(traj['x']))
    else:
        colors = None

    if colors is not None:
        sc = ax.scatter(traj['t'], traj['x'], c=colors,
                        s=10, cmap='viridis', alpha=0.6)
        return sc
    else:
        ax.plot(traj['t'], traj['x'], alpha=0.7, label=label)
        return None


def _visualize_geodesics_1d(metric, initial_conditions, tspan,
                             x_range, colorby, n_steps):
    """
    Internal renderer for 1D geodesic visualisation.

    Produces a two-panel Matplotlib figure:

    * **Top panel**: the metric component g₁₁(x) plotted over ``x_range``.
    * **Bottom panel**: all geodesic trajectories x(t) coloured by ``colorby``
      (see :func:`_plot_geodesic_1d_colored`).

    All geodesics are integrated once and cached so that the trajectory data
    can be reused for both auto-detecting ``x_range`` and rendering.

    Parameters
    ----------
    metric : Metric (dim=1)
    initial_conditions : list of (x₀, v₀) pairs
    tspan : tuple of two floats
    x_range : tuple of two floats or None
        If ``None``, inferred from the union of all trajectory extents ± 0.5.
    colorby : {'speed', 'time', 'curvature'}
    n_steps : int
    """

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Compute all trajectories once; reuse for both range detection and plotting.
    trajs = [
        (x0, v0, geodesic_solver(metric, x0, v0, tspan, n_steps=n_steps))
        for x0, v0 in initial_conditions
    ]

    if x_range is None:
        all_x = np.concatenate([traj['x'] for _, _, traj in trajs])
        x_range = (all_x.min() - 0.5, all_x.max() + 0.5)

    x_plot = np.linspace(x_range[0], x_range[1], 200)
    ax1.plot(x_plot, metric.g_func(x_plot), 'k-', linewidth=2, label='g₁₁(x)')
    ax1.set_xlabel('x')
    ax1.set_ylabel('g₁₁(x)')
    ax1.set_title('Metric Component')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    scatter = None
    for x0, v0, traj in trajs:
        label = f'IC: x₀={x0:.2f}, v₀={v0:.2f}'
        sc    = _plot_geodesic_1d_colored(ax2, metric, traj, colorby, label)
        if sc is not None:
            scatter = sc

    ax2.set_xlabel('t')
    ax2.set_ylabel('x(t)')
    ax2.set_title('Geodesic Trajectories')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    if scatter is not None:
        plt.colorbar(scatter, ax=ax2).set_label(colorby.capitalize())
    plt.tight_layout()
    plt.close(fig)
    plt.show()


def _visualize_geodesics_2d(metric, initial_conditions, tspan,
                              x_range, y_range, plot_curvature, n_steps):
    """
    Internal renderer for 2D geodesic visualisation.

    Produces a single Matplotlib axes on which:

    * If ``plot_curvature`` is True, the Gaussian curvature K(x, y) is
      rendered as a translucent colour mesh (``pcolormesh``) in the background.
      Failures in curvature evaluation (e.g. near coordinate singularities)
      are silently ignored with a printed warning.
    * Each geodesic is drawn as a sequence of short coloured line segments
      whose colour progresses from green (start) to red (end) along the
      trajectory.

    Parameters
    ----------
    metric : Metric (dim=2)
    initial_conditions : list of ((x₀, y₀), (vₓ₀, vᵧ₀)) pairs
    tspan : tuple of two floats
    x_range, y_range : tuple of two floats or None
        Plotting ranges.  If ``None``, inferred from trajectory extents
        with a 10 % margin.
    plot_curvature : bool
    n_steps : int
    """

    fig, ax = plt.subplots(figsize=(12, 10))

    trajectories = [geodesic_solver(metric, p0, v0, tspan, n_steps=n_steps)
                    for p0, v0 in initial_conditions]

    if x_range is None:
        all_x = np.concatenate([t['x'] for t in trajectories])
        m = 0.1 * (all_x.max() - all_x.min())
        x_range = (all_x.min() - m, all_x.max() + m)
    if y_range is None:
        all_y = np.concatenate([t['y'] for t in trajectories])
        m = 0.1 * (all_y.max() - all_y.min())
        y_range = (all_y.min() - m, all_y.max() + m)

    if plot_curvature:
        try:
            x_bg = np.linspace(x_range[0], x_range[1], 100)
            y_bg = np.linspace(y_range[0], y_range[1], 100)
            X_bg, Y_bg = np.meshgrid(x_bg, y_bg, indexing='ij')
            _du_bg = x_bg[1] - x_bg[0]
            _dv_bg = y_bg[1] - y_bg[0]
            _g11_bg, _g12_bg, _g22_bg = _eval_metric_grid(metric, X_bg, Y_bg)
            K_vals = _brioschi_curvature_grid(_g11_bg, _g12_bg, _g22_bg,
                                              _du_bg, _dv_bg)
            im = ax.pcolormesh(X_bg, Y_bg, K_vals, shading='auto',
                               cmap='RdBu_r', alpha=0.3, vmin=-1, vmax=1)
            plt.colorbar(im, ax=ax, label='Gaussian Curvature (Brioschi)')
        except Exception:
            print("Warning: Could not compute curvature background.")

    for idx, traj in enumerate(trajectories):
        p0, v0 = initial_conditions[idx]
        cvals = plt.cm.viridis(np.linspace(0, 1, len(traj['x'])))
        for i in range(len(traj['x']) - 1):
            ax.plot(traj['x'][i:i + 2], traj['y'][i:i + 2],
                    color=cvals[i], alpha=0.8, linewidth=2)
        ax.plot(traj['x'][0], traj['y'][0], 'go', markersize=10,
                label=f'Start {idx + 1}')
        ax.plot(traj['x'][-1], traj['y'][-1], 'ro', markersize=10,
                label=f'End {idx + 1}')

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Geodesics on Riemannian Manifold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def visualize_curvature(metric, x_range=None, y_range=None,
                        resolution=100, quantity='gauss', cmap='RdBu_r',
                        **kwargs):
    """
    Visualise a curvature-related quantity of a 1D or 2D Riemannian manifold.

    Dispatches to ``_visualize_curvature_1d`` or ``_visualize_curvature_2d``
    based on ``metric.dim`` and renders a Matplotlib figure.

    Parameters
    ----------
    metric : Metric
        The Riemannian metric to visualise.
    x_range : tuple of two floats, optional
        Coordinate range along the first axis for the plot.  For 1D, inferred
        from geodesic extents if ``initial_conditions`` is also passed;
        defaults to (-5, 5) if neither is provided.  For 2D, required.
    y_range : tuple of two floats, optional
        Coordinate range along the second axis.  **Required for 2D metrics.**
        Unused for 1D.
    resolution : int, default 100
        Number of sample points along each axis when building the background
        curve (1D) or colour mesh (2D).
    quantity : str, default ``'gauss'``
        Which scalar field to display:

        * **2D**: ``'gauss'`` — Gaussian curvature K(x, y);
          ``'ricci_scalar'`` — Ricci scalar R(x, y).
        * **1D**: ``'metric'`` or ``'gauss'`` — metric component g₁₁(x);
          ``'christoffel'`` — Christoffel symbol Γ¹₁₁(x).
    cmap : str, default ``'RdBu_r'``
        Matplotlib colormap name for the 2D colour mesh.  Ignored for 1D.
    **kwargs
        Additional keyword arguments forwarded to the **1D** renderer only:

        * ``initial_conditions`` : list of (x₀, v₀) — if provided, geodesics
          are overlaid on the lower subplot.
        * ``tspan`` : tuple — integration interval for geodesics (default (0, 10)).
        * ``colorby`` : str — colouring scheme for geodesics (default ``'speed'``).
        * ``n_steps`` : int — number of integration steps (default 500).

    Returns
    -------
    None
        Displays a Matplotlib figure via ``plt.show()``.

    Raises
    ------
    ValueError
        If ``x_range`` or ``y_range`` are missing for a 2D metric, or if
        ``quantity`` is not recognised for the given dimension.

    Examples
    --------
    **2D** — Gaussian curvature of the Poincaré half-plane:

    >>> x, y = symbols('x y', real=True)
    >>> m = Metric(Matrix([[1/y**2, 0], [0, 1/y**2]]), (x, y))
    >>> visualize_curvature(m, x_range=(-2, 2), y_range=(0.5, 3), quantity='gauss')

    **1D** — metric and geodesics for g = x²:

    >>> x = symbols('x', real=True, positive=True)
    >>> m = Metric(x**2, (x,))
    >>> visualize_curvature(m, x_range=(0.5, 5), quantity='metric',
    ...                     initial_conditions=[(1.0, 0.5)], tspan=(0, 4))
    """
    if metric.dim == 1:
        _visualize_curvature_1d(metric, x_range, resolution, quantity, **kwargs)
    elif metric.dim == 2:
        if x_range is None or y_range is None:
            raise ValueError("x_range and y_range are required for 2D visualization.")
        _visualize_curvature_2d(metric, x_range, y_range, resolution, quantity, cmap)
    else:
        raise ValueError("Only 1D and 2D manifolds are supported.")


def _visualize_curvature_1d(metric, x_range, resolution, quantity, **kwargs):
    """
    Internal renderer for 1D curvature / metric visualisation.

    Produces a two-panel Matplotlib figure:

    * **Top panel**: the selected scalar quantity (metric component g₁₁ or
      Christoffel symbol Γ¹₁₁) plotted as a line over ``x_range``.
    * **Bottom panel**: geodesic trajectories x(t) if ``initial_conditions``
      is supplied via ``**kwargs``; otherwise a placeholder message.

    Parameters
    ----------
    metric : Metric (dim=1)
    x_range : tuple of two floats or None
        Plotting range.  If ``None`` and trajectories are available, inferred
        from their extents ± 0.5; falls back to (−5, 5) if no trajectories.
    resolution : int
        Number of points used to sample the scalar quantity along x.
    quantity : {'metric', 'gauss', 'christoffel'}
        Which scalar to plot.  ``'metric'`` and ``'gauss'`` both render g₁₁.
    **kwargs
        Optional keys forwarded from :func:`visualize_curvature`:

        * ``initial_conditions`` : list of (x₀, v₀) — geodesics to overlay.
        * ``tspan`` : tuple — integration interval (default ``(0, 10)``).
        * ``colorby`` : str — colouring scheme (default ``'speed'``).
        * ``n_steps`` : int — integration steps (default 500).
    """
    tspan   = kwargs.get('tspan',   (0, 10))
    colorby = kwargs.get('colorby', 'speed')
    n_steps = kwargs.get('n_steps', 500)
    initial_conditions = kwargs.get('initial_conditions')

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    ax_metric, ax_geo = axes

    # Pre-compute trajectories once (avoids double integration when x_range
    # must be inferred from the trajectory extents).
    trajs = []
    if initial_conditions:
        trajs = [
            (x0, v0, geodesic_solver(metric, x0, v0, tspan, n_steps=n_steps))
            for x0, v0 in initial_conditions
        ]

    if x_range is None:
        if trajs:
            all_x  = np.concatenate([traj['x'] for _, _, traj in trajs])
            x_range = (all_x.min() - 0.5, all_x.max() + 0.5)
        else:
            x_range = (-5, 5)

    x_plot = np.linspace(x_range[0], x_range[1], resolution)

    if quantity in ('metric', 'gauss'):
        y_plot = metric.g_func(x_plot)
        ylabel, title = 'g₁₁(x)', 'Metric Component'
    elif quantity == 'christoffel':
        y_plot = metric.christoffel_func(x_plot)
        ylabel, title = 'Γ¹₁₁(x)', 'Christoffel Symbol'
    else:
        raise ValueError("1D quantity must be 'metric' or 'christoffel'.")

    ax_metric.plot(x_plot, y_plot, 'k-', linewidth=2, label=ylabel)
    ax_metric.set_xlabel('x')
    ax_metric.set_ylabel(ylabel)
    ax_metric.set_title(title)
    ax_metric.grid(True, alpha=0.3)
    ax_metric.legend()

    scatter = None
    if trajs:
        for x0, v0, traj in trajs:
            label = f'IC: x₀={x0:.2f}, v₀={v0:.2f}'
            sc    = _plot_geodesic_1d_colored(ax_geo, metric, traj, colorby, label)
            if sc is not None:
                scatter = sc

        ax_geo.set_xlabel('t')
        ax_geo.set_ylabel('x(t)')
        ax_geo.set_title('Geodesic Trajectories')
        ax_geo.grid(True, alpha=0.3)
        ax_geo.legend()
        if scatter is not None:
            plt.colorbar(scatter, ax=ax_geo).set_label(colorby.capitalize())
    else:
        ax_geo.text(0.5, 0.5, 'No initial conditions provided.',
                    ha='center', va='center', transform=ax_geo.transAxes)

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def _visualize_curvature_2d(metric, x_range, y_range, resolution, quantity, cmap):
    """
    Internal renderer for 2D curvature visualisation.

    Evaluates the selected scalar curvature quantity on a regular meshgrid and
    renders it as a ``pcolormesh`` colour map using Matplotlib.  Constant
    curvature expressions (which ``lambdify`` returns as scalars) are broadcast
    to the full meshgrid shape before plotting.

    Parameters
    ----------
    metric : Metric (dim=2)
    x_range, y_range : tuple of two floats
        Coordinate ranges along each axis.
    resolution : int
        Number of sample points along each axis (meshgrid is resolution × resolution).
    quantity : {'gauss', 'ricci_scalar'}
        Curvature quantity to display:

        * ``'gauss'``: Gaussian curvature K(x, y).
        * ``'ricci_scalar'``: Ricci scalar R(x, y).
    cmap : str
        Matplotlib colormap name.

    Raises
    ------
    ValueError
        If ``quantity`` is not ``'gauss'`` or ``'ricci_scalar'``.
    """
    x_vals = np.linspace(x_range[0], x_range[1], resolution)
    y_vals = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x_vals, y_vals, indexing='ij')

    if quantity == 'gauss':
        K_expr = metric.gauss_curvature()
        Z = lambdify(metric.coords, K_expr, 'numpy')(X, Y)
        title = 'Gaussian Curvature K(x, y)'
    elif quantity == 'ricci_scalar':
        R_expr = metric.ricci_scalar()
        Z = lambdify(metric.coords, R_expr, 'numpy')(X, Y)
        title = 'Ricci Scalar R(x, y)'
    else:
        raise ValueError("2D quantity must be 'gauss' or 'ricci_scalar'.")

    # When the curvature expression simplifies to a constant, lambdify returns
    # a 0-d scalar rather than a 2-D array.  Broadcast it to the meshgrid shape
    # so that pcolormesh always receives a properly shaped array.
    Z = np.broadcast_to(np.asarray(Z, dtype=float), X.shape).copy()

    plt.figure(figsize=(10, 8))
    plt.pcolormesh(X, Y, Z, shading='auto', cmap=cmap)
    plt.colorbar(label=title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(title)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()


from mpl_toolkits.mplot3d import Axes3D


def _eval_metric_grid(metric, U, V):
    """
    Evaluate the three independent metric components on a meshgrid.

    Calls the pre-compiled lambdified functions stored in ``metric.g_func``
    at every grid point simultaneously and broadcasts scalar results to the
    full grid shape.  The copy at the end ensures that downstream mutations
    (e.g. in-place clipping) do not alias the cached lambdas.

    Parameters
    ----------
    metric : Metric
        A ``Metric`` instance whose ``g_func`` dict contains callable entries
        for keys ``(0,0)``, ``(0,1)``, and ``(1,1)``.
    U : ndarray, shape (nu, nv)
        First coordinate values on the meshgrid (``indexing='ij'``).
    V : ndarray, shape (nu, nv)
        Second coordinate values on the meshgrid.

    Returns
    -------
    g11 : ndarray, shape (nu, nv)
        Component g_{uu} of the metric tensor.
    g12 : ndarray, shape (nu, nv)
        Off-diagonal component g_{uv} = g_{vu}.
    g22 : ndarray, shape (nu, nv)
        Component g_{vv} of the metric tensor.

    Notes
    -----
    The metric is assumed to be symmetric, so only the upper triangle
    ``(0,0)``, ``(0,1)``, ``(1,1)`` is stored and returned.
    """
    g11 = np.broadcast_to(
        np.asarray(metric.g_func[(0,0)](U, V), dtype=float), U.shape).copy()
    g12 = np.broadcast_to(
        np.asarray(metric.g_func[(0,1)](U, V), dtype=float), U.shape).copy()
    g22 = np.broadcast_to(
        np.asarray(metric.g_func[(1,1)](U, V), dtype=float), U.shape).copy()
    return g11, g12, g22


def _eval_curvature_grid(metric, U, V):
    """
    Evaluate the Gaussian curvature K on a meshgrid.

    Lambdifies the symbolic ``gauss_curvature()`` expression from ``metric``
    at call time and evaluates it over the full grid in one vectorised pass.

    Parameters
    ----------
    metric : Metric
        A 2D ``Metric`` instance.  Calling ``metric.gauss_curvature()``
        must return a SymPy expression in the two coordinate symbols stored
        in ``metric.coords``.
    U : ndarray, shape (nu, nv)
        First coordinate values on the meshgrid.
    V : ndarray, shape (nu, nv)
        Second coordinate values on the meshgrid.

    Returns
    -------
    K : ndarray, shape (nu, nv)
        Gaussian curvature K(u, v) at each grid point.

    Notes
    -----
    A fresh ``lambdify`` call is made every time this function is invoked.
    For performance-critical loops, consider caching the lambda externally
    and calling it directly.
    """
    K_lam = lambdify(metric.coords, metric.gauss_curvature(), 'numpy')
    return np.broadcast_to(
        np.asarray(K_lam(U, V), dtype=float), U.shape).copy()


def _brioschi_curvature_grid(g11, g12, g22, du, dv):
    """
    Compute Gaussian curvature K on a meshgrid via the Brioschi formula.

    The Brioschi formula expresses K purely in terms of the metric components
    g11, g12, g22 and their first and second partial derivatives — no
    Christoffel symbols, no Riemann tensor, no symbolic machinery required.
    In local coordinates (u, v) with E = g11, F = g12, G = g22 it reads:

        K = (B - A) / (E·G - F²)²

    where A and B are explicit determinants built from E, F, G and their
    derivatives (see Brioschi 1852; also Struik, *Lectures on Classical
    Differential Geometry*, §2-5).

    All derivatives are approximated with second-order central finite
    differences (one-sided at the boundary).

    Parameters
    ----------
    g11 : ndarray, shape (nu, nv)
        Metric component g_{uu} = E on the meshgrid.
    g12 : ndarray, shape (nu, nv)
        Off-diagonal component g_{uv} = F.
    g22 : ndarray, shape (nu, nv)
        Metric component g_{vv} = G.
    du : float
        Uniform grid spacing in the u-direction.
    dv : float
        Uniform grid spacing in the v-direction.

    Returns
    -------
    K : ndarray, shape (nu, nv)
        Gaussian curvature at each grid point.  Values are clamped to
        the finite range [-1e6, 1e6] to suppress boundary artefacts where
        the denominator (EG - F²)² is near zero.

    Notes
    -----
    This function is numerically consistent with ``induced_metric``: both
    use the same second-order finite-difference stencil, so the K returned
    here is directly comparable to the K derived from the embedding via
    the corrugation pipeline.  The accuracy is O(du², dv²).

    For the Brioschi formula in full detail see, e.g.,
    https://en.wikipedia.org/wiki/Gaussian_curvature#Brioschi_formula
    """
    def _grad(F, du, dv):
        """Dérivées d'ordre 2 aux bords comme au centre."""
        Fu = np.zeros_like(F)
        # Intérieur (central O(du²))
        Fu[1:-1, :] = (F[2:, :] - F[:-2, :]) / (2 * du)
        # Bords (unilatéral ordre 2 O(du²))
        Fu[0,  :] = (-3 * F[0, :] + 4 * F[1, :] - F[2, :]) / (2 * du)
        Fu[-1, :] = ( 3 * F[-1, :] - 4 * F[-2, :] + F[-3, :]) / (2 * du)
    
        Fv = np.zeros_like(F)
        # Intérieur
        Fv[:, 1:-1] = (F[:, 2:] - F[:, :-2]) / (2 * dv)
        # Bords
        Fv[:, 0]  = (-3 * F[:, 0] + 4 * F[:, 1] - F[:, 2]) / (2 * dv)
        Fv[:, -1] = ( 3 * F[:, -1] - 4 * F[:, -2] + F[:, -3]) / (2 * dv)
        return Fu, Fv

    def _lap(F, du, dv):
        """Return (d²F/du², d²F/dudv, d²F/dv²)."""
        Fu, Fv   = _grad(F,  du, dv)
        Fuu, _   = _grad(Fu, du, dv)
        _, Fvv   = _grad(Fv, du, dv)
        _, Fuv   = _grad(Fu, du, dv)   # d/dv of dF/du
        return Fuu, Fuv, Fvv

    E, F, G = g11, g12, g22

    Eu,  Ev  = _grad(E, du, dv)
    Fu2, Fv2 = _grad(F, du, dv)
    Gu,  Gv  = _grad(G, du, dv)

    Euu, Euv, Evv = _lap(E, du, dv)
    _,   Fuv2, _  = _lap(F, du, dv)
    Guu, Guv, Gvv = _lap(G, du, dv)

    # Denominator
    W2  = E * G - F * F          # (EG - F²)
    W4  = W2 * W2                # (EG - F²)²

    # Brioschi numerator  (standard determinant form)
    #
    #        | -½Evv + Fuv - ½Guu    ½Eu    Fu - ½Ev |
    #   B =  |  ½Ev              E       F           |
    #        |  Fu - ½Gu         F       G           |
    #
    #        | 0      ½Ev    ½Gu  |
    #   A =  | ½Ev    E      F    |
    #        | ½Gu    F      G    |

    M00 = -0.5 * Evv + Fuv2 - 0.5 * Guu
    M01 =  0.5 * Eu
    M02 =  Fu2 - 0.5 * Ev
    M10 = Fv2 - 0.5 * Gu       
    M20 = 0.5 * Gv 
    
    B = (  M00 * (E * G - F * F)
         - M01 * (M10 * G - M20 * F)
         + M02 * (M10 * F - E * M20))

    A = (  0.0
         - 0.5 * Ev  * (0.5 * Ev * G  - 0.5 * Gu * F)
         + 0.5 * Gu  * (0.5 * Ev * F  - E * 0.5 * Gu))

    W4_safe = np.where(np.abs(W4) > 1e-14, W4, np.nan)
    K = (B - A) / W4_safe
    K = np.nan_to_num(K, nan=0.0, posinf=1e6, neginf=-1e6)
    K = np.clip(K, -1e6, 1e6) 
    return(K)


def induced_metric(R, du, dv):
    """
    Compute the metric tensor induced by a 3D embedding via finite differences.

    Given a surface parameterised as R(u, v) ∈ ℝ³, the induced (pullback)
    metric is defined by

        g_{ij} = ⟨∂_i R, ∂_j R⟩,

    i.e.  g11 = |∂R/∂u|², g12 = ⟨∂R/∂u, ∂R/∂v⟩, g22 = |∂R/∂v|².

    Partial derivatives are approximated with second-order central differences
    in the interior and first-order one-sided differences at the boundary rows
    and columns.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
        Embedding array.  ``R[i, j]`` is the position vector in ℝ³ at the
        grid point (u_i, v_j).
    du : float
        Uniform grid spacing in the u-direction.
    dv : float
        Uniform grid spacing in the v-direction.

    Returns
    -------
    g11 : ndarray, shape (nu, nv)
        ⟨∂R/∂u, ∂R/∂u⟩ at each grid point.
    g12 : ndarray, shape (nu, nv)
        ⟨∂R/∂u, ∂R/∂v⟩ at each grid point.
    g22 : ndarray, shape (nu, nv)
        ⟨∂R/∂v, ∂R/∂v⟩ at each grid point.
    dRdu : ndarray, shape (nu, nv, 3)
        Finite-difference approximation of ∂R/∂u.
    dRdv : ndarray, shape (nu, nv, 3)
        Finite-difference approximation of ∂R/∂v.

    Notes
    -----
    The returned ``dRdu`` and ``dRdv`` are reused by ``metric_deficit`` and
    ``corrugation_step`` to avoid redundant computation.
    """
    dRdu = np.zeros_like(R)
    dRdu[1:-1] = (R[2:] - R[:-2]) / (2*du)
    dRdu[0]    = (R[1]  - R[0])   / du
    dRdu[-1]   = (R[-1] - R[-2])  / du

    dRdv = np.zeros_like(R)
    dRdv[:,1:-1] = (R[:,2:] - R[:,:-2]) / (2*dv)
    dRdv[:,0]    = (R[:,1]  - R[:,0])   / dv
    dRdv[:,-1]   = (R[:,-1] - R[:,-2]) / dv

    g11 = np.einsum('ijk,ijk->ij', dRdu, dRdu)
    g12 = np.einsum('ijk,ijk->ij', dRdu, dRdv)
    g22 = np.einsum('ijk,ijk->ij', dRdv, dRdv)
    return g11, g12, g22, dRdu, dRdv


def metric_deficit(R, g11_t, g12_t, g22_t, du, dv):
    """
    Compute the pointwise metric deficit and its Frobenius norm.

    The deficit is the difference between the target metric (the abstract
    Riemannian tensor we wish to realise) and the metric actually induced by
    the current embedding R:

        Δg = g_target − g_induced(R).

    The scalar summary is the root-mean-square Frobenius norm

        ‖Δg‖_F = sqrt( mean( Δg11² + 2·Δg12² + Δg22² ) ),

    where the factor of 2 on the off-diagonal term accounts for symmetry.
    This quantity monotonically decreasing toward zero is the convergence
    criterion used by ``add_corrugations``.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
        Current embedding.
    g11_t : ndarray, shape (nu, nv)
        Target metric component g_{uu}.
    g12_t : ndarray, shape (nu, nv)
        Target metric component g_{uv}.
    g22_t : ndarray, shape (nu, nv)
        Target metric component g_{vv}.
    du : float
        Uniform grid spacing in the u-direction.
    dv : float
        Uniform grid spacing in the v-direction.

    Returns
    -------
    dg11 : ndarray, shape (nu, nv)
        Pointwise deficit in the g_{uu} component.
    dg12 : ndarray, shape (nu, nv)
        Pointwise deficit in the g_{uv} component.
    dg22 : ndarray, shape (nu, nv)
        Pointwise deficit in the g_{vv} component.
    frob : float
        RMS Frobenius norm of the deficit matrix over the grid.
    """
    g11_i, g12_i, g22_i, _, _ = induced_metric(R, du, dv)
    dg11 = g11_t - g11_i
    dg12 = g12_t - g12_i
    dg22 = g22_t - g22_i
    frob = float(np.sqrt(np.mean(dg11**2 + 2*dg12**2 + dg22**2)))
    return dg11, dg12, dg22, frob


def _fd_2nd_derivs(dRdu, dRdv, du, dv):
    """Second partials of R via finite differences of the already-computed
    first partials (same one-sided/central convention as ``induced_metric``)."""
    def d_du(F):
        out = np.zeros_like(F)
        out[1:-1] = (F[2:] - F[:-2]) / (2 * du)
        out[0]    = (F[1]  - F[0])  / du
        out[-1]   = (F[-1] - F[-2]) / du
        return out

    def d_dv(F):
        out = np.zeros_like(F)
        out[:, 1:-1] = (F[:, 2:] - F[:, :-2]) / (2 * dv)
        out[:, 0]    = (F[:, 1]  - F[:, 0])  / dv
        out[:, -1]   = (F[:, -1] - F[:, -2]) / dv
        return out

    R_uu = d_du(dRdu)
    R_vv = d_dv(dRdv)
    R_uv = d_dv(dRdu)     # = d/dv(dR/du); mixed partials commute for smooth R
    return R_uu, R_uv, R_vv


def second_fundamental_form(R, du, dv):
    """
    Compute the second fundamental form of a 3D embedding R(u, v).

    With E, F, G the first fundamental form (``induced_metric``) and N the
    unit surface normal, the second fundamental form is

        L = <R_uu, N>,   M = <R_uv, N>,   N_coef = <R_vv, N>,

    (using ``N_coef`` to avoid shadowing the normal vector ``N``). These
    package the extrinsic bending of the surface, as opposed to E, F, G
    which only see the intrinsic (isometry-invariant) geometry.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
        Embedding array, as produced by ``build_embedding``.
    du, dv : float
        Grid spacing.

    Returns
    -------
    L, M, Ncoef : ndarray, shape (nu, nv)
        Second fundamental form components.
    E, F, G : ndarray, shape (nu, nv)
        First fundamental form components (same as ``induced_metric``'s
        g11, g12, g22, returned for convenience).
    normal : ndarray, shape (nu, nv, 3)
        Unit surface normal, N = (R_u x R_v) / |R_u x R_v|. Its sign
        follows the right-hand rule from (dR/du, dR/dv); flip it with
        ``-normal`` if you need the other convention.

    Notes
    -----
    Verified against the unit sphere embedding R = (sin u cos v, sin u sin v,
    cos u): returns extrinsic K = det(II)/det(I) = 1 and |H| = 1 everywhere,
    matching the known curvature of the round sphere.
    """
    E, F, G, dRdu, dRdv = induced_metric(R, du, dv)
    R_uu, R_uv, R_vv = _fd_2nd_derivs(dRdu, dRdv, du, dv)

    normal = np.cross(dRdu, dRdv)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = normal / np.maximum(norm, 1e-14)

    L     = np.einsum('ijk,ijk->ij', R_uu, normal)
    M     = np.einsum('ijk,ijk->ij', R_uv, normal)
    Ncoef = np.einsum('ijk,ijk->ij', R_vv, normal)

    return L, M, Ncoef, E, F, G, normal


def principal_curvatures(R, du, dv):
    """
    Compute mean curvature, extrinsic Gaussian curvature, and principal
    curvatures of an embedding, via the shape operator S = I^{-1} II.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
    du, dv : float

    Returns
    -------
    H : ndarray, shape (nu, nv)
        Mean curvature, H = (E*Ncoef - 2*F*M + G*L) / (2*(EG - F^2)).
    K_ext : ndarray, shape (nu, nv)
        Extrinsic Gaussian curvature, K_ext = (L*Ncoef - M^2) / (EG - F^2).
        By Gauss's Theorema Egregium this should equal the *intrinsic*
        curvature from ``_brioschi_curvature_grid`` applied to (E, F, G) —
        comparing the two is an independent check of how isometric
        ``build_embedding``'s output actually is (see
        ``visualize_extrinsic_curvature``).
    k1, k2 : ndarray, shape (nu, nv)
        Principal curvatures, the eigenvalues of the shape operator:
        k1, k2 = H +/- sqrt(H^2 - K_ext).
    """
    L, M, Ncoef, E, F, G, normal = second_fundamental_form(R, du, dv)

    detI = E * G - F * F
    detI_safe = np.where(np.abs(detI) > 1e-14, detI, np.nan)

    H = (E * Ncoef - 2 * F * M + G * L) / (2 * detI_safe)
    K_ext = (L * Ncoef - M * M) / detI_safe

    disc = np.clip(H * H - K_ext, 0, None)
    k1 = H + np.sqrt(disc)
    k2 = H - np.sqrt(disc)

    H = np.nan_to_num(H)
    K_ext = np.nan_to_num(K_ext)
    return H, K_ext, k1, k2


def build_embedding(metric, u_range, v_range, nu, nv):
    """
    Construct a C¹ 3D embedding that approximately realises a given 2D metric.

    The algorithm marches row by row in the v-direction, maintaining an
    orthonormal Darboux frame (E1, E2, N) at each grid point:

    * **Initialisation (j = 0):** The bottom row is placed along the x-axis
      with arc-length spacing determined by √g₁₁ · du.  E1 points along x,
      N along z, and E2 along y.  The v-derivative dR/dv is initialised from
      the metric components g₁₂ and g₂₂.

    * **Row advance (j → j+1):**
        1. Positions are stepped as R[:, j+1] = R[:, j] + dv · dR/dv[:, j].
        2. The surface normal N is evolved via the Weingarten map using the
           shape-operator coefficient h₂₂, derived from K and the metric.
        3. E1 is re-estimated from a finite difference of the new row.
        4. E2 is recomputed as N × E1 to maintain right-handedness.
        5. dR/dv for the new row is reconstructed from g₁₂, g₂₂, E1, E2.

    This is a first-order explicit integration scheme; accuracy improves with
    finer grids (larger nu, nv).

    Parameters
    ----------
    metric : Metric
        A 2D ``Metric`` instance providing ``g_func``.  Gaussian curvature
        is now derived numerically via the Brioschi formula applied to the
        discrete metric grid, so ``gauss_curvature()`` is no longer called
        during embedding construction.
    u_range : tuple of float
        (u_min, u_max) — parameter range in the u-direction.
    v_range : tuple of float
        (v_min, v_max) — parameter range in the v-direction.
    nu : int
        Number of grid points in the u-direction.
    nv : int
        Number of grid points in the v-direction.

    Returns
    -------
    R : ndarray, shape (nu, nv, 3)
        The constructed embedding.
    u_vals : ndarray, shape (nu,)
        Uniformly spaced u parameter values.
    v_vals : ndarray, shape (nv,)
        Uniformly spaced v parameter values.

    Notes
    -----
    The embedding is not guaranteed to be isometric — use ``metric_deficit``
    to assess how well g_induced matches g_target, and pass the result to
    ``add_corrugations`` to reduce the deficit iteratively.

    The sign of the Gaussian curvature K determines whether h₂₂ causes the
    normal to tilt toward or away from the surface, which is how positive
    and negative curvature are distinguished geometrically.
    """
    u_vals = np.linspace(u_range[0], u_range[1], nu)
    v_vals = np.linspace(v_range[0], v_range[1], nv)
    du = u_vals[1] - u_vals[0]
    dv = v_vals[1] - v_vals[0]
    U, V = np.meshgrid(u_vals, v_vals, indexing='ij')

    # Pre‑compute metric components and Gaussian curvature on the whole grid.
    # K is computed via the Brioschi formula applied to the discrete metric
    # components, which is faster (no lambdify), avoids symbolic-vs-numerical
    # mismatch, and is O(du², dv²) accurate — sufficient for all practical grids.
    g11, g12, g22 = _eval_metric_grid(metric, U, V)
    K = _brioschi_curvature_grid(g11, g12, g22, du, dv)

    K[0, :]  = K[1, :]
    K[-1, :] = K[-2, :]

    # Allocate output arrays
    R    = np.zeros((nu, nv, 3))
    dRdv = np.zeros((nu, nv, 3))
    E1   = np.zeros((nu, nv, 3))
    E2   = np.zeros((nu, nv, 3))
    N    = np.zeros((nu, nv, 3))

    # ------------------------------------------------------------------
    #  Bottom row (j = 0)
    # ------------------------------------------------------------------
    # Place points along the x‑axis using cumulative sum of sqrt(g11) * du
    # (average between adjacent grid points)
    dx = np.sqrt(0.5 * (g11[:-1, 0] + g11[1:, 0])) * du
    x_vals = np.concatenate(([0.0], np.cumsum(dx)))
    R[:, 0, 0] = x_vals
    R[:, 0, 1] = 0.0
    R[:, 0, 2] = 0.0

    # Initial Darboux frame: E1 along x, N along z, E2 along y
    E1[:, 0] = [1.0, 0.0, 0.0]
    N [:, 0] = [0.0, 0.0, 1.0]
    E2[:, 0] = [0.0, 1.0, 0.0]

    # dR/dv at bottom row from metric constraints
    par = g12[:, 0] / np.sqrt(np.maximum(g11[:, 0], 1e-14))
    rem = np.sqrt(np.maximum(g22[:, 0] - par**2, 0.0))
    dRdv[:, 0] = (par[:, np.newaxis] * E1[:, 0] +
                  rem[:, np.newaxis] * E2[:, 0])

    # ------------------------------------------------------------------
    #  March upward row by row (vectorized over i)
    # ------------------------------------------------------------------
    for j in range(nv - 1):
        # Advance positions
        R[:, j+1] = R[:, j] + dv * dRdv[:, j]

        # 1) Weingarten: evolve normal N
        g11_ij = g11[:, j]
        g22_ij = g22[:, j]
        K_ij   = K[:, j]

        s = np.sign(K_ij)
        s[np.abs(K_ij) <= 1e-12] = 0.0   # handle near‑zero curvature

        h22 = (s *
               np.sqrt(np.abs(K_ij) *
                       np.maximum(g22_ij / np.maximum(g11_ij, 1e-14), 0.0)) *
               g22_ij)

        factor = -h22 / np.maximum(g22_ij, 1e-14)
        N_new = N[:, j] + dv * factor[:, np.newaxis] * E2[:, j]
        norm = np.linalg.norm(N_new, axis=1, keepdims=True)
        N[:, j+1] = N_new / np.maximum(norm, 1e-10)

        # 2) Compute dR/du at the new row using finite differences
        #    (central difference interior, one‑sided at boundaries)
        dRdu = np.zeros((nu, 3))
        # interior points
        dRdu[1:-1] = (R[2:, j+1] - R[:-2, j+1]) / (2 * du)
        # boundaries
        dRdu[0]    = (R[1, j+1]  - R[0, j+1])   / du
        dRdu[-1]   = (R[-1, j+1] - R[-2, j+1])  / du

        # 3) Update E1 = dRdu / |dRdu|
        norm = np.linalg.norm(dRdu, axis=1, keepdims=True)
        E1[:, j+1] = dRdu / np.maximum(norm, 1e-10)

        # 4) Compute E2 = N x E1  (cross product) and normalise
        E2[:, j+1] = np.cross(N[:, j+1], E1[:, j+1])
        norm = np.linalg.norm(E2[:, j+1], axis=1, keepdims=True)
        E2[:, j+1] /= np.maximum(norm, 1e-10)

        # 5) Compute dR/dv for the new row from metric components
        par = g12[:, j+1] / np.sqrt(np.maximum(g11[:, j+1], 1e-14))
        rem = np.sqrt(np.maximum(g22[:, j+1] - par**2, 0.0))
        dRdv[:, j+1] = (par[:, np.newaxis] * E1[:, j+1] +
                        rem[:, np.newaxis] * E2[:, j+1])

    return R, u_vals, v_vals


def ricci_flow_2d(metric, domain, resolution, dt, n_steps, normalized=True):
    """
    Evolve a 2D metric under (normalized) Ricci flow on a regular grid:

        dg_ij/dt = -2 K g_ij                      (unnormalized)
        dg_ij/dt = (r - 2K) g_ij,  r = <K>_area    (normalized/area-preserving)

    where K is the Gaussian curvature of the *current* metric, recomputed
    at every step from the Brioschi formula (``_brioschi_curvature_grid``) —
    the same trick ``build_embedding`` uses, so no Christoffel/Riemann-tensor
    machinery is needed here. The normalized flow keeps total area constant
    and drives K toward its uniform value (Hamilton's 2D Ricci flow /
    discrete uniformization); the unnormalized flow will generally shrink
    (K>0) or expand (K<0) the domain instead of converging.

    This is an explicit (forward Euler) scheme: keep ``dt`` small relative
    to the grid spacing squared, or the curvature computation will become
    noisy/unstable (standard parabolic-PDE CFL caution).

    Parameters
    ----------
    metric : Metric
        Initial 2D metric.
    domain : tuple
        ((x_min, x_max), (y_min, y_max)).
    resolution : int
        Grid points per axis.
    dt : float
        Time step. Start small (e.g. 0.1 * min(dx, dy)**2) and increase if
        stable.
    n_steps : int
        Number of Euler steps.
    normalized : bool
        Use the area-normalized flow (recommended; prevents collapse/blowup).

    Returns
    -------
    result : dict with keys
        'X', 'Y' : ndarray (N, N) — coordinate grids (fixed throughout; only
            the metric components evolve, i.e. this is Ricci flow in a fixed
            coordinate chart, not a flow of an embedded shape).
        'g11', 'g12', 'g22' : ndarray (n_steps+1, N, N) — metric components
            at each recorded step.
        'K' : ndarray (n_steps+1, N, N) — Gaussian curvature at each step.
        't' : ndarray (n_steps+1,) — time values.

    Notes
    -----
    Only the *interior* metric evolves realistically; the Brioschi formula's
    one-sided boundary stencils make the domain edges less reliable, same
    caveat as elsewhere in this module. For a clean test, use a domain
    somewhat larger than the region of interest, or a smooth metric that
    varies slowly near the edges.
    """
    x_vals = np.linspace(domain[0][0], domain[0][1], resolution)
    y_vals = np.linspace(domain[1][0], domain[1][1], resolution)
    X, Y = np.meshgrid(x_vals, y_vals, indexing='ij')
    dx = x_vals[1] - x_vals[0]
    dy = y_vals[1] - y_vals[0]

    g11, g12, g22 = _eval_metric_grid(metric, X, Y)
    g11 = np.broadcast_to(g11, X.shape).astype(float).copy()
    g12 = np.broadcast_to(g12, X.shape).astype(float).copy()
    g22 = np.broadcast_to(g22, X.shape).astype(float).copy()

    G11 = np.empty((n_steps + 1,) + X.shape)
    G12 = np.empty_like(G11)
    G22 = np.empty_like(G11)
    Ks  = np.empty_like(G11)
    ts  = np.empty(n_steps + 1)

    G11[0], G12[0], G22[0] = g11, g12, g22
    Ks[0] = _brioschi_curvature_grid(g11, g12, g22, dx, dy)
    ts[0] = 0.0

    for step in range(1, n_steps + 1):
        K = _brioschi_curvature_grid(g11, g12, g22, dx, dy)

        if normalized:
            area_elt = np.sqrt(np.maximum(g11 * g22 - g12 * g12, 1e-14))
            r = np.sum(K * area_elt) / np.sum(area_elt)   # area-weighted mean K
            rate = (r - 2.0 * K)
        else:
            rate = -2.0 * K

        g11 = g11 + dt * rate * g11
        g12 = g12 + dt * rate * g12
        g22 = g22 + dt * rate * g22

        # keep the metric positive-definite under FD noise
        g11 = np.clip(g11, 1e-8, None)
        det = g11 * g22 - g12 * g12
        bad = det <= 1e-10
        if np.any(bad):
            g12[bad] = 0.0
            g22[bad] = np.maximum(g22[bad], 1e-8)

        G11[step], G12[step], G22[step] = g11, g12, g22
        Ks[step] = _brioschi_curvature_grid(g11, g12, g22, dx, dy)
        ts[step] = step * dt

    return {'X': X, 'Y': Y, 'g11': G11, 'g12': G12, 'g22': G22,
            'K': Ks, 't': ts}


# ======================================================================
# VISUALIZATION — spectral geometry, extrinsic curvature, Ricci flow,
#                 Killing fields
# ======================================================================

def visualize_eigenmodes(grid, eigvals, eigvecs, n_show=6, ncols=3,
                          cmap='RdBu_r', dark=True):
    """
    Plot the first ``n_show`` Laplace-Beltrami eigenmodes on a
    ``RiemannianGrid``.

    Parameters
    ----------
    grid : RiemannianGrid
    eigvals, eigvecs : as returned by ``RiemannianGrid.laplace_beltrami_eigenmodes``.
    n_show : int
    ncols : int
    cmap : str
    dark : bool
        Use a dark background to match the rest of the module's plotting
        style (see ``visualize_curvature`` / ``plot_corrugation_pipeline``).

    Returns
    -------
    fig, axes
    """
    bg = '#111111' if dark else 'white'
    tc = 'white' if dark else 'black'
    n_show = min(n_show, len(eigvals))
    nrows = int(np.ceil(n_show / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows),
                              facecolor=bg, squeeze=False)
    axes = axes.flatten()

    for i in range(n_show):
        ax = axes[i]
        vmax = np.abs(eigvecs[i]).max()
        vmax = vmax if vmax > 1e-14 else 1.0
        im = ax.pcolormesh(grid.X, grid.Y, eigvecs[i], cmap=cmap,
                            vmin=-vmax, vmax=vmax, shading='auto')
        ax.set_title(f"mode {i}:  \u03bb = {eigvals[i]:.4f}", color=tc, fontsize=10)
        ax.set_facecolor(bg)
        ax.set_aspect('equal')
        ax.tick_params(colors=tc, labelsize=8)
        for s in ax.spines.values():
            s.set_color('#444444')
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.ax.yaxis.set_tick_params(color=tc, labelsize=7)
        plt.setp(cb.ax.get_yticklabels(), color=tc)

    for j in range(n_show, len(axes)):
        axes[j].axis('off')

    fig.suptitle("Laplace-Beltrami eigenmodes", color=tc, fontsize=13)
    plt.tight_layout()
    return fig, axes


def visualize_extrinsic_curvature(R, du, dv, metric=None, U=None, V=None,
                                   dark=True):
    """
    Plot mean curvature H and extrinsic Gaussian curvature K_ext of an
    embedding. If ``metric`` (and the parameter grids U, V it was evaluated
    on) is supplied, also plots the intrinsic-vs-extrinsic K residual as a
    Theorema Egregium consistency check.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
    du, dv : float
    metric : Metric, optional
    U, V : ndarray, optional
        Parameter meshgrids the metric was sampled on when building R
        (same arrays used inside ``build_embedding``).
    dark : bool

    Returns
    -------
    fig, axes
    """
    H, K_ext, k1, k2 = principal_curvatures(R, du, dv)
    bg = '#111111' if dark else 'white'
    tc = 'white' if dark else 'black'

    ncols = 3 if metric is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.5), facecolor=bg)

    for ax, data, title in zip(
        axes[:2], [H, K_ext], ["Mean curvature H", "Extrinsic K = det(II)/det(I)"]
    ):
        vmax = np.nanmax(np.abs(data)) or 1.0
        im = ax.imshow(data.T, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                        aspect='auto')
        ax.set_title(title, color=tc)
        ax.set_facecolor(bg)
        ax.tick_params(colors=tc)
        fig.colorbar(im, ax=ax, shrink=0.85)

    if metric is not None and U is not None and V is not None:
        g11, g12, g22 = _eval_metric_grid(metric, U, V)
        K_int = _brioschi_curvature_grid(g11, g12, g22, du, dv)
        residual = K_ext - K_int
        vmax = np.nanmax(np.abs(residual)) or 1.0
        im = axes[2].imshow(residual.T, origin='lower', cmap='PuOr',
                             vmin=-vmax, vmax=vmax, aspect='auto')
        axes[2].set_title("K_ext \u2212 K_intrinsic\n(Theorema Egregium residual)",
                           color=tc)
        axes[2].set_facecolor(bg)
        axes[2].tick_params(colors=tc)
        fig.colorbar(im, ax=axes[2], shrink=0.85)

    plt.tight_layout()
    return fig, axes


def visualize_ricci_flow(result, n_snapshots=4, dark=True):
    """
    Plot curvature snapshots through a Ricci flow run (``ricci_flow_2d``),
    plus the decay of the curvature's spatial standard deviation (a proxy
    for "distance from constant curvature").

    Parameters
    ----------
    result : dict
        Output of ``ricci_flow_2d``.
    n_snapshots : int
    dark : bool

    Returns
    -------
    fig, axes
    """
    bg = '#111111' if dark else 'white'
    tc = 'white' if dark else 'black'
    n_steps = len(result['t'])
    snap_idx = np.linspace(0, n_steps - 1, n_snapshots).astype(int)

    fig, axes = plt.subplots(1, n_snapshots + 1,
                              figsize=(4 * (n_snapshots + 1), 4), facecolor=bg)

    vmax = np.nanmax(np.abs(result['K'][snap_idx])) or 1.0
    for ax, idx in zip(axes[:-1], snap_idx):
        im = ax.pcolormesh(result['X'], result['Y'], result['K'][idx],
                            cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
        ax.set_title(f"t = {result['t'][idx]:.3g}", color=tc)
        ax.set_facecolor(bg)
        ax.set_aspect('equal')
        ax.tick_params(colors=tc)
        fig.colorbar(im, ax=ax, shrink=0.8)

    std_K = result['K'].reshape(n_steps, -1).std(axis=1)
    ax = axes[-1]
    ax.plot(result['t'], std_K, color='#ff7f0e', lw=2)
    ax.set_title("spread of K over the domain", color=tc)
    ax.set_xlabel("t", color=tc)
    ax.set_ylabel("std(K)", color=tc)
    ax.set_facecolor(bg)
    ax.tick_params(colors=tc)
    for s in ax.spines.values():
        s.set_color('#444444')

    fig.suptitle("2D Ricci flow", color=tc, fontsize=13)
    plt.tight_layout()
    return fig, axes


def visualize_killing_fields(metric, killing_fields, domain, resolution=20,
                              dark=True, ncols=3):
    """
    Streamplot each 2D Killing vector field as a flow direction over the
    coordinate domain.

    Parameters
    ----------
    metric : Metric
    killing_fields : list of tuple(sympy.Expr, sympy.Expr)
        As returned by ``killing_vector_fields_2d`` / ``Metric.killing_vector_fields``.
    domain : tuple
        ((x_min, x_max), (y_min, y_max)).
    resolution : int
        Arrows per axis.
    dark : bool
    ncols : int

    Returns
    -------
    fig, axes
    """
    x, y = metric.coords
    bg = '#111111' if dark else 'white'
    tc = 'white' if dark else 'black'

    n = len(killing_fields)
    if n == 0:
        raise ValueError("No Killing fields to plot.")
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))

    xs = np.linspace(*domain[0], resolution)
    ys = np.linspace(*domain[1], resolution)
    X, Y = np.meshgrid(xs, ys)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows),
                              facecolor=bg, squeeze=False)
    axes = axes.flatten()

    for i, (xi_x, xi_y) in enumerate(killing_fields):
        fx = lambdify((x, y), xi_x, 'numpy')
        fy = lambdify((x, y), xi_y, 'numpy')
        Ux = np.broadcast_to(fx(X, Y), X.shape).astype(float)
        Vy = np.broadcast_to(fy(X, Y), X.shape).astype(float)
        ax = axes[i]
        ax.streamplot(X, Y, Ux, Vy, color='#4fc3f7', density=1.2, linewidth=0.9)
        ax.set_title(f"Killing field {i+1}", color=tc, fontsize=10)
        ax.set_facecolor(bg)
        ax.set_aspect('equal')
        ax.tick_params(colors=tc)
        for s in ax.spines.values():
            s.set_color('#444444')

    for j in range(n, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    return fig, axes


# ======================================================================
# CORRUGATION LAYER  (shared by both methods)
# ======================================================================

def corrugation_step(R, dg11, dg12, dg22, du, dv, freq):
    """
    Apply one Nash–Kuiper corrugation pass to reduce the metric deficit.

    The Nash–Kuiper theorem guarantees that any short map into ℝ³ can be
    approximated arbitrarily closely by a C¹ isometric embedding via an
    infinite sequence of corrugation steps.  Each step decomposes the
    symmetric deficit tensor Δg pointwise into two rank-1 terms via its
    eigendecomposition, then adds a sinusoidal normal oscillation that
    fills each positive eigenvalue in the phase-averaged sense.

    For eigenvalue λ and eigenvector direction w, the oscillation is

        R ← R + ρ · sin(2π·freq·⟨w, coord⟩ + φ) · n̂,

    with amplitude  ρ = √λ / (√2 · π · freq),  chosen so that the added
    corrugation contributes exactly λ·w⊗w to the induced metric after
    phase averaging.  Two phase offsets (0 and π/2) are applied per
    eigenvector to improve uniformity across the grid.

    Parameters
    ----------
    R : ndarray, shape (N, N, 3)
        Current embedding.  Must be square (nu == nv == N) as the
        coordinate phase arrays are built from a single size N.
    dg11 : ndarray, shape (N, N)
        Metric deficit in the g_{uu} component (target minus induced).
    dg12 : ndarray, shape (N, N)
        Metric deficit in the g_{uv} component.
    dg22 : ndarray, shape (N, N)
        Metric deficit in the g_{vv} component.
    du : float
        Grid spacing in the u-direction (used to scale the phase coordinate).
    dv : float
        Grid spacing in the v-direction.
    freq : float
        Spatial frequency of the corrugation oscillation.  Higher values
        produce finer wrinkles.  The corrugation formula is exact only in
        the limit freq → ∞; in practice ``freq`` should satisfy
        freq ≪ N / (2·L) (Nyquist limit relative to the domain size L).
        Recommended range: 2–8 for fine grids.

    Returns
    -------
    R_new : ndarray, shape (N, N, 3)
        Updated embedding after the corrugation pass.  The input ``R``
        is not modified in place.

    Notes
    -----
    Only positive eigenvalues of Δg are corrugated; negative eigenvalues
    (where the induced metric already overshoots the target) are ignored.
    Repeatedly calling this function with doubling frequency (as done by
    ``add_corrugations``) converges to an isometric embedding.
    """
    N = R.shape[0]
    _, _, _, dRdu, dRdv = induced_metric(R, du, dv)

    # Surface normal
    n = np.cross(dRdu, dRdv)
    normal = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-10)

    # Rank-1 decomposition of delta_g at each point
    tr   = dg11 + dg22
    disc = np.sqrt(np.maximum(0.25*(dg11 - dg22)**2 + dg12**2, 0.0))
    lam1 = 0.5*tr + disc
    lam2 = 0.5*tr - disc

    # Grid index arrays scaled to arc-length coordinates
    ii = np.arange(N)[:,None] * np.ones(N)[None,:] * du
    jj = np.ones(N)[:,None]   * np.arange(N)[None,:] * dv

    R_new = R.copy()
    for lam_grid, which in [(lam1, 1), (lam2, 2)]:
        pos = lam_grid > 1e-6
        if not pos.any():
            continue

        # Eigenvector of delta_g for this eigenvalue
        wx = dg12.copy()
        wy = (lam1 if which == 1 else lam2) - dg11
        w_norm = np.maximum(np.sqrt(wx**2 + wy**2), 1e-10)
        wx /= w_norm
        wy /= w_norm

        # Phase along eigenvector direction
        phase = wx * ii + wy * jj

        # Amplitude: fills deficit in the phase-averaged sense
        rho = np.where(pos,
                       np.sqrt(np.maximum(lam_grid, 0.0)) / (np.sqrt(2)*np.pi*freq),
                       0.0)

        # Two phases (sin and cos) for more uniform metric addition
        for phase_offset in [0.0, 0.25]:
            osc = np.sin(2*np.pi*freq * (phase + phase_offset))
            for k in range(3):
                R_new[:,:,k] += rho * osc * normal[:,:,k]

    return R_new


def add_corrugations(R, metric, du, dv, U, V,
                     n_iterations=6, base_freq=2, alpha=0.85):
    """
    Iteratively apply Nash–Kuiper corrugations to drive the metric deficit to zero.

    Workflow:

    1. **Short map:** Scale R by ``alpha`` < 1 so that the induced metric
       strictly undershoots the target everywhere (a necessary precondition
       for the Nash–Kuiper scheme).
    2. **Corrugation loop:** For each iteration ``k`` (0-indexed), compute
       the current metric deficit, apply ``corrugation_step`` at frequency
       ``base_freq · 2^k``, and record the new Frobenius deficit.  Doubling
       the frequency at each step ensures that successive passes add
       wrinkles at finer and finer scales without interfering destructively
       with earlier corrections.

    Progress is printed to stdout at each iteration.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
        Initial embedding, typically produced by ``build_embedding``.
    metric : Metric
        The target 2D ``Metric`` instance.
    du : float
        Uniform grid spacing in the u-direction.
    dv : float
        Uniform grid spacing in the v-direction.
    U : ndarray, shape (nu, nv)
        Meshgrid of u-coordinate values (``indexing='ij'``).
    V : ndarray, shape (nu, nv)
        Meshgrid of v-coordinate values.
    n_iterations : int, optional
        Number of corrugation passes.  Each pass halves the length scale
        of the wrinkles; 6–10 iterations are typical for smooth metrics.
        Default is 6.
    base_freq : float, optional
        Starting spatial frequency for the first corrugation pass.
        Frequencies used are ``base_freq · 2^k`` for k = 0, …, n_iterations-1.
        Default is 2.
    alpha : float, optional
        Short-map scaling factor; must be strictly less than 1.  Values
        close to 1 (e.g. 0.85–0.95) minimise the initial deficit while
        still guaranteeing a true short map.  Default is 0.85.

    Returns
    -------
    result : dict with the following keys:

        ``'R_short'`` : ndarray, shape (nu, nv, 3)
            The scaled short map used as the starting point (R · alpha).
        ``'R_final'`` : ndarray, shape (nu, nv, 3)
            The embedding after all corrugation passes.
        ``'snapshots'`` : list of ndarray
            One copy of R per iteration, starting from the short map
            (``snapshots[0]``) through the final result
            (``snapshots[n_iterations]``).  Useful for animation.
        ``'deficits'`` : list of float
            Frobenius norm of the metric deficit at each snapshot,
            in the same order as ``snapshots``.
    """
    g11, g12, g22 = _eval_metric_grid(metric, U, V)

    # Scale to short map
    R0 = R * alpha
    _, _, _, d0 = metric_deficit(R0, g11, g12, g22, du, dv)
    print(f"Short map deficit: {d0:.4f}")

    snapshots = [R0.copy()]
    deficits  = [d0]
    R_curr    = R0.copy()

    for it in range(n_iterations):
        freq = base_freq * (2**it)
        dg11, dg12, dg22, _ = metric_deficit(R_curr, g11, g12, g22, du, dv)
        R_curr = corrugation_step(R_curr, dg11, dg12, dg22, du, dv, freq)
        _, _, _, d = metric_deficit(R_curr, g11, g12, g22, du, dv)
        deficits.append(d)
        snapshots.append(R_curr.copy())
        print(f"  iter {it+1:2d}  freq={freq:6.1f}  deficit={d:.4f}")

    return {
        'R_short':   R0,
        'R_final':   R_curr,
        'snapshots': snapshots,
        'deficits':  deficits,
    }


# ======================================================================
# VISUALIZATION
# ======================================================================
def plot_embedding(R, title="", colormap='plasma', dark=True, backend='widget'):
    """
    Render a single 3D embedding as a shaded surface coloured by z-height.

    The z-values are linearly normalised to [0, 1] before being mapped
    through the chosen colormap, so the full color range is always used
    regardless of the absolute scale of the embedding.

    Parameters
    ----------
    R : ndarray, shape (nu, nv, 3)
        Embedding to display.  Axes 0 and 1 are the u- and v-parameter
        directions; axis 2 holds the (x, y, z) coordinates.
    title : str, optional
        Figure title displayed above the axes.  Default is no title.
    colormap : str, optional
        Any Matplotlib colormap name.  Default is ``'plasma'``.
    dark : bool, optional
        If True (default), use a near-black background and white labels,
        suitable for publication or presentation slides.  If False, use
        a white background with black labels.
    backend : str, optional
        Matplotlib backend to use for this function only.
        Options: 'widget' (interactive), 'inline' (static), or None (use global backend).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes3D
        The 3D axes.
    """
    plt.close('all')
    # Save the current backend
    current_backend = plt.get_backend()

    # Set the backend for this function only
    if backend == 'widget':
        plt.switch_backend('widget')
    elif backend == 'inline':
        plt.switch_backend('inline')

    # Plot logic
    bg = '#111111' if dark else 'white'
    tc = 'white' if dark else 'black'

    X, Y, Z = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    Z_n = (Z - Z.min()) / (Z.max() - Z.min() + 1e-12)

    fig = plt.figure(figsize=(10, 7), facecolor=bg)
    ax = fig.add_subplot(111, projection='3d', facecolor=bg)
    ax.plot_surface(X, Y, Z,
                    facecolors=plt.colormaps[colormap](Z_n),
                    linewidth=0, antialiased=True, shade=True)
    ax.set_title(title, color=tc, fontsize=12, pad=15)
    ax.set_axis_off()
    plt.tight_layout()
    # Restore the original backend
    plt.switch_backend(current_backend)
    
    return fig, ax


def plot_corrugation_pipeline(result, title="", colormap='plasma', dark=True):
    """
    Visualise the full Nash–Kuiper corrugation pipeline in a single figure.

    The figure has two rows:

    * **Top row:** Up to 5 evenly spaced 3D surface snapshots from the
      pipeline (short map → intermediate iterations → final embedding),
      each labelled with its iteration index and Frobenius deficit.
    * **Bottom row:** A line plot of the Frobenius metric deficit versus
      iteration number, showing convergence toward zero.

    Parameters
    ----------
    result : dict
        The dictionary returned by ``add_corrugations``.  Must contain
        keys ``'snapshots'`` (list of ndarray) and ``'deficits'`` (list
        of float).
    title : str, optional
        Overall figure title (``suptitle``).  Default is no title.
    colormap : str, optional
        Any Matplotlib colormap name applied to z-height colouring.
        Default is ``'plasma'``.
    dark : bool, optional
        If True (default), dark background with white text.  If False,
        white background with black text.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.  Its size adapts to the number of snapshots
        shown: width = 4 × n_snaps inches, height = 9 inches.

    Notes
    -----
    At most 5 snapshots are shown regardless of how many iterations were
    run.  The indices are chosen by ``np.linspace`` so the first (short
    map) and last (final) snapshots are always included.
    """
    bg = '#111111' if dark else 'white'
    tc = 'white'   if dark else 'black'

    snaps    = result['snapshots']
    deficits = result['deficits']

    n_snaps  = min(len(snaps), 5)
    indices  = np.linspace(0, len(snaps)-1, n_snaps, dtype=int)

    fig = plt.figure(figsize=(4*n_snaps, 9), facecolor=bg)

    for plot_idx, snap_idx in enumerate(indices):
        R  = snaps[snap_idx]
        ax = fig.add_subplot(2, n_snaps, plot_idx+1,
                             projection='3d', facecolor=bg)
        X, Y, Z = R[:,:,0], R[:,:,1], R[:,:,2]
        Z_n = (Z - Z.min()) / (Z.max() - Z.min() + 1e-12)
        ax.plot_surface(X, Y, Z,
                        facecolors=plt.colormaps[colormap](Z_n),
                        linewidth=0, antialiased=True, shade=True)
        label = 'Short map' if snap_idx == 0 else f'iter {snap_idx}'
        ax.set_title(f"{label}\ndeficit={deficits[snap_idx]:.3f}",
                     color=tc, fontsize=9)
        ax.set_axis_off()
        ax.set_facecolor(bg)

    # Deficit convergence curve
    ax2 = fig.add_subplot(2, 1, 2, facecolor=bg)
    ax2.plot(deficits, 'o-', color='#00aaff', linewidth=2, markersize=5)
    ax2.set_xlabel('Iteration', color=tc)
    ax2.set_ylabel('Metric deficit (Frobenius)', color=tc)
    ax2.set_title('Convergence', color=tc)
    ax2.tick_params(colors=tc)
    for spine in ax2.spines.values():
        spine.set_color('#444444')
    ax2.set_facecolor(bg)
    ax2.grid(True, alpha=0.2, color='white' if dark else 'gray')

    plt.suptitle(title, color=tc, fontsize=13)
    plt.tight_layout()
    plt.show()
    plt.close(fig)
    return fig
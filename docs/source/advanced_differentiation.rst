14. Differentiation through geometry computations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Differentiation: Chapter 14
   :local:
   :depth: 2

Differentiation answers a practical question: if an input to a geometry
calculation changes slightly, how does its output change? This is useful for
sensitivity analysis and gradient-based optimization, but a derivative is
meaningful only when the calculation varies smoothly with the input in the
region being studied. Geometry pipelines combine smooth formulas with
interpolation, normalization, discrete choices, and sometimes changing mesh
topology. This chapter explains what automatic differentiation computes,
where it is reliable, and how to verify that the result answers the intended
question.

Inputs, outputs, and the derivative as a linear map
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let a calculation be a function

.. math::

   F:\mathbb{R}^n\to\mathbb{R}^m,
   \qquad \mathbf{y}=F(\mathbf{q}),

where :math:`\mathbf{q}` is a vector of input parameters and :math:`\mathbf{y}` is
the output. The derivative at :math:`\mathbf{q}`, when it exists, is the linear
map that best approximates small output changes:

.. math::

   F(\mathbf{q}+\delta\mathbf{q})
      =F(\mathbf{q})+J_F(\mathbf{q})\delta\mathbf{q}
       +o(\|\delta\mathbf{q}\|).

The matrix :math:`J_F\in\mathbb{R}^{m\times n}` is the **Jacobian**, with
entries :math:`(J_F)_{ij}=\partial F_i/\partial q_j`. Each column describes
how all output components change when one input component changes; each row
describes how one output component depends on all inputs.

For scalar output :math:`L:\mathbb{R}^n\to\mathbb{R}`, the Jacobian is a row
vector, commonly represented as the gradient

.. math::

   \nabla_{\mathbf{q}}L
   =\begin{bmatrix}
      \partial L/\partial q_1 & \cdots & \partial L/\partial q_n
     \end{bmatrix}^{T}.

The first-order change is
:math:`\delta L\approx\nabla_{\mathbf{q}}L\cdot\delta\mathbf{q}`. A gradient
is therefore a local sensitivity summary: it predicts the first-order
effect of a small parameter perturbation. It does not describe large finite
changes, and it does not automatically identify a physically meaningful
cause if parameters are strongly coupled or poorly scaled.

For a surface map :math:`\mathbf{x}(\theta,\phi;\mathbf{q})`, the angular
derivatives describe tangent directions, whereas derivatives with respect
to :math:`\mathbf{q}` describe how the represented geometry changes when design
or model parameters change. These are different Jacobians with different
input spaces. Keeping their arguments explicit avoids confusing a surface
normal calculation with design sensitivity.

The chain rule for geometry pipelines
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Geometry calculations are compositions. A design vector may determine
Fourier coefficients; those coefficients determine points; points and
derivatives determine normals and area; those values determine a scalar
objective. Write this as

.. math::

   \mathbf{q}\xrightarrow{G}\mathbf{a}
   \xrightarrow{H}\mathbf{x}
   \xrightarrow{K}L.

The chain rule says that the total derivative is the product of local
derivatives:

.. math::

   J_{L}(\mathbf{q})
     =J_K(\mathbf{x})J_H(\mathbf{a})J_G(\mathbf{q}).

The rightmost map acts first. For a scalar objective, this is often written
in gradient form: the sensitivity of the objective to a coefficient is
propagated backward through surface evaluation and then through the
parameterization of the coefficients by the design variables.

As a concrete example, suppose a surface is
:math:`\mathbf{x}(u,v;\mathbf{q})`, where :math:`\mathbf{q}` controls its Fourier
coefficients. Its area is

.. math::

   A(\mathbf{q})=\int_D
      \|\mathbf{x}_u\times\mathbf{x}_v\|\,du\,dv.

The area sensitivity depends on how :math:`\mathbf{x}`, its angular derivatives,
the cross product, and the norm all change with :math:`\mathbf{q}`. Automatic
differentiation applies the chain rule through these operations. The result
is the derivative of the represented and numerically evaluated area
calculation, subject to its discretization and differentiability
assumptions.

Directional derivatives
^^^^^^^^^^^^^^^^^^^^^^^

Often we do not need every entry of a full Jacobian. For a direction
:math:`\mathbf{v}` in input space, the **directional derivative** is

.. math::

   D_{\mathbf{v}}F(\mathbf{q})
      =J_F(\mathbf{q})\mathbf{v}.

It tells how the output changes when moving from :math:`\mathbf{q}` in direction
:math:`\mathbf{v}`. A finite directional perturbation can be checked using
:math:`[F(\mathbf{q}+h\mathbf{v})-F(\mathbf{q})]/h` for small :math:`h`, provided
the function is smooth and the step is chosen appropriately.

For a scalar objective, the directional derivative is
:math:`\nabla L\cdot\mathbf{v}`. If the gradient is nonzero, the direction
:math:`-\nabla L` is locally steepest descent under the ordinary Euclidean
parameter norm. If parameters have different units or scales, this notion
of “steepest” may not match a sensible physical step; optimization often
needs rescaling or a metric that reflects parameter meaning.

Jacobian-vector and vector-Jacobian products
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are two useful ways to apply a Jacobian without storing the full
matrix. A **Jacobian-vector product** (JVP) computes

.. math::

   J_F\mathbf{v},

which propagates an input perturbation forward to an output perturbation. A
**vector-Jacobian product** (VJP) computes

.. math::

   \mathbf{w}^{T}J_F,

which propagates an output weighting backward to sensitivities of the inputs.
For scalar output, the VJP with unit output weight gives the gradient.

Forward-mode automatic differentiation is naturally efficient for JVPs and
often suits functions with relatively few inputs and many outputs. Reverse
mode is naturally efficient for VJPs and often suits scalar losses with many
inputs, as in design optimization. A full Jacobian can be assembled by
repeating one of these operations over basis directions, but that may use
more memory or computation than the downstream task needs. The mathematical
derivative is the same; the computational strategy differs.

Automatic differentiation in JAX
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Automatic differentiation (AD) applies derivative rules to the sequence of
primitive operations used to compute a function. It is not the same as
symbolically simplifying a formula, and it is not the same as finite
differences. For supported smooth operations, AD propagates derivatives
using exact chain-rule rules for those operations, with ordinary floating
point rounding in the calculation.

In JAX, common transformations include :code:`jax.grad` for a scalar-valued
function, :code:`jax.jacfwd` and :code:`jax.jacrev` for Jacobians, and JVP/VJP
operations for directional sensitivities. Conceptually:

.. code-block:: python

   import jax

   gradient = jax.grad(loss_function)(parameters)
   jacobian = jax.jacfwd(surface_position, argnums=0)(parameters)

The second example assumes that the first argument of
:code:`surface_position` is the parameter vector. In real code, argument order,
array shapes, and static versus dynamic values must match the function's
signature. JAX can compose AD with compilation and vectorization, but these
tools do not remove the mathematical assumptions needed for differentiability.

For example, the project uses automatic differentiation to obtain
derivatives of parameterized surface positions with respect to angular
coordinates, then combines those derivatives into normals and curvature.
Fourier coil positions are also differentiated to obtain tangents and
higher derivatives. These operations provide derivatives of the finite
representations and the implemented calculation. If the input coefficients
or sampled geometry are inaccurate, their derivatives can be precise for
the wrong representation.

The project often uses forward-mode Jacobian construction for derivatives
of position maps with a small number of scalar coordinates. For example,
one evaluation of a surface position has three output components and two
angular inputs, so its angular Jacobian is a small :math:`3\times2` matrix.
Forward mode is a natural fit for this shape. In contrast, a scalar
optimization loss depending on thousands of design parameters is often
better served by reverse mode, which propagates one scalar output sensitivity
back to all inputs without explicitly building a huge Jacobian.

Worked derivative: area sensitivity of a surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let a surface depend smoothly on a scalar design parameter :math:`q`:
:math:`\mathbf{x}(u,v;q)`. Define tangent vectors
:math:`\mathbf{a}=\mathbf{x}_u` and :math:`\mathbf{b}=\mathbf{x}_v`, and the
oriented area vector :math:`\mathbf{c}=\mathbf{a}\times\mathbf{b}`. At a
regular point, its area density is :math:`J=\|\mathbf{c}\|>0`. Differentiate
the cross product with respect to :math:`q`:

.. math::

   \mathbf{c}_q
      =\mathbf{x}_{u q}\times\mathbf{x}_v
       +\mathbf{x}_u\times\mathbf{x}_{v q}.

Using the derivative of a nonzero vector norm gives

.. math::

   J_q=\frac{\mathbf{c}\cdot\mathbf{c}_q}{\|\mathbf{c}\|}.

If the parameter domain :math:`D` and its integration measure are fixed, and
the derivatives are sufficiently smooth to interchange differentiation and
integration, then

.. math::

   \frac{dA}{dq}
      =\int_D \frac{\mathbf{c}\cdot\mathbf{c}_q}
                       {\|\mathbf{c}\|}\,du\,dv.

This derivation reveals the exact conditions behind the gradient. The
surface must remain regular so :math:`\|\mathbf{c}\|\ne0`; the parameter
domain must not silently change with :math:`q`; and the angular derivatives
must themselves vary smoothly with the design parameter. Near a degenerate
patch, division by :math:`\|\mathbf{c}\|` makes the area derivative
ill-conditioned.

The unit normal is :math:`\mathbf{n}=\mathbf{c}/\|\mathbf{c}\|`. Its
parameter derivative is

.. math::

   \mathbf{n}_q
      =\frac{(I-\mathbf{n}\mathbf{n}^T)\mathbf{c}_q}
             {\|\mathbf{c}\|}.

The projection :math:`I-\mathbf{n}\mathbf{n}^T` removes the component that
would change the normal's length; the derivative lies in the tangent plane
of the unit sphere. This formula also shows why normals become more
sensitive as the area vector becomes small.

For a discrete area estimate, replace the integral with a weighted sum at
quadrature points. AD applies the same pointwise derivative and sums it
using the fixed weights. Thus the derivative can be inspected locally:
large values of :math:`J_q` or :math:`\|\mathbf{n}_q\|` identify regions where a
small design change strongly affects area or normal direction.

Worked derivative: a Fourier coefficient
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose one coordinate contains a mode amplitude :math:`q`:

.. math::

   R(\theta,\phi;q)=R_0+q\cos(m\theta-nN_{fp}\phi).

Then, holding angles fixed,

.. math::

   \frac{\partial R}{\partial q}
      =\cos(m\theta-nN_{fp}\phi).

The position sensitivity changes sign with phase and vanishes where the
mode crosses zero. Its angular derivative sensitivities introduce mode
factors, for example
:math:`\partial_q\partial_\theta R=-m\sin(m\theta-nN_{fp}\phi)`.
Consequently, a coefficient can have a moderate effect on point positions
but a larger effect on tangent vectors when its mode number is high. An
objective based on curvature can be even more sensitive because it involves
additional derivatives and normalization.

This simple example is the local building block for differentiating a
surface objective with respect to its full coefficient vector. AD applies
these sensitivities through the Fourier sum, Cartesian conversion, normal
or area calculation, and final objective.

Differentiating a discretized objective
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Many geometric quantities are integrals that software evaluates by a finite
sum. For example,

.. math::

   A(\mathbf{q})\approx
      \sum_{i=1}^{N}w_i\,
      a_i(\mathbf{q}),

where :math:`a_i` is an area density at a sample and :math:`w_i` is its quadrature
weight. AD returns the derivative of this finite sum. If sample locations
and weights are fixed with respect to :math:`\mathbf{q}`, then

.. math::

   \nabla_{\mathbf{q}}A\approx
      \sum_{i=1}^{N}w_i\nabla_{\mathbf{q}}a_i.

As the quadrature is refined, both the value and gradient may converge to
the continuous integral and its derivative under suitable smoothness and
uniform-convergence conditions. A stable gradient at one fixed resolution
does not prove that the gradient is resolved. Repeat the refinement study
for gradients, not only for function values.

If sample positions depend on the parameters, their derivatives must also be
included for the derivative of the fully parameterized sum. Treating the
sampling grid as fixed computes a different sensitivity. Conversely, if the
physical integral is over a fixed domain and the discretization is merely a
numerical device, differentiating arbitrary grid motion may add terms that
do not belong in the intended model unless the quadrature transformation is
handled consistently.

Smooth operations and common singularities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

AD works most straightforwardly when the calculation is composed of
differentiable operations and stays away from singular inputs. Several
geometry operations deserve special attention:

* **Norms and normalization:** :math:`\|\mathbf{v}\|` is differentiable away
  from :math:`\mathbf{v}=0`, but the norm is not differentiable at zero.
  Normalization :math:`\mathbf{v}/\|\mathbf{v}\|` is undefined there and
  ill-conditioned nearby.
* **Cross products:** these are smooth algebraic operations, but a normal
  formed by normalizing a nearly zero cross product is unstable.
* **Determinants:** determinants are smooth in their matrix entries, but
  geometric interpretations change at zero determinant, where a cell or
  coordinate map becomes degenerate.
* **Curvature:** curvature depends on derivatives of tangent or normal
  fields and can be highly sensitive near degeneracy, low regularity, or
  undersampling.
* **Division and inverse operations:** these are differentiable only where
  denominators and matrices remain safely nonzero or invertible.
* **Square roots and inverse trigonometric functions:** their derivatives
  can become unbounded or undefined at domain boundaries; rounding may also
  move computed arguments just outside the mathematical domain.

An AD system may return a finite array even near an ill-conditioned point,
but that does not guarantee the derivative is useful. Inspect denominators,
norms, determinants, and condition indicators alongside the gradient.

Piecewise interpolation and branch boundaries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some functions are smooth within regions but have derivative jumps at
boundaries. Piecewise-linear interpolation is continuous, but its slope
changes at the knots. A derivative exists inside each interval and is
generally not unique exactly at a knot. An AD rule usually differentiates
the branch selected by the current input; it does not produce a unique
classical derivative where the mathematical function has a corner.

In the project's normalized surface-row interpolation, an index is selected
from the interval containing the radial-like input, and coefficient values
are blended linearly within that interval. Within a fixed interval, the
coefficient derivative is the difference between neighboring rows scaled by
the interval width. At row boundaries, that derivative may jump. If the
interpolated value is later used in a smooth angular Fourier evaluation, the
result is still only piecewise smooth with respect to the radial-like
coordinate.

Operations such as :code:`min`, :code:`max`, absolute value, clipping, threshold tests,
and conditional branches are also piecewise differentiable. At a switching
surface where two branches meet, the ordinary derivative may fail to exist
or may depend on the selected convention. AD differentiates the executed
branch or registered primitive rule; it does not remove the kink. A useful
diagnostic is to compare one-sided finite differences around the switching
point.

The derivative selected at a branch boundary can depend on implementation
details such as branch ordering or a primitive's registered derivative
rule. It should not be interpreted as a unique physical sensitivity when
the underlying function has a genuine kink. If optimization repeatedly
crosses such boundaries, options include choosing a smoother interpolation,
reformulating the objective, or using a method designed for nonsmooth
optimization. A smooth surrogate changes the objective and must be validated
against the original discrete calculation.

Frame construction and normalization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Coil frames illustrate a chain of operations with both smooth regions and
singular cases. A centroid frame projects a center-to-coil vector into the
plane perpendicular to the tangent, then normalizes it. If the projected
vector is nearly zero, the normalized radial direction is highly sensitive.
A Frenet frame differentiates the tangent and normalizes curvature; it is
undefined where curvature vanishes. A rotation-minimizing frame is built by
discrete transport and a closure correction, so its derivative with respect
to design parameters includes changes in sampled tangents, rotations, and
the closure correction.

Small parameter changes can cause large frame changes near a degeneracy or
near an ambiguous rotation. Such sensitivity may be real for the chosen
frame rule, even if the centerline barely changes. It may also indicate that
the selected frame convention is unsuitable for the application. Validate
frame derivatives separately from centerline derivatives, and monitor
orthogonality, periodic closure, and the minimum norms used during
normalization.

Curvature-based frame and surface calculations have another subtlety:
principal curvatures are eigenvalues of a shape operator. At an umbilic
point the two principal curvatures coincide, and the principal directions
are not uniquely defined. As parameters vary around such a point, the
individual eigenvectors can rotate sharply or swap labels even when the
surface and the unordered pair of curvature values change smoothly. AD of
an eigensolver can therefore produce unstable derivatives for the
eigenvectors near repeated eigenvalues. If an objective depends only on a
smooth symmetric quantity such as mean or Gaussian curvature, differentiating
that quantity directly may be more stable than differentiating a chosen
principal direction, though regularity still must be checked.

Fixed-topology mesh derivatives versus remeshing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If mesh connectivity is fixed and only vertex coordinates vary smoothly,
many mesh quantities are differentiable. The signed volume of a tetrahedron,
for example, is a polynomial in its vertex coordinates, and its derivative
can be computed directly. A mesh-based objective can therefore be
differentiated with respect to vertex positions or to parameters that move
those vertices, as long as no degeneracy invalidates the downstream formula.

Changing which vertices form a cell is different. Remeshing, changing an
integer resolution, selecting a new triangulation, adding or removing
elements, clipping geometry, or changing topology alters the discrete
structure. These operations are usually not ordinary smooth functions of
the design variables. AD through a fixed connectivity computes a derivative
conditional on that connectivity remaining fixed; it does not predict the
effect of a connectivity switch.

Some algorithms use a fixed-size mesh with smooth weights to approximate a
discrete choice, or use differentiable surrogates for topology changes.
These methods can provide useful optimization directions, but the gradient
belongs to the relaxed approximation. The final discrete geometry must be
re-evaluated and validated after the discrete choices are made.

For a tetrahedron, signed volume is
:math:`V_s=\det[\mathbf{p}_1-\mathbf{p}_0,\mathbf{p}_2-\mathbf{p}_0, \mathbf{p}_3-\mathbf{p}_0]/6`. With fixed vertex indices this is a smooth
polynomial of the point coordinates, so its coordinate gradient is well
defined even when the tetrahedron is inverted. At zero volume, however,
quality measures that divide by volume, normalize face normals, or invert
the element Jacobian can become undefined or ill-conditioned. A smooth
derivative of signed volume does not make a degenerate cell usable.

Similarly, differentiating the field from a fixed set of Biot–Savart
segments gives a derivative of that discrete segment sum. If query points
remain away from the segments and the segment data vary smoothly, this can
provide coil-position sensitivities. At a query on a filament the field is
singular; near it, the derivative can be extremely large. Changing the
number or connectivity of segments during differentiation is a discrete
change and is not captured by the fixed-sum derivative.

Sensitivity interpretation and scaling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The numerical magnitude of a gradient depends on parameter units. If a
parameter changes from meters to millimeters, its numerical derivative
changes by a factor of one thousand. Comparing raw gradient components for
parameters with different units can therefore be misleading.

A useful dimensionless sensitivity for output :math:`L` and parameter :math:`q_i`,
when both are nonzero, is

.. math::

   S_i=\frac{q_i}{L}\frac{\partial L}{\partial q_i}.

It estimates the fractional output change per fractional parameter change.
It is undefined when :math:`L=0` or :math:`q_i=0`, and may be inappropriate for
signed quantities or parameters whose zero has physical meaning. A scaled
gradient can also be formed using characteristic parameter and objective
scales. State the scaling when reporting sensitivities.

The gradient identifies local change, not uncertainty by itself. To infer
uncertainty in an output, one also needs a model of input uncertainty and
correlations. For small perturbations with covariance matrix :math:`\Sigma_q`,
a first-order estimate is

.. math::

   \operatorname{Var}(L)\approx
      \nabla L^T\Sigma_q\nabla L.

This linearized estimate can fail for large uncertainties, strong
nonlinearity, or inputs near a nonsmooth transition.

Gradient verification
^^^^^^^^^^^^^^^^^^^^^

Automatic differentiation should be verified on representative inputs.
For a scalar function and coordinate direction :math:`\mathbf{e}_i`, a central
finite-difference estimate is

.. math::

   \frac{\partial L}{\partial q_i}\approx
      \frac{L(\mathbf{q}+h\mathbf{e}_i)-
            L(\mathbf{q}-h\mathbf{e}_i)}{2h}.

Central differences have truncation error that decreases as :math:`h` shrinks
for a smooth function, but floating-point cancellation grows when :math:`h` is
too small. A range of step sizes is more informative than one selected
value. Agreement should be judged relative to function and gradient scales,
and the test point should be away from interpolation knots and branch
boundaries unless those are specifically being examined.

For many parameters, a directional test is cheaper:

.. math::

   \nabla L(\mathbf{q})\cdot\mathbf{v}
   \approx
   \frac{L(\mathbf{q}+h\mathbf{v})-
         L(\mathbf{q}-h\mathbf{v})}{2h}.

This checks the gradient in one chosen direction. Random normalized
directions can reveal implementation errors, but they do not prove every
component is correct. Also verify structural properties when available:
symmetry derivatives should respect symmetry transformations, translating a
closed geometry should not change its intrinsic area or volume, and changing
a coil's parameterization without changing its physical current path should
preserve its field.

Gradient verification is most informative when the finite-difference
calculation uses an independent path or implementation. If both methods
share the same erroneous approximation, they can agree and still be wrong
relative to the intended continuous quantity.

When testing a vector-valued output, compare Jacobian-vector products
instead of every matrix entry. For a chosen direction :math:`\mathbf{v}`,
compare :math:`J_F\mathbf{v}` against a central difference of
:math:`F(\mathbf{q}\pm h\mathbf{v})`. When testing a scalar objective with many
inputs, compare the gradient's dot product with one or more directions.
These checks scale to large parameter vectors and align with the products
that forward- and reverse-mode AD compute directly.

Use several perturbation magnitudes. For a smooth function, central
differences typically show a region where truncation error has fallen but
roundoff has not yet dominated. If no step size agrees with AD, investigate
branch crossings, invalid geometry, incorrect units, precision, or whether
the compared calculations represent the same discretized function. At a
nondifferentiable knot, report left and right slopes rather than expecting a
single central value to match a unique derivative.

Optimization and gradient meaning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose an objective :math:`L(\mathbf{q})` measures a mismatch between a coil
field and a target field, a surface deviation, or a mesh quality penalty.
Gradient-based optimization uses :math:`\nabla L` to select parameter updates.
The update is meaningful only if the objective is differentiable enough in
the explored region, the parameters are scaled sensibly, and the gradient is
accurate for the discretization used.

A computed gradient can point toward a lower value of the numerical
objective while the physical result worsens if the objective is
under-resolved, the model omits important physics, or the optimization
crosses a nonsmooth topology change. Monitor both objective and geometric
diagnostics during optimization, refine the discretization, and validate
the final design independently of the gradient-based search.

For an update :math:`\delta\mathbf{q}`, the gradient predicts the first-order
objective change

.. math::

   \Delta L_{linear}=\nabla L(\mathbf{q})\cdot\delta\mathbf{q}.

Compare this prediction with the actual change
:math:`L(\mathbf{q}+\delta\mathbf{q})-L(\mathbf{q})`. A large disagreement
can mean the step is too large, the objective is strongly nonlinear, the
iterate crossed a branch boundary, or the gradient is inaccurate. Agreement
for one small step is a useful local check, not proof that the full
optimization is valid or converged.

Worked sensitivity example: area mismatch for a circular boundary
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let a circle's radius :math:`R>0` be the design parameter, and let the
target area be :math:`A_\star`. The geometric area and a squared mismatch objective
are

.. math::

   A(R)=\pi R^2,\qquad
   L(R)=\frac{1}{2}(A(R)-A_\star)^2.

The chain rule gives

.. math::

   \frac{dL}{dR}
   =(A-A_\star)\frac{dA}{dR}
   =2\pi R(\pi R^2-A_\star).

This result has a geometric interpretation. If :math:`A>A_\star`, the
derivative is positive, so a small decrease in radius lowers the objective.
If :math:`A<A_\star`, it is negative and a small increase lowers the objective.
At :math:`A=A_\star`, the first derivative vanishes because the target is
matched. This is a smooth scalar example of how a geometry derivative
becomes an optimization sensitivity.

To verify a computed derivative at a chosen :math:`R`, compare it with

.. math::

   D_h=\frac{L(R+h)-L(R-h)}{2h}

for a sequence of decreasing :math:`h`. Large :math:`h` has truncation error; very
small :math:`h` suffers cancellation and floating-point error. A useful
comparison reports the range of :math:`h` over which the estimate stabilizes,
not only one hand-picked step. In a discretized surface calculation,
also refine angular samples: agreement between AD and finite differences
only verifies the derivative of that discretization, while refinement
addresses whether the discretized objective approximates the intended
continuous one.

The same reasoning becomes more delicate when :math:`R` is replaced by a vector
of Fourier coefficients, a frame-dependent coil cross-section, or a mesh
with selected connectivity. The chain rule still applies to smooth
operations on a fixed path, but a discrete change in mode count, frame
branch, or connectivity has no ordinary derivative. Such choices must be
held fixed during a local sensitivity calculation or treated with a method
designed for discrete decisions.

Summary and bridge to Chapter 15
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Differentiation propagates local changes through a geometry pipeline by the
chain rule. Jacobians describe vector-output sensitivity; gradients describe
scalar objectives; JVPs and VJPs compute useful products without forming a
full matrix. Automatic differentiation gives derivatives of the implemented
operations, but norms, normalization, interpolation knots, conditional
branches, and topology changes impose smoothness limits. Fixed-connectivity
mesh motion can be differentiable even when remeshing is not. Gradients
should be scaled, checked against finite differences or independent
directional tests, and refined along with the underlying geometry and
quadrature.

Chapter 15 broadens this into numerical error analysis and validation. It
distinguishes conditioning from algorithmic error and shows how to build
convergence evidence for geometry, integrals, fields, and sensitivities.


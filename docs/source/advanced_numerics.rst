15. Numerical error, conditioning, and validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Numerical validation: Chapter 15
   :local:
   :depth: 2

Numerical geometry calculations produce approximations. A surface may be
represented by finitely many Fourier modes, evaluated on a finite grid,
interpolated between supplied surfaces, and then integrated or meshed. A
coil field may be approximated by a finite sum of line elements. Each step
can introduce error, and different errors behave differently. This chapter
provides a framework for identifying those sources, distinguishing an
ill-conditioned problem from an inaccurate algorithm, and presenting
evidence that a result is trustworthy for its intended use.

What “error” means
^^^^^^^^^^^^^^^^^^

Let :math:`y` be the exact quantity defined by a mathematical model and
:math:`\widehat{y}` its computed approximation. The **absolute error** is

.. math::

   e_{abs}=|\widehat{y}-y|,

and for :math:`y\ne0`, the **relative error** is

.. math::

   e_{rel}=\frac{|\widehat{y}-y|}{|y|}.

For a vector or field, use a stated norm, such as the Euclidean norm for one
vector or a weighted norm over sampled points. Relative error can be
misleading when the reference value is near zero; report an absolute error
or a scale-aware normalized error as well. The word “error” is incomplete
unless one specifies the reference, quantity, norm, units, and domain over
which it is measured.

In applied modeling, the exact physical truth is often unknown. It is useful
to distinguish the exact solution of the chosen mathematical model from the
real device or experiment. A numerical approximation may be close to the
model solution but still differ from physical reality because the model or
input data are imperfect.

Sources of numerical and modeling error
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Geometry pipelines commonly contain several sources of discrepancy:

* **Input or data error:** coefficients, units, coordinate conventions, or
  selected boundary surfaces may be incorrect or incomplete.
* **Modeling error:** the mathematical model omits relevant physical or
  geometric effects, such as finite conductor current distribution in a
  filament field model.
* **Representation error:** a finite Fourier basis, spline, or polygonal
  mesh cannot exactly represent the intended continuous geometry.
* **Interpolation error:** values between supplied surfaces or samples are
  estimated by a chosen interpolation rule.
* **Differentiation error:** derivative calculations may be inaccurate due
  to finite differences, noisy data, representation limits, or sensitivity
  near degeneracies. Automatic differentiation removes finite-difference
  step error for the implemented program but not the other sources.
* **Quadrature error:** integrals are approximated by finite weighted sums.
* **Meshing error:** straight elements approximate curved boundaries, and
  finite cell size limits geometric resolution.
* **Floating-point error:** finite precision rounds arithmetic and can
  affect cancellation, normalization, and ill-conditioned operations.
* **Algorithmic error:** an implementation may use an incorrect formula,
  index ordering, orientation, or boundary treatment.

These categories can interact. For example, truncating a high Fourier mode
changes the geometry and its derivatives; the derivative change then
affects the area integrand, whose quadrature error may also change. An error
budget is therefore a reasoning tool, not always a sum of independent
numbers. To identify dominant sources, vary one numerical choice at a time
where practical and compare against independent references.

Conditioning versus algorithm accuracy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Conditioning** describes sensitivity inherent in the problem. A problem is
well-conditioned if small input perturbations cause small relative output
changes; it is ill-conditioned if tiny input changes can cause large output
changes. **Algorithm stability** describes whether the numerical method
introduces much more error than the problem's conditioning requires.
**Accuracy** describes how close the computed result is to the chosen
reference. These are related but distinct:

* An ill-conditioned problem can yield a sensitive answer even with a
  stable, correctly implemented algorithm.
* A well-conditioned problem can still be computed inaccurately by a buggy
  or unstable algorithm.
* A stable algorithm can return a result with large error if its input data
  or model are inaccurate.

For an invertible linear problem :math:`A\mathbf{x}=\mathbf{b}`, a rough
first-order relationship is that relative error in the solution can be
amplified by the condition number :math:`\kappa(A)` times relative perturbations
in the data. Geometry has analogous cases: near-parallel tangent vectors
make normals sensitive; nearly flat tetrahedra make inverse element maps
sensitive; a query close to a filament makes the magnetic field highly
sensitive to coil position.

Conditioning also depends on units and parameter scales. Rescaling a
coordinate can change a matrix condition number without changing the
physical geometry. Before interpreting a condition metric, nondimensionalize
or otherwise state the chosen scales and norm.

Floating-point arithmetic and cancellation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Computers store numbers with finite precision. Most real numbers cannot be
represented exactly, so arithmetic results are rounded. The spacing between
representable values depends on both the floating-point format and the
magnitude of the number. Small terms added to a much larger value may have
little or no effect after rounding.

**Cancellation** occurs when large contributions with opposite signs are
added to produce a small result. The individual values may be accurate, but
the small residual can have large relative error. This can occur in magnetic
field sums where coil contributions partly cancel, in differences of nearby
surface positions, or in determinants formed from nearly dependent edge
vectors.

Common precautions include using consistent units and scales, avoiding
needless subtraction of nearly equal large values, accumulating sums with
care when many terms are present, and inspecting absolute as well as
relative errors. Increasing precision can help with roundoff, but it does
not fix truncation, interpolation, model, or conditioning errors. A result
that changes significantly with precision may be roundoff-sensitive; a
result that stays wrong at higher precision likely has another cause.

Worked convergence study: polygon length of a circle
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A regular circle gives a case where the exact answer is known and the
discretization error can be derived. For a unit circle, the exact
circumference is :math:`2\pi`. An inscribed regular :math:`N`-gon has side
length :math:`2\sin(\pi/N)`, so its perimeter is

.. math::

   L_N=2N\sin(\pi/N).

Because every chord is shorter than its corresponding arc,
:math:`L_N<2\pi`.
Using the Taylor expansion of sine gives

.. math::

   L_N=2\pi-\frac{\pi^3}{3N^2}+O(N^{-4}),

so the leading error is second order in :math:`1/N`. Approximate values are:

.. list-table:: Inscribed polygon convergence for a unit circle
   :header-rows: 1
   :widths: 15 25 30 30

   * - :math:`N`
     - :math:`L_N`
     - Absolute error :math:`2\pi-L_N`
     - Error ratio to next row
   * - 8
     - 6.122934
     - 0.160251
     - approximately 3.98
   * - 16
     - 6.242890
     - 0.040295
     - approximately 3.99
   * - 32
     - 6.273097
     - 0.010088
     - approximately 3.99
   * - 64
     - 6.280662
     - 0.002523
     - —

Doubling :math:`N` reduces the asymptotic error by about four, consistent with
second-order convergence. This is stronger evidence than saying the last
two perimeters “look close,” because it checks the pattern against an
independently known exact answer. In a project workflow, the exact answer is
often unavailable; then use an analytic special case where possible,
otherwise compare multiple refinements, an independent method, and local
error indicators. A stable global perimeter alone can still hide a local
geometric defect.

Convergence studies
^^^^^^^^^^^^^^^^^^^

A convergence study asks whether a computed quantity approaches a stable
limit as a numerical resolution is increased. Let :math:`Q_h` denote a result
computed with characteristic spacing :math:`h`. For a method with algebraic
error :math:`Q_h=Q+C h^p+o(h^p)`, :math:`p` is the convergence order. If results
are available at :math:`h` and :math:`h/2`, an observed order can be estimated by

.. math::

   p_{obs}=\log_2\left|
       \frac{Q_h-Q_{h/2}}{Q_{h/2}-Q_{h/4}}\right|,

using three resolutions. This estimate is meaningful only when the
calculations are in an asymptotic regime, the differences are not dominated
by roundoff, and the same method and quantity are compared at every level.

For a periodic analytic Fourier representation with trapezoidal quadrature,
convergence may be faster than any fixed algebraic order. In that case,
observed algebraic order can increase with refinement and is not a stable
single number. Convergence should be assessed from the sequence of values
and errors, not by demanding one universal order.

In stellarator geometry, refine separate resolutions independently:

* increase retained Fourier modes to assess representation or fitting error;
* increase angular evaluation samples to assess aliasing and quadrature;
* increase radial surface samples or alter interpolation to assess
  interpolation error;
* refine surface triangulation to assess boundary approximation;
* refine tetrahedra to assess volume discretization and cell quality;
* increase coil samples to assess Biot–Savart quadrature;
* refine frame samples to assess rotation-minimizing frame transport.

Changing all of these at once can show that the final answer changes, but it
does not identify why. A one-factor-at-a-time study is diagnostically clear;
after major sources are understood, combined refinement can check the full
pipeline.

Example: convergence of an integrated surface quantity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose the area of a Fourier surface is evaluated by a periodic trapezoidal
rule. Compute :math:`A_{N_\theta,N_\phi}` on successively refined angular grids,
keeping the source coefficients fixed. Compare the changes in area and also
inspect the local area density. If the area stabilizes but a small region's
area density continues to vary, the global integral may be insensitive to a
localized error. Next increase Fourier mode resolution or compare against a
higher-resolution source representation to separate quadrature convergence
from representation convergence.

One useful report is a table of resolution and result, with differences
between successive levels and an estimated tolerance. The last two values
being close is evidence of convergence, but it is not a rigorous error bound
unless the method's error behavior is understood. If values oscillate, check
aliasing, endpoint duplication, periodic seams, and whether the grids are
commensurate with the retained modes.

Independent checks and cross-validation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Agreement between independent methods is stronger evidence than repeating
the same calculation at the same resolution. Whenever practical, calculate
the same quantity through methods with different error mechanisms:

* compare boundary-integral volume with volume from a three-coordinate
  Jacobian or a tetrahedral mesh;
* compare analytic or automatic derivatives with refined finite differences
  at well-conditioned points;
* compare a discrete field approximation with a known analytic field for a
  simple geometry;
* compare a Fourier surface with the source samples on a denser grid not
  used to fit its coefficients;
* compare total mesh volume with a separate surface-based volume estimate;
* compare two valid vector fields in the divergence theorem that yield the
  same exact volume.

Independent methods can still share assumptions or implementation pieces.
For example, two volume calculations may use the same incorrect surface
coordinates, and therefore agree while both describe the wrong input. State
what is independent and what is shared. Cross-validation against held-out
samples is useful when fitting: reserve points not used in the fit and
measure errors there, especially in high-curvature regions and near seams.

Geometric invariants and sanity checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An invariant is a quantity that should remain unchanged under a specified
transformation. Invariants make useful tests because they can detect
inconsistency without requiring a full reference solution. Examples include:

* translating a closed surface changes its coordinates but not its area or
  enclosed volume;
* rotating a surface and rotating all associated vectors together preserves
  its lengths, area, volume magnitude, and curvature magnitudes;
* reversing a curve parameter and reversing its current sign preserves the
  same physical Biot–Savart field;
* shifting a periodic angle by one full period leaves the geometry
  unchanged;
* applying a true field-period symmetry maps geometry to the corresponding
  rotated sector;
* summing volumes of a conforming partition should agree with the volume of
  the union, up to discretization error and boundary conventions.

Sanity checks also include units and expected scale. Surface area should
scale like length squared and volume like length cubed. If all coordinates
are scaled by :math:`c>0`, then area scales by :math:`c^2`, volume by :math:`c^3`,
curve curvature by :math:`1/c`, and Gaussian curvature by :math:`1/c^2`. Under the
filament model, scaling all coil coordinates and query distances by :math:`c`
while keeping current fixed scales magnetic field by :math:`1/c`. These scaling
laws are excellent tests for missing factors and inconsistent units.

Verification, validation, and uncertainty
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Verification** asks whether the code correctly implements its stated
mathematical method: “Are we solving the equations right?” Examples include
unit tests against analytic geometries, checking derivative formulas,
conservation identities, connectivity invariants, and convergence under
refinement.

**Validation** asks whether the mathematical model and inputs adequately
represent the intended physical system: “Are these the right equations and
data for the question?” Examples include comparing equilibrium geometry
against trusted solver output, confirming that the correct LCFS was selected,
or comparing predicted magnetic fields with independent measurements.

Verification cannot establish physical validity, and validation cannot
replace checking that the code implements its own method correctly. A
trusted input can be mishandled by a code bug; perfectly verified code can
faithfully compute an inadequate model.

Uncertainty analysis goes one step further by asking how uncertainty in
inputs and assumptions propagates to the reported output. It may combine
input uncertainty, discretization uncertainty, and model uncertainty, but
these should not be collapsed into one unexplained tolerance. Sensitivity
gradients can estimate local propagation for small perturbations; larger or
nonnormal uncertainties may require sampling or other analysis.

Error tolerances and stopping criteria
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A tolerance should be tied to the intended decision. If two geometry
representations differ by a small amount relative to the clearance required
between components, the difference may be acceptable for one application
and unacceptable for another. Report both absolute and relative scales when
the reference can be near zero.

For iterative refinement, a stopping criterion might require

.. math::

   |Q_{fine}-Q_{coarse}|\le
      \epsilon_{abs}+\epsilon_{rel}|Q_{fine}|,

where :math:`\epsilon_{abs}` and :math:`\epsilon_{rel}` are chosen tolerances.
This criterion controls the observed difference between two resolutions,
not necessarily the true error. It should be combined with a convergence
pattern, independent checks, and adequate local resolution.

For vector or geometric outputs, define the norm and sampling measure. A
root-mean-square pointwise error can hide a large local maximum; a maximum
error can be dominated by one poorly resolved point. It is often useful to
report both a global norm and a local worst-case measure, especially for
clearance, normal deviation, and mesh quality.

Reproducible reporting
^^^^^^^^^^^^^^^^^^^^^^^

A numerical result is easier to assess and reproduce when its report records:

* input data provenance, equilibrium conventions, units, and selected
  surface or coil definitions;
* representation choices, including Fourier mode limits and symmetry;
* interpolation, resampling, and fitting methods;
* quadrature and mesh resolutions, periodic endpoint conventions, and
  symmetry-sector multipliers;
* derivative method and any branch or topology assumptions;
* error metrics, norms, tolerances, and convergence tables;
* software version, precision, hardware-dependent settings when relevant,
  and random seeds for stochastic procedures;
* checks performed, known failure modes, and quantities not validated.

This information distinguishes a result that is merely reproducible from
one whose accuracy has been assessed. Reproducibility means the stated
procedure can be repeated; validation evidence means there is reason to
trust the result for its stated purpose.

Summary and bridge to Chapter 16
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Numerical error can enter through data, model assumptions, finite
representations, interpolation, quadrature, meshing, derivatives, and
floating-point arithmetic. Conditioning describes the sensitivity of the
problem itself; stability and accuracy describe properties of the method
and result. Convergence studies should vary relevant resolutions separately
and measure the quantities actually used. Independent calculations,
invariants, scaling laws, and analytic benchmarks provide complementary
evidence. Verification checks implementation, validation checks physical
relevance, and reproducible reporting states the assumptions and tolerances
behind a result.

Chapter 16 maps the mathematics from this guide back to the project's code
and data flow. It connects equations to concrete representations and
algorithms without confusing an implementation detail with a mathematical
guarantee.


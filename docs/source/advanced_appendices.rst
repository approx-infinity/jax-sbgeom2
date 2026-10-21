Appendices
==========

.. contents:: Appendices
   :local:
   :depth: 2

The appendices collect conventions and working references that are useful
across several chapters. They complement the derivations in the main text:
an identity is only useful after its assumptions, coordinate basis, and sign
convention have been checked.

Appendix A: notation, symbols, and units
----------------------------------------

The same letter can mean different things in different mathematical
contexts. This table states the conventions used in this guide. A function
or implementation may use a different local name; when that happens, follow
the API and translate the symbols explicitly.

.. list-table:: Frequently used symbols
   :header-rows: 1
   :widths: 16 34 24 26

   * - Symbol
     - Meaning
     - Typical units
     - Notes
   * - :math:`s`
     - Surface-family or radial-like label
     - dimensionless
     - Its interpretation must be checked; it may be a row label, normalized flux, or another parameter.
   * - :math:`\theta`
     - Poloidal angular coordinate
     - radians
     - Periodic with period :math:`2\pi` under the usual convention.
   * - :math:`\phi`
     - Toroidal angular coordinate
     - radians
     - May be geometric or cylindrical toroidal angle; confirm the convention.
   * - :math:`\varphi`
     - Cylindrical azimuth
     - radians
     - Kept distinct from a parameter named :math:`\phi` when ambiguity matters.
   * - :math:`R,Z`
     - Cylindrical radius and vertical coordinate
     - length
     - Usually metres in SI workflows.
   * - :math:`\mathbf{x}`
     - Cartesian position
     - length
     - Often :math:`(x,y,z)`.
   * - :math:`\mathbf{r}(u,v)`
     - Parametrized surface position
     - length
     - Parameters need not be physical distances.
   * - :math:`\mathbf{r}_u,\mathbf{r}_v`
     - Surface tangent vectors
     - length per parameter unit
     - For angular parameters, length per radian.
   * - :math:`g_{ij}`
     - Metric tensor coefficients
     - depends on parameters
     - Convert parameter-space lengths into physical lengths.
   * - :math:`J`
     - Jacobian or oriented volume factor
     - context-dependent
     - Identify the mapping and determinant meant.
   * - :math:`\kappa`
     - Curvature
     - inverse length
     - Sign depends on the chosen normal and convention.
   * - :math:`\mathbf{B}`
     - Magnetic flux density
     - tesla (T)
     - Retain its physical definition when comparing sources.
   * - :math:`\mu_0`
     - Vacuum permeability
     - T m A\ :sup:`-1`
     - Use the unit system and physical constants adopted by the environment.
   * - :math:`I`
     - Electric current
     - ampere (A)
     - A signed value may encode current direction.
   * - :math:`M,N`
     - Fourier mode indices
     - dimensionless integers
     - Which index multiplies which angle is convention-specific.
   * - :math:`N_{\rm fp}`
     - Number of field periods
     - dimensionless integer
     - Distinguish this from mode number or toroidal sample count.
   * - :math:`\Delta V`
     - Cell or element volume
     - length\ :sup:`3`
     - Its sign can encode orientation before taking an absolute value.

Coordinate and unit conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In cylindrical coordinates, the usual right-handed conversion is

.. math::

   x=R\cos\varphi,\qquad y=R\sin\varphi,\qquad z=Z.

Here :math:`R` is nonnegative radius and :math:`\varphi` is the geometric
azimuth about the Cartesian :math:`z` axis. If a file or routine uses a
different axis, angle sign, or origin, the conversion and all
orientation-dependent quantities must change with it.

Angles are conventionally supplied in radians. A derivative with respect to
an angle carries units of length per radian, even though software often
treats radians as dimensionless. A derivative with respect to a length has
different physical units. This distinction matters when comparing metrics,
curvature, and finite differences.

Use one length unit consistently. Converting coordinates from metres to
millimetres scales areas by :math:`10^6` and volumes by :math:`10^9`, while
curvature scales inversely with length. For magnetic-field calculations,
also verify current units and the unit convention for :math:`\mu_0`. A
geometrically plausible plot cannot reveal a uniform unit error.

Appendix B: identity reference
------------------------------

These identities are quick references for interpreting the derivations.
Vectors and cross products use a right-handed Cartesian basis unless stated
otherwise.

Fourier representation and differentiation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A real Fourier series in two periodic coordinates may be written as

.. math::

   f(\theta,\phi)=\sum_{m,n}\left[a_{mn}\cos(m\theta-n\phi)
   +b_{mn}\sin(m\theta-n\phi)\right].

For :math:`\alpha=m\theta-n\phi`,

.. math::

   \partial_\theta\cos\alpha=-m\sin\alpha,\qquad
   \partial_\phi\cos\alpha=n\sin\alpha,

   \partial_\theta\sin\alpha=m\cos\alpha,\qquad
   \partial_\phi\sin\alpha=-n\cos\alpha.

These signs follow from the chosen phase. Replacing it with
:math:`m\theta+n\phi` changes the toroidal derivative signs. Integer modes
are periodic over :math:`2\pi`; a truncated series is smooth in its angles,
but truncation error remains and can be large when important high modes are
omitted.

Vector products, area, and volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For three-dimensional vectors,

.. math::

   \mathbf{a}\cdot(\mathbf{b}\times\mathbf{c})
   =\det[\mathbf{a}\;\mathbf{b}\;\mathbf{c}].

The scalar triple product is signed: swapping two vectors reverses its
sign. Its absolute value is the parallelepiped volume; division by six gives
the tetrahedron volume formed from three edge vectors. Keeping the sign
helps detect inverted or inconsistently oriented elements.

For a regular parametrized surface :math:`\mathbf{r}(u,v)`,

.. math::

   dA=\lVert\mathbf{r}_u\times\mathbf{r}_v\rVert\,du\,dv.

The cross product is oriented, and reversing parameter order reverses the
normal. The metric coefficients

.. math::

   E=\mathbf{r}_u\cdot\mathbf{r}_u,\qquad
   F=\mathbf{r}_u\cdot\mathbf{r}_v,\qquad
   G=\mathbf{r}_v\cdot\mathbf{r}_v

satisfy

.. math::

   EG-F^2=\lVert\mathbf{r}_u\times\mathbf{r}_v\rVert^2.

This connects the metric determinant to geometric area. If it is zero, the
parametrization loses rank and is not a regular surface chart there.

For a differentiable map :math:`\mathbf{x}(q_1,q_2,q_3)`, the local volume
scale is :math:`|\det D\mathbf{x}|`. The determinant sign records local
orientation; its absolute value records volume scaling. A zero determinant
indicates collapse, while a small determinant can indicate poor
conditioning.

Differentiation of a normalized vector
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For nonzero :math:`\mathbf{v}(t)`, define
:math:`\widehat{\mathbf{v}}=\mathbf{v}/\lVert\mathbf{v}\rVert`. Then

.. math::

   \frac{d\widehat{\mathbf{v}}}{dt}
   =\frac{1}{\lVert\mathbf{v}\rVert}
   \left(I-\widehat{\mathbf{v}}\widehat{\mathbf{v}}^{\mathsf T}\right)
   \frac{d\mathbf{v}}{dt}.

The matrix projects changes onto the plane perpendicular to the normalized
vector. The factor :math:`1/\lVert\mathbf{v}\rVert` also shows why the
derivative becomes ill-conditioned as the original vector approaches zero.

Metric inverse and surface gradient
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a regular surface chart, let

.. math::

   g=\begin{bmatrix}E&F\\F&G\end{bmatrix},\qquad
   \det g=EG-F^2>0,\qquad
   g^{-1}=\frac{1}{EG-F^2}\begin{bmatrix}G&-F\\-F&E\end{bmatrix}.

For a scalar field :math:`f(u,v)`, its surface gradient is the tangent
vector whose inner product with each tangent gives the corresponding
directional derivative:

.. math::

   \nabla_S f=\mathbf{r}_u f^u+\mathbf{r}_v f^v,\qquad
   \begin{bmatrix}f^u\\f^v\end{bmatrix}
   =g^{-1}\begin{bmatrix}f_u\\f_v\end{bmatrix}.

The inverse metric converts coordinate derivatives into a geometric
tangent gradient. Near a singular chart, its entries can become large.

Curvature reminders
^^^^^^^^^^^^^^^^^^^

For a regular curve :math:`\mathbf{r}(t)` in three dimensions,

.. math::

   \kappa=\frac{\lVert\mathbf{r}'\times\mathbf{r}''\rVert}
   {\lVert\mathbf{r}'\rVert^3}.

The curvature magnitude is independent of regular reparameterization, but
the formula is ill-conditioned when speed is very small. Surface curvature
uses first and second derivatives plus a chosen normal; check that normal
before transferring any signed formula between conventions.

Appendix C: assumptions and failure modes
------------------------------------------

The checklist links assumptions to symptoms. A symptom is evidence to
investigate, not proof of a unique cause.

.. list-table:: Assumptions, symptoms, and useful checks
   :header-rows: 1
   :widths: 25 30 25 20

   * - Assumption
     - Possible symptom
     - Useful check
     - Topics
   * - Fourier coefficients and phase match the input convention
     - Twisted, mirrored, or phase-shifted surface
     - Evaluate known points and inspect mode indices and signs
     - Fourier surfaces, conversion
   * - Coordinates use the expected units and axes
     - Correct shape at wrong scale, or reflected geometry
     - Compare known extent and a right-handed test point
     - Coordinate maps, export
   * - Surface chart has full rank
     - Unstable normals, large metric values, curvature spikes
     - Inspect :math:`\lVert\mathbf{r}_u\times\mathbf{r}_v\rVert` and metric determinant
     - Differential geometry
   * - Normalized vector stays away from zero
     - NaNs, direction flips, unstable gradients
     - Inspect pre-normalization norms
     - Frames, normals, extensions
   * - Extension direction meets the target transversely
     - Large thickness gradients, folds, self-intersections
     - Check direction-surface angle and minimum separation
     - Surface extension
   * - Angular sampling resolves important modes
     - Aliasing, ripples, inaccurate derivatives or integrals
     - Refine angular grids and compare observables
     - Fourier evaluation, meshing
   * - Interpolation nodes and query domain are understood
     - Oscillations, clamping, discontinuous slopes
     - Inspect node spacing, query range, and interpolation policy
     - Conversion, numerical helpers
   * - Periodic endpoint policy is consistent
     - Duplicate seam nodes, holes, mismatched closing face
     - Check endpoint inclusion and index wrapping
     - Periodic meshing
   * - Connectivity agrees with vertex orientation
     - Negative signed volumes, inside-out normals
     - Compute signed areas and volumes before absolute values
     - Surface and volume meshes
   * - Mesh elements have adequate quality and matching interfaces
     - Slivers, poor solver behavior, gaps, overlaps
     - Measure quality and compare shared interface coordinates
     - Meshing, export
   * - Coil centerline is regular and parameterized consistently
     - Unstable tangents or frames, uneven discretization error
     - Inspect segment lengths and tangent norms
     - Coil geometry
   * - Field queries are separated from ideal filament sources
     - Very large or divergent values and gradients
     - Check source distance; use a finite-conductor model when needed
     - Biot–Savart field
   * - AD follows a smooth fixed computational path
     - Sensitivity jumps or gradients disagree with perturbations
     - Locate branches, clipping, sorting, topology changes, degeneracies
     - Differentiability
   * - Export preserves units, orientation, labels, and topology
     - Wrong scale, missing regions, invalid boundaries
     - Re-import and validate with the consuming tool
     - Application interfaces

Numerical checks beyond visual inspection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Plots reveal gross errors but may miss small gaps, inverted elements,
uniform scale errors, or field singularities. Pair visual checks with
quantitative evidence:

* Compare positions, derivatives, or fields at independently chosen points,
  including boundaries and periodic seams.
* Check invariants such as periodic closure, expected symmetries, positive
  area, finite values, and consistent orientation.
* Refine angular, radial, and coil discretizations separately so the
  dominant error source can be identified.
* Compare against an analytic special case or independent implementation
  where available.
* Track absolute and relative errors. Relative error is misleading near a
  true zero; absolute error alone hides scale dependence.
* Record input data, units, sampling choices, and software version for
  reproducibility.

Appendix D: further reading and a study path
--------------------------------------------

The sequence below is organized by prerequisite. It suggests subject areas
and a practical order of study rather than requiring one specific textbook;
notation and conventions vary among references.

Calculus and linear algebra
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Review functions, limits, derivatives, integrals, vectors, matrices,
eigenvalues, and least squares. The most useful tools here are the chain
rule, partial derivatives, Taylor approximation, matrix rank, determinants,
and linear systems. Work first with one input variable, then repeat the
ideas for maps with two or three inputs.

Vector calculus and differential geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Study parametrized curves and surfaces, tangent spaces, normals, metric
coefficients, area and volume elements, and curvature. Keep a circle,
cylinder, or torus beside each abstract definition. Deriving its tangents
and metric directly makes coordinate singularities and orientation choices
concrete.

Fourier analysis and periodic geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Review trigonometric and complex Fourier series, orthogonality,
differentiation of modes, truncation, sampling, and aliasing. Then connect
mode bandwidth to angular resolution and to errors in derived quantities.

Numerical analysis and scientific computing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Useful topics include interpolation, quadrature, finite differences,
conditioning, floating-point error, mesh quality, convergence studies,
and automatic differentiation. Separate consistency (representing the
intended equations), stability (controlling perturbations), and convergence
(approaching the target under refinement): these are distinct properties.

Magnetostatics and filament fields
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Review current elements, the Biot–Savart law, line-integral orientation,
and the difference between a mathematical filament and a finite
cross-section conductor. A segment sum approximates a chosen source model;
it does not by itself represent conductor thickness or every physical
effect.

Equilibrium data and stellarator geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For VMEC-like data, learn nested magnetic surfaces, flux labels, field
periods, Fourier mode conventions, and equilibrium-file metadata. A symbol
such as radial coordinate or toroidal angle does not determine its physical
interpretation without the domain definition.

A practical progression
^^^^^^^^^^^^^^^^^^^^^^^^

#. Derive and differentiate a circle and a periodic Fourier curve by hand.
#. Parametrize a torus; compute tangents, normal, metric, and area element;
   identify singular parameter locations.
#. Sample the torus at increasing resolutions and observe convergence of
   positions and derived quantities.
#. Construct a small oriented mesh and compute signed areas and volumes.
#. Approximate the field of a circular current loop and vary segment count
   and query distance.
#. Differentiate a smooth scalar quantity with AD and compare against
   finite differences away from branches and singularities.
#. Trace the same concepts through project data structures and workflows.

This progression links familiar analytic examples to richer project
representations without assuming that successful execution alone proves
mathematical correctness.


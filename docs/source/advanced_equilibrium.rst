7. Flux-coordinate surfaces and equilibrium data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Equilibrium data and interpolation: Chapters 7–8
   :local:
   :depth: 2

A Fourier surface describes a shape, but a flux surface has a physical role
in a magnetic equilibrium: the magnetic field lies tangent to it. This
chapter explains the relationship between that physical idea, the
coordinates used to label a family of surfaces, and the geometric data that
the project evaluates. The distinction is important. A collection of
geometrically nested surfaces can be useful for engineering calculations,
but geometry alone does not determine the magnetic field or prove that the
surfaces solve an equilibrium model.

Magnetic fields and flux surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The magnetic field at a point is a vector :math:`\mathbf{B}`. A field line is a
curve whose tangent points along the field. If :math:`\mathbf{x}(\lambda)` is
parameterized by any increasing parameter :math:`\lambda`, a field line obeys

.. math::

   \frac{d\mathbf{x}}{d\lambda}
      = c(\lambda)\,\mathbf{B}(\mathbf{x}(\lambda)),

where the nonzero scalar :math:`c` changes only the speed at which the curve is
traversed, not its geometric path. A magnetic surface is a surface that field
lines do not cross. If the surface is a level set of a scalar label :math:`\psi`,
then its normal is parallel to :math:`\nabla\psi`, and tangency of the field
means

.. math::

   \mathbf{B}\cdot\nabla\psi=0.

This equation says that moving along the field does not change the surface
label. A **nested family** is a set of such surfaces ordered by :math:`\psi`,
with one surface inside another and no intersections between neighboring
surfaces. Nested surfaces are a property of the equilibrium being
represented; they are not guaranteed merely by writing each surface as a
Fourier series.

In ideal magnetohydrodynamic equilibrium, pressure gradients and magnetic
forces balance. One common form of the force-balance equation is

.. math::

   \nabla p = \mathbf{J}\times\mathbf{B},
   \qquad
   \mathbf{J}=\frac{1}{\mu_0}\nabla\times\mathbf{B},

where :math:`p` is pressure, :math:`\mathbf{J}` is current density, and :math:`\mu_0`
is the vacuum permeability in SI units. Equilibrium solvers impose physical
equations and constraints to determine field and surface data. The geometry
library can consume geometric output from such a calculation, but evaluating
the surface map is not itself a solution of force balance.

What a flux label measures
^^^^^^^^^^^^^^^^^^^^^^^^^^

The symbol :math:`\psi` often denotes magnetic flux through a surface bounded
by a closed curve, but conventions differ: some authors use toroidal flux,
some use poloidal flux, and factors such as :math:`2\pi` may be included or
omitted. Flux has physical units of webers in SI. A normalized label may be
formed from a flux value and a reference or boundary value, making it
dimensionless. A radial-like coordinate may then be defined as the square
root of normalized flux so that, in simple near-axis situations, it behaves
approximately like a minor-radius coordinate. These relationships depend on
the equilibrium convention and should be verified in the file or its
documentation.

The project API describes its surface argument :math:`s` as a “surface index or
normalized flux label.” Those interpretations are not interchangeable
without context. If :math:`s` is an array row or an index mapped onto the stored
surfaces, equal steps in :math:`s` mean equal index spacing. They do not imply
equal physical distance, equal flux increments, or equal enclosed-volume
increments. If :math:`s` is a normalized flux coordinate, its physical meaning
comes from the source equilibrium's definition. The project uses :math:`s` to
select or interpolate geometry; users must know which interpretation their
particular object and data provide.

Even when :math:`s` is dimensionless, it is not necessarily a geometric radius.
The physical distance between surfaces :math:`s` and :math:`s+ds` depends on the
derivative of the embedding with respect to :math:`s` and varies with angle.
Likewise, doubling a flux label does not generally double the physical
minor radius. Use the coordinate map or an explicit radial definition when a
physical distance is needed.

Toroidal and poloidal angles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On a toroidal surface, two periodic angles are used to locate a point. A
**poloidal angle** goes around a cross-section; a **toroidal angle** goes
around the long way of the torus. In a Fourier representation, they are
parameters of the map

.. math::

   (\theta,\phi)\longmapsto
   \mathbf{x}(s,\theta,\phi).

The names describe the broad directions of travel, but the exact definition
of each angle is a coordinate convention. A poloidal angle can be chosen to
make particular field-line or geometric properties simple; different
coordinates can label the same physical surface with different angular
values. The angle's rate of change along a field line, and quantities such as
rotational transform or safety factor, depend on the magnetic field and the
coordinate convention. They cannot be inferred from surface points alone.

The project evaluates the VMEC-like cylindrical representation described in
Chapter 6 and uses a field-period count :math:`N_{fp}`. In that convention the
toroidal angle has a fundamental field-period interval commonly
:math:`0\le\phi<2\pi/N_{fp}`, while the toroidal mode phase includes the
corresponding :math:`N_{fp}` factor. A full device consists of repeated field
periods when the equilibrium has that symmetry. Confusing a single field
period with the full :math:`2\pi` toroidal range can produce a geometry that is
too short, a duplicated sector, or an incorrect integration factor.

The magnetic axis and the coordinate origin
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a nested toroidal family, the **magnetic axis** is the central closed
field line approached as the surfaces shrink inward. It is a curve, not
usually a single point in three-dimensional space. Near the axis, the
cross-sectional size of the surfaces tends to zero. At the axis itself,
the poloidal angle has no unique physical meaning: every angle can collapse
to the same limiting location on a cross-section.

This produces a coordinate singularity. For a full coordinate map
:math:`\mathbf{x}(s,\theta,\phi)`, one tangent direction associated with
changing :math:`\theta` can vanish as the minor radius tends to zero. The
three-dimensional coordinate Jacobian then becomes zero or ill-conditioned.
This does not imply that the magnetic axis curve is physically singular; it
means these coordinates are not a regular chart at the axis. A fixed
nonzero-radius surface can still be regular even though the coordinate
system that includes the axis degenerates in the limit.

This distinction matters for sampling and interpolation. Values near the
axis may need special treatment, and the angular Fourier coefficients may
obey regularity relationships that are not obvious from a generic surface
formula. A radial interpolation that is harmless away from the axis can
produce nonphysical angular dependence if it does not respect those limits.
The precise regularity conditions depend on the equilibrium representation.

The last closed flux surface and the boundary
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **last closed flux surface (LCFS)** is the outermost surface in a family
of closed magnetic surfaces that confine the plasma in the equilibrium
description. It is an important reference for engineering geometry because
blankets, vessel components, and coils may be positioned relative to it.
However, the LCFS is a physical/equilibrium designation, not just “the last
row of any surface array.” A data file may include extra surfaces, omit the
boundary, use a selected subset, or arrange rows differently. Confirm which
surface corresponds to the intended boundary from metadata and the source
workflow.

The LCFS also does not necessarily equal a material wall or every boundary
used in a device model. It bounds the modeled closed-flux region. Outside it
may be a region with open field lines, a scrape-off layer, a vacuum region,
or a separately modeled extension. A geometry tool can extend the LCFS by
normal offsets or other rules, but the resulting extension is a geometric
construction, not automatically an equilibrium magnetic surface. Chapter
10 discusses the mathematical behavior of those offsets.

Nestedness and regularity checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If a sequence of surfaces is intended to be nested, neighboring surfaces
should maintain a consistent inside/outside ordering. There are several
ways this can fail:

* two surfaces can intersect or touch;
* a surface can fold so that its parameterization doubles back;
* the nominal radial ordering can reverse in a local region;
* coarse sampling can hide an intersection between grid points;
* interpolation between valid input surfaces can create an invalid
  intermediate surface.

Local checks include the rank and area scale of each surface map, as
described in Chapters 3 and 4. For a full family, one can also evaluate
cross-surface separation or the sign of an oriented volume Jacobian. Global
checks should account for the periodic seams and should be repeated with
increased sampling resolution. A positive local area element alone does
not prove that distinct surfaces do not intersect globally.

The family can be interpreted as a three-coordinate map
:math:`\mathbf{x}(s,\theta,\phi)`. Its Jacobian determinant describes local
volume change from coordinate increments to physical volume. If this
determinant vanishes, the coordinate map locally collapses a direction;
if its sign changes, orientation or radial ordering may have reversed. Near
the magnetic axis, vanishing is expected from the angular-coordinate
degeneracy. Elsewhere, unexpected zeros or sign changes deserve
investigation. Again, this is a diagnostic of the coordinate map and does
not independently establish physical equilibrium quality.

Geometry representation versus equilibrium solution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Fourier surface representation provides a map from parameters to
positions. With enough coefficients, it can also provide derivatives,
normals, curvature, area, and volume. These are geometric consequences of
the represented map. They do not determine the magnetic field :math:`\mathbf{B}`,
pressure :math:`p`, current density :math:`\mathbf{J}`, or field-line behavior
unless those quantities are separately supplied or calculated from an
equilibrium model.

This separation leads to several useful statements:

* A smooth nested set of surfaces is not, by itself, proof that
  :math:`\mathbf{B}\cdot\nabla\psi=0` for a particular supplied field.
* A surface can be evaluated and meshed without solving the equilibrium
  force-balance equations.
* A high-quality geometric mesh does not establish that its source
  equilibrium is physically accurate.
* Conversely, a valid equilibrium can be represented inaccurately if the
  Fourier truncation, conversion, or sampling is inadequate.

To assess equilibrium fidelity, one needs the relevant physical data and
validation: for example, field values, flux labels, force-balance residuals,
or comparisons with a trusted solver. To assess geometric fidelity, one
checks surface reconstruction, derivatives, periodicity, nestedness, and
convergence. These are related but distinct validation tasks.

Worked interpretation of a surface family
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine a file containing :math:`N_s` rows of Fourier coefficients. Each row
provides coefficient families for one surface and shares a mode table
:math:`(m_i,n_i)`. At a selected row :math:`j`, evaluating the angular series
produces one toroidal surface. If an API call instead accepts a real value
:math:`s` between rows, the implementation may interpolate coefficients or
other data between neighboring rows. The meaning of that interpolated
surface depends on the interpolation rule; it is not automatically a new
equilibrium solution.

Suppose the source metadata says the rows are equally spaced in normalized
toroidal flux. Then equal row increments correspond to equal increments in
that chosen normalized flux label, but not necessarily equal physical
spacing. If the metadata instead says the input is a selected surface
subset, row number may carry no flux scale at all. In either case, the
physical position is determined by the Fourier coefficients and angles;
the row label alone is not a distance.

Before using such a family for blanket thickness or volume calculations,
confirm the intended boundary row, flux-label definition, field-period
convention, angle range, and radial interpolation behavior. Then inspect
surface ordering and calculate physical separations in the geometry itself.
This process prevents an index, normalized flux, and physical radius from
being treated as though they were the same quantity.

Data conventions and provenance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Equilibrium files can differ in units, normalization, sign, mode ordering,
included surfaces, and which toroidal sector is represented. A reliable
record of input provenance should identify at least:

* the solver and file format/version that produced the data;
* whether the toroidal coordinate covers one field period or the full
  device, and how mode numbers include the field-period count;
* the definitions and normalization of radial/flux labels;
* the coordinate orientation and symmetry assumptions;
* which row or label represents the magnetic axis and which represents the
  intended LCFS;
* coefficient units and any conversion or coefficient reversal applied on
  import.

The project can construct mode vectors from settings and checks some input
arrays against the expected mode ordering. Its data model also describes
the surface argument as an index or normalized flux label, reflecting that
the same interface can serve different inputs. These structural checks are
useful, but they cannot infer missing physical metadata. The user must
preserve the source meaning of the labels and conventions.

Worked coordinate check: is a label a distance?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a surface family is supplied at three values
:math:`s_0 < s_1 < s_2`. The difference :math:`s_2-s_0` is a difference
in the stored parameter. To interpret it as physical distance, the embedding
must have a special form
whose metric in that direction is known. In general, write

.. math::

   \mathbf{x}=\mathbf{x}(s,\theta,\phi),\qquad
   h_s=\left\lVert\frac{\partial\mathbf{x}}{\partial s}\right\rVert.

Along a path that holds both angles fixed, a small parameter increment
corresponds to length :math:`d\ell=h_s\,ds`. Since :math:`h_s` varies
over a general coordinate system, equal increments in :math:`s` need not
represent equal physical thickness. The fixed-angle path also need not be the shortest
path between surfaces. A distance measurement therefore requires a stated
path or a closest-point construction, not just subtraction of labels.

For example, labels :math:`0.2,0.5,0.8` have equal parameter spacing. That does
not imply equal physical spacing: evaluate corresponding points in
Cartesian space to measure coordinate-line separation, or use a
nearest-surface distance if minimum clearance is the design quantity. These
are different measurements and can differ near high-curvature regions.

Equilibrium-data interpretation checklist
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before treating a coefficient file as a physical equilibrium, establish:

* what defines the radial-like label, whether it is dimensional or
  normalized, and whether array index is being used as a proxy;
* what flux is represented, how it is normalized, and which endpoint is the
  magnetic axis or boundary;
* which angular intervals and phase convention are used, and whether a mode
  number already includes the field-period multiplier;
* whether surfaces are expected to be nested and which calculation checks
  for crossings or reversed radial ordering;
* whether magnetic field, pressure, and current data are present, or only a
  geometric surface representation;
* which physical residual or trusted solver comparison supports claims
  about equilibrium quality.

A file format associated with an equilibrium solver does not guarantee that
every object loaded from it retains all equilibrium metadata or satisfies
the original physical equations.

Summary and bridge to Chapter 8
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A flux surface is a surface tangent to the magnetic field, expressible as a
level set whose label is constant along field lines. A nested family is
ordered around a magnetic axis, but a generic collection of Fourier surfaces
does not automatically satisfy equilibrium physics or remain nested. The
radial-like argument :math:`s` may mean an array index or a normalized flux
label, and neither should be mistaken for physical distance without a
defined mapping. Angular coordinates can become singular at the magnetic
axis, while the LCFS must be identified from equilibrium context rather
than assumed to be the final array row.

Chapter 8 turns to what happens when the supplied family is resampled or
converted: how coefficients or points are interpolated, what smoothness
those choices preserve, and how to tell whether an intermediate surface is
a faithful geometric approximation.

8. Interpolation and conversion of surface families
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Equilibrium data and geometric algorithms often provide surfaces only at a
finite set of radial labels or sample points. To evaluate an intermediate
surface, change its angular parameterization, or move between representations,
one must interpolate or fit. These operations are approximations with
assumptions: they can create useful smooth geometry, but they can also alter
shape, derivatives, ordering, symmetry, and physical interpretation.

This chapter separates several operations that are often all called
“interpolation”: interpolating coefficients through a surface family,
interpolating sampled points along a curve, resampling a curve by arc length,
and fitting samples into a Fourier representation. Understanding which
operation is being applied is essential for choosing resolution and
interpreting its output.

Interpolation as an approximation problem
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a quantity :math:`f(s)` is known at labels :math:`s_0,s_1,\ldots,s_{N-1}`.
Interpolation constructs a function between those known values. It is
constrained to reproduce the supplied samples (for an interpolant), but
many different functions pass through the same finite data. The chosen
interpolation rule adds assumptions about how the values vary between
samples.

For geometry, the data may be scalar coefficients, three-dimensional points,
derivatives, thickness values, or entire surfaces. Interpolating each object
has different consequences. A coefficient interpolant preserves the
selected Fourier form at intermediate labels, while pointwise interpolation
can preserve sampled locations but may not preserve the Fourier structure.
Neither choice is automatically superior; the appropriate one depends on
the intended meaning and downstream operation.

Piecewise-linear interpolation between surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For two samples :math:`f_0=f(s_0)` and :math:`f_1=f(s_1)`, define

.. math::

   \lambda=\frac{s-s_0}{s_1-s_0}.

Linear interpolation is

.. math::

   f(s)=(1-\lambda)f_0+\lambda f_1,
   \qquad s_0\le s\le s_1.

For :math:`0\le\lambda\le1`, the result is a convex combination: it lies
between the endpoint values for scalar data. If :math:`s` is outside the
interval, the same formula becomes extrapolation and can move beyond both
values. Extrapolation is more sensitive because the weights are no longer
both between zero and one.

If each surface is represented with the same Fourier mode table, one can
apply this formula to every coefficient. For example,

.. math::

   R_{mn}(s)=(1-\lambda)R_{mn}(s_0)+\lambda R_{mn}(s_1),
   \qquad
   Z_{mn}(s)=(1-\lambda)Z_{mn}(s_0)+\lambda Z_{mn}(s_1).

The resulting intermediate coefficient vectors define a surface in the same
mode basis. This keeps the mapping from coefficients to position linear at
fixed angles, so evaluating the interpolated coefficients agrees with
linearly interpolating the endpoint positions at those same angles. However,
it does not ensure equal physical spacing between the surfaces, monotonic
normal separation, positive volume Jacobian, or equilibrium force balance.
The linearity is algebraic, not a physical guarantee.

The project's interpolated flux-surface evaluator applies linear
interpolation to coefficient arrays over the surface coordinate, using a
normalized interval position to select neighboring rows. Thus derivatives
with respect to the surface label are piecewise constant between rows and
can jump at row locations. Angular derivatives remain derivatives of the
Fourier series, but mixed derivatives involving the surface label inherit
the interpolation's limited smoothness. Users needing smooth radial
derivatives should not assume piecewise-linear interpolation provides them.

Interpolation in coefficients versus positions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are two common constructions for an intermediate surface:

* **Coefficient-wise interpolation:** interpolate each Fourier coefficient,
  then evaluate the resulting Fourier series.
* **Pointwise interpolation:** evaluate both endpoint surfaces at the same
  parameter values, then interpolate the physical coordinates at each sample.

If both surfaces use the same modes and phases, and the interpolation weight
does not vary with angle, these methods give the same pointwise result because
the Fourier evaluation is linear in its coefficients. In that special case,
“interpolate coefficients” and “interpolate positions at matching angles”
are algebraically equivalent before any refitting or truncation.

They differ when parameterizations are not aligned, the angular coordinates
have different meanings, the weight varies with position, data are sampled
on different grids, or one surface is transformed or extended before
interpolation. Pointwise interpolation then follows the chosen correspondence
between parameter samples; it does not automatically find the physically
nearest point or preserve an intrinsic correspondence. A bad correspondence
can twist or pinch intermediate surfaces even when both endpoints are valid.

For example, if one endpoint surface is shifted in poloidal phase relative
to another but both are sampled using the same numerical :math:`\theta`,
pointwise blending pairs points that may not represent corresponding
locations. The blend may become artificially small or distorted. Aligning
the phases first, defining a geometrically meaningful correspondence, or
interpolating compatible coefficients can address different versions of
this problem, but each requires stating what “corresponding point” means.

Splines and smoothness
^^^^^^^^^^^^^^^^^^^^^^

Piecewise-linear interpolation is continuous but its slope generally jumps
at sample locations. In the language of differentiability, it is typically
:math:`C^0` but not :math:`C^1`: the values match continuously, while the first
derivative may not. This is sufficient for some position evaluations but
can be troublesome when a calculation needs smooth sensitivities or
curvature in the interpolated direction.

Spline methods use piecewise polynomials and impose conditions at the data
points to obtain greater smoothness. A cubic spline is often constructed to
be :math:`C^2`: the value, first derivative, and second derivative agree at
interior knots. Other variants, such as monotone or shape-preserving cubic
interpolation, trade some smoothness or polynomial behavior to reduce
overshoot. The exact properties depend on endpoint conditions and the
specific algorithm.

Higher smoothness is not automatically more accurate. A smooth interpolant
can overshoot between data points, creating extrema or negative values that
were absent from the samples. Monotonicity-preserving methods can avoid some
overshoot for scalar data but may be less smooth or behave differently in
multiple dimensions. For geometric coefficients, even a modest overshoot can
change surface separation or curvature. Interpolant choice should match the
quantity and constraints, and the result should be checked between the
original sample locations.

Endpoint behavior also matters. A radial family may include an axis, a
boundary, or only an interior subset. Extrapolating past the last supplied
surface assumes the trend continues; it does not amount to a physically
modeled extension. At periodic angular seams, interpolation must wrap
consistently rather than treating the first and last samples as unrelated
endpoints. For nonperiodic radial labels, boundary conditions determine how
the interpolant behaves near the ends.

Equal-arclength reparameterization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a curve :math:`\mathbf{x}(\theta)` with :math:`\theta\in[0,2\pi)`, its speed
is :math:`v(\theta)=\|\mathbf{x}_\theta\|`. Arc length accumulated from the
starting point is

.. math::

   \ell(\theta)=\int_0^\theta v(\eta)\,d\eta,
   \qquad L=\ell(2\pi).

If the curve is regular, :math:`\ell(\theta)` is increasing and can be
inverted. Define a new parameter :math:`q\in[0,2\pi)` by requiring

.. math::

   \ell(\theta(q))=\frac{L}{2\pi}q.

Then equal increments in :math:`q` correspond to equal arc-length increments.
The represented geometric curve is unchanged; only the rate at which its
parameter traverses it changes. By differentiating the defining relation,

.. math::

   \frac{d\theta}{dq}=\frac{L}{2\pi v(\theta(q))}.

Where the original parameterization moves quickly in physical space, the
new angle advances more slowly; where it moves slowly, the new angle
advances more quickly. This redistributes sample points to be approximately
uniform in physical distance.

For a surface cross-section at each fixed toroidal angle :math:`\phi`, the
curve is :math:`\mathbf{x}(s,\theta,\phi)` with :math:`s,\phi` held fixed. Its
poloidal speed is :math:`\|\partial\mathbf{x}/\partial\theta\|`, and the
arc-length map may differ with :math:`\phi` and with the surface label :math:`s`.
Equal-arclength poloidal sampling therefore does not mean equal spacing over
the entire two-dimensional surface, nor does it equalize spacing between
neighboring radial surfaces.

In practice, one samples the speed on a dense uniform angular grid,
numerically accumulates it (often with a quadrature rule), normalizes the
cumulative length, then numerically inverts that monotone table at uniform
target cumulative fractions. The inverse interpolation must preserve
periodicity and monotonicity. If the curve has a zero-speed point, the
cumulative map may fail to be strictly increasing and the inverse can become
ill-conditioned. If the speed is poorly resolved, the resampled parameters
will inherit that error.

The project provides an equal-arclength conversion for flux surfaces. It
samples the poloidal arc-length speed at a chosen resolution, constructs a
cumulative periodic map, uses periodic PCHIP interpolation to obtain new
angular locations at uniform arc-length fractions, resamples the surface,
and converts those samples back into a Fourier coefficient representation.
The conversion therefore has at least two numerical resolutions to choose:
the grid used to estimate and invert arc length, and the number of points
used for the final Fourier representation. Increasing only the latter
cannot compensate for an inaccurate arc-length map.

Fourier fitting and projection from samples
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose surface coordinates are known at a finite tensor grid
:math:`(\theta_i,\phi_j)`. A Fourier transform or least-squares fit can estimate
coefficients for a selected set of modes. If the samples are uniform over
the required periodic domain and adequately resolve the retained modes, a
discrete Fourier transform exploits discrete orthogonality and can recover
the coefficients efficiently. If the grid is irregular, incomplete, or
weighted, one typically forms a design matrix whose columns are the chosen
basis functions and solves a least-squares problem.

In matrix notation, let :math:`A` contain the basis functions evaluated at the
sample points, :math:`\mathbf{c}` the unknown coefficients, and
:math:`\mathbf{y}` the sampled data. The fitting problem is

.. math::

   \min_{\mathbf{c}}\|A\mathbf{c}-\mathbf{y}\|_2^2.

The residual :math:`A\mathbf{c}-\mathbf{y}` records mismatch at the sample
locations. A small residual does not ensure small error between samples,
unique coefficients, good derivatives, or a physically valid surface. If
there are too many coefficients relative to independent samples, the problem
is underdetermined; if columns of :math:`A` are nearly dependent, it is
ill-conditioned. Regularization or mode reduction can stabilize a fit but
changes the problem by adding assumptions or penalties.

When projecting a geometric object into a Fourier representation, the
chosen parameterization is part of the fit. The result minimizes error under
the selected sampling measure or weights, not necessarily geometric
distance in 3D. Uniform angular samples weight parameter space uniformly;
they do not necessarily weight equal physical area. To minimize physical
surface error, one may need area-based weights or a geometric optimization
criterion.

The project's Fourier conversion routines sample cylindrical :math:`R` and
:math:`Z` on angular grids and transform those samples into the VMEC-like
coefficient convention. The returned mode limits are derived from the
chosen grid dimensions. This means grid size, endpoint convention, symmetry,
and coefficient normalization all affect the conversion. A warning is
issued for some normal-extended surface representations because their
coordinate assumptions do not match the required :math:`\phi_{in}=\phi_{out}`
Fourier form; the transform can then introduce errors. Conversion is a
projection into the target representation, not a proof that the target
series exactly represents the source geometry.

Changing Fourier resolution: truncation and padding
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Changing the maximum mode settings can mean either truncating or padding a
coefficient array. **Truncation** removes modes above the new limits and
therefore changes the represented shape unless all removed coefficients are
zero. **Zero-padding** adds coefficients that are initially zero. It does
not create new geometric information or improve the original approximation;
it only allows later operations to use a larger coefficient container.

The project includes a conversion that copies common :math:`(m,n)` coefficient
entries into a new setting, truncating unavailable modes or filling newly
introduced modes with zero. This is an index-space conversion, not a refit
from geometry. Mode identities must be matched correctly, and changes in
field-period settings need additional care because toroidal mode vectors
include the field-period scale. A new :math:`N_{fp}` is not merely a wider array.

If the goal is to approximate the same geometry at a new resolution, one
should evaluate the original shape on a sufficiently resolved grid and
project or fit it in the target basis. That costs more but accounts for the
actual represented geometry. Direct coefficient copying is appropriate when
the coefficient conventions match and the intended operation is specifically
to keep or discard those modes.

Worked example: interpolating a coefficient family
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a radial-like coordinate has two supplied surfaces, :math:`s_0=0.4` and
:math:`s_1=0.8`, and a particular coefficient is 2.0 length units on the first
surface and 3.0 on the second. At :math:`s=0.6`, the linear weight is
:math:`\lambda=(0.6-0.4)/(0.8-0.4)=1/2`, so the interpolated coefficient is
2.5 length units. If every coefficient is interpolated with that same
weight, the intermediate Fourier surface is the pointwise midpoint of the
endpoint surfaces at each matching :math:`(\theta,\phi)`.

This statement does not imply the intermediate surface is halfway between
them in physical normal distance. The endpoint surfaces may have different
curvatures and parameter scales, and their corresponding points may not lie
on a common normal line. Nor does the midpoint guarantee nonintersection
with adjacent surfaces. To assess physical separation, evaluate the
resulting surfaces and measure their geometry directly.

Error sources and convergence checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Interpolation and conversion errors should be separated from Fourier
truncation, angular sampling, and source-data error. Useful checks include:

* Compare an interpolated value with a higher-order or independently
  computed reference at held-out radial locations.
* Evaluate interpolated surfaces between supplied rows and check area,
  orientation, local regularity, and separation from neighboring surfaces.
* Increase both the arc-length sampling resolution and the final Fourier
  resolution independently.
* Compare converted source and target surfaces on a denser common angular
  grid, not only at the grid used for fitting.
* Track position, tangent, normal, area, and curvature errors separately;
  good position agreement does not guarantee good derivatives.
* Test endpoint and periodic-seam behavior explicitly, and avoid
  extrapolation unless its physical justification is clear.

For a quantitative geometric residual, one might compare corresponding
Cartesian points with a norm such as
:math:`\|\mathbf{x}_{source}-\mathbf{x}_{target}\|`. This measures error only
for the correspondence used. A nearest-point distance measures a different
thing and may hide parameterization mismatch or self-intersection. State
which residual is used, how samples are weighted, and whether the maximum,
root-mean-square, or another summary is reported.

Worked example: interpolation error in a changing radius
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider a family of circles with radius :math:`R(s)`, sampled at labels
:math:`s_0` and :math:`s_1`. If the true radius is linear in :math:`s`,
linear interpolation recovers it exactly. If instead
:math:`R(s)=R_0+a s^2`, linear interpolation generally differs from the true
intermediate radius. For an interval of width :math:`h=s_1-s_0`, the linear
interpolation error for a twice-differentiable scalar function is governed
by its second derivative and is bounded by

.. math::

   |R(s)-R_{lin}(s)|\leq
   \frac{h^2}{8}\max_{\xi\in[s_0,s_1]}|R''(\xi)|.

For circles, a radius error :math:`\delta R` produces a radial position
error of :math:`|\delta R|` at every angle, but the area error is

.. math::

   |\delta A|=\pi|2R\,\delta R+(\delta R)^2|.

The same interpolation error can therefore have different importance for
different downstream quantities. If the radius changes rapidly near the
boundary, add or move radial samples there, use a justified higher-order
interpolant, and measure the error at held-out labels. Higher-order
interpolation is not automatically safer: check for overshoot and surface
crossing as well as pointwise error.

The circle example has one scalar shape parameter and no angular phase
ambiguity. For a general Fourier family, apply the same reasoning to each
coefficient only when mode conventions and angular correspondence agree.
Then verify the assembled surface, because coefficient-wise errors can
combine constructively in a localized region.

Summary and bridge to Chapter 9
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Interpolation fills gaps between supplied data by adding assumptions about
variation. Linear coefficient interpolation preserves a common Fourier basis
but has only piecewise-constant radial derivatives; splines can improve
smoothness but may overshoot. Equal-arclength reparameterization redistributes
curve samples using integrated speed, while Fourier conversion fits or
projects those samples into a finite basis. Truncating modes discards shape
detail; zero-padding adds no new information. Every conversion should be
checked at denser points and for the geometric quantities used downstream.

Chapter 9 uses these parameterizations to integrate physical quantities over
surfaces and volumes. Its area and volume formulas depend on accurate
derivatives and on quadrature over the chosen coordinate domain, so the
interpolation and resolution choices from this chapter directly affect those
integrals.


Part III — Extending the geometry and adding coils
-------------------------------------------------

.. contents:: Extensions and coils: Chapters 9–11
   :local:
   :depth: 2

9. Going beyond the plasma boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The plasma boundary is an important surface, but it is not the outside of the
whole fusion device. A reactor also needs space for components such as a
breeding blanket, shield, vessel, and other structures. To study their shape,
volume, or relationship to the plasma, a geometry model must describe regions
outside the plasma boundary as well.

This chapter explains how the project constructs such exterior geometry. The
central idea is simple: start from the last plasma surface, then define how
points move outward. The details matter because “outward” can mean different
things. A point may move along the local surface normal, along a direction that
keeps the toroidal angle fixed, or toward a separately prescribed outer shape.
These choices produce different geometries and answer different design
questions.

By the end of the chapter, the reader should be able to choose an extension
method, describe what its coordinate means, and identify checks needed before
using the resulting surface for calculations.

9.1 Why model anything beyond the plasma?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the earlier chapters, we described a family of magnetic flux surfaces and
the last closed flux surface (LCFS). The LCFS is the boundary of the modeled
confined plasma region. It is a useful anchor, but it is not usually a material
wall and does not by itself describe the components surrounding the plasma.

An exterior geometry can help answer questions such as:

* How much space is available for a blanket or shield?
* What is the volume between the plasma boundary and a proposed outer
  boundary?
* How thick is a layer at different locations?
* Does an outer surface remain smooth and closed?
* Can a mesh be constructed without surfaces crossing one another?

The geometry extension describes shape and position. It does not, by itself,
say what material fills the region, how much that material weighs, or how it
performs in a reactor. Those require additional material and physics models.

Throughout this chapter, s=1 denotes the LCFS. This assumes that the final
surface in the input plasma family really is the LCFS, as discussed in the
earlier chapter on surface coordinates. Values s>1 refer to exterior
geometry. The meaning and units of s beyond 1 depend on the chosen extension;
they are not a universal normalized radial coordinate.

9.2 The basic idea: continue outward from the LCFS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine placing a tiny arrow perpendicular to the LCFS at every point. For a
normal extension, each point travels along its own arrow. Let x_LCFS(theta,
varphi) be a point on the LCFS and let n_LCFS(theta, varphi) be its unit
outward normal. The project uses the construction

.. math::

   x(s, \theta, \varphi)
   =
   x_{\mathrm{LCFS}}(\theta,\varphi)
   +(s-1)n_{\mathrm{LCFS}}(\theta,\varphi),
   \qquad s>1.

Here theta and varphi identify a location on the LCFS, and s controls how far
that location moves. A unit normal has length one, so the displacement length
is s-1 in the geometry's length units. If coordinates are in metres, this
offset is in metres. The formula describes distance traveled from the
corresponding LCFS point along its normal; it does not generally calculate
the globally shortest distance from an arbitrary exterior point to the LCFS.

For s<=1, the surface comes from the original plasma family. At s=1, the two
descriptions meet at the LCFS. This distinction is useful: inside the LCFS,
s usually labels position within the original family, while outside it, s-1
acts as a physical offset distance for a normal-based extension.

This construction is easy to picture and gives a clear local meaning to the
extension. It also assumes that each outward normal ray can be followed
without colliding with another ray. That assumption eventually fails for
some shapes or sufficiently large offsets; Section 9.7 explains why.

9.3 Straight normal extension
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The standard normal extension moves every LCFS point along its outward unit
normal. Each point on the outer surface corresponds to a point on the LCFS,
and the line joining the two points is perpendicular to the LCFS at its
starting point.

This is a good choice when the intended thickness is measured perpendicular to
the plasma boundary and when that local correspondence is physically useful.
For example, a constant s outside the LCFS gives a surface made by moving
every LCFS point by the same amount along its own normal.

A normal offset is not the same as expanding a two-dimensional drawing
uniformly in every direction. The LCFS is curved, and its normals point in
different directions. Consequently, an offset surface can change shape in
ways that depend on the local curvature. Tight concave regions can become
especially problematic.

The word “constant” here applies to the distance traveled along each normal.
It does not guarantee that the resulting layer has the same shortest-distance
thickness everywhere after offsets begin to interact or fold.

9.4 Keeping the cylindrical toroidal angle fixed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In cylindrical coordinates, a point is described by its distance from the
machine axis, its height, and its angle around that axis. That angle is called
the toroidal angle, often written phi. Sometimes it is important that an
exterior point remain in the same toroidal plane as the LCFS point from which
it was constructed.

A surface normal can have a component in the toroidal direction. Moving
exactly along it therefore changes phi. The projected-normal extension
removes that toroidal component and keeps only the part of the normal lying
in the radial-height plane. It then moves along this projected direction.
The resulting path is straight in the radial-height plane and holds the
cylindrical toroidal angle fixed.

This construction preserves the toroidal angle, but the projected direction
is no longer the true surface normal. Therefore, the offset is not a
perpendicular distance to the LCFS. It is travel distance along a direction
constrained to a fixed-toroidal-angle plane.

There is also a numerical limitation: if the LCFS normal points almost
entirely in the toroidal direction, its radial-height projection is very
small. Normalizing a very small vector is unstable, so the direction can
become unreliable. Moreover, this implementation does not provide usable
exterior normals or principal curvatures; those quantities are returned as
NaN in the extension region. Do not use that variant when downstream work
requires those geometric quantities there.

Choose this method when preserving cylindrical phi is the main requirement
and when a radial-height displacement is the desired interpretation.

9.5 Keeping the output toroidal angle while using normal offsets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A different method aims to preserve the LCFS normal-offset meaning while
requiring that the final point have a requested cylindrical toroidal angle.
It begins with the normal extension, then iteratively adjusts the internal
toroidal coordinate used to find the LCFS starting point. The adjustment
continues until the extended point's cylindrical toroidal angle matches the
requested output angle, or the iteration limit is reached.

This means a requested output location at fixed phi can originate from a
slightly different phi on the LCFS. The offset magnitude is still based on
travel along the LCFS normal, but when viewed at a fixed output angle, the
corresponding path through the family need not be a straight line in
Cartesian space. The method uses a secant iteration, so convergence and
behavior near difficult geometry should be checked.

This option is useful when downstream calculations expect surfaces to be
parameterized by the output cylindrical toroidal angle, while the normal
offset remains the intended geometric basis. It is more involved than the
projected-normal construction and does not mean that both the path is a
straight normal ray at fixed output phi and phi remains unchanged along that
ray; those two constraints are generally incompatible.

9.6 Prescribing exterior shape with Fourier surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Normal offsets derive every exterior shape from the LCFS and its normals.
That is convenient when thickness is defined by a local offset, but it may
not describe a design whose outer shape has been specified independently.
For that case, the project can use another Fourier surface family to describe
the exterior.

The second family supplies a set of exterior surface rows. Between the LCFS
and the first exterior row, positions are blended linearly. Further out, the
extension interpolates among the rows in the second family. The parameter s
runs from the LCFS at 1, through the transition to the first exterior row at
2, and then across the supplied exterior rows. Beyond the final row, the
interpolation is clamped to that last row rather than inventing additional
surfaces.

This approach gives direct control over the exterior shape. It can represent
a desired envelope that is not a constant normal offset. The tradeoff is that
the geometry between rows is determined by interpolation, not by a
perpendicular-distance rule. Linear blending ensures the position reaches the
provided surfaces, but it does not guarantee that derivatives match smoothly
at every join. The geometry should be inspected for kinks, folds, or
crossings.

The inner and exterior Fourier descriptions can use different numbers of
Fourier modes. They still need compatible angular conventions and periodicity
so that a given theta and phi refer to corresponding positions in both
families. A mismatch in those conventions can make interpolation join
unrelated locations.

Use this method when the exterior surface shape is prescribed or comes from
another equilibrium or design model, and when interpolation between those
surfaces is an acceptable description of the intervening region.

9.7 Variable thickness with a distance matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A single offset distance may be too simple. A blanket may need to be thicker
in some regions than others, or an external design mesh may specify the
desired thickness at sampled angular locations. The distance-matrix extension
represents that information as a grid of distances indexed by layer, theta,
and phi.

The matrix is sampled data, not a new analytic surface equation. Between
sample points, values are interpolated across theta and phi and between
layers. The underlying extension then uses the interpolated distance to place
the point. In this way the matrix adds an angle-dependent thickness field to
an already-defined extension.

The distance matrix needs to cover the angular locations and layers that will
be queried. Its resolution affects how faithfully it can represent rapid
changes: a coarse grid smooths or misses detail, while noisy samples can
produce irregular changes between neighboring points. The interpolation
method also matters at the periodic angular seam; the first and last angular
samples must represent a consistent periodic field.

For this implementation, s=1 remains the LCFS. Between s=1 and s=2, the
requested extension ramps from zero to the first specified thickness. The
subsequent layer coordinates interpolate through the supplied thickness
rows. Requests beyond the last row use the final thickness rather than
continuing to grow indefinitely. Thus, the matrix supplies a spatially
varying offset, but it does not remove limitations of the underlying
extension: if the wrapped construction folds or loses nestedness, variable
thickness can encounter those problems too.

A distance matrix is useful when thickness varies by location and is known
from samples, such as values derived from a mesh. It is not a substitute for
choosing a meaningful underlying direction or family of surfaces.

9.8 When an extension folds or stops being nested
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A useful family of nested surfaces should surround progressively larger
regions without crossing. An extension can fail this requirement even if its
formula returns coordinates at every requested parameter value.

The reason can be understood with the normal-ray picture. At neighboring
points on a curved surface, the normals point in slightly different
directions. As they travel outward, they may meet. Once two rays meet, the
surface can pinch, overlap itself, or fold back. The distance at which this
first becomes a problem depends on local curvature and on the global shape;
there is no single safe offset that works for every LCFS.

A fold can also make the coordinate map locally singular: small changes in
the input angles may no longer produce a well-behaved surface patch. Numerical
derivatives, normals, and curvature can then become very large, jump
abruptly, or cease to have a clear geometric interpretation. A generated
surface may look closed while still intersecting itself or another layer.

Projected-normal and constant-output-phi methods have their own failure
modes. The projected direction may become nearly zero, while the iterative
angle correction may fail to converge for difficult shapes. Fourier and
distance-matrix methods can cross when their prescribed rows or thicknesses
are inconsistent with a nested family. None of these methods automatically
guarantees a valid blanket or shield volume.

9.9 Choosing an extension method
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use the geometric meaning you need to decide which construction to try:

+------------------------------+-----------------------------------------------+
| If you need...               | Consider...                                   |
+==============================+===============================================+
| A fixed offset perpendicular | Straight normal extension.                   |
| to the LCFS                  |                                               |
+------------------------------+-----------------------------------------------+
| A straight path in a         | Projected-normal extension, if its projected  |
| fixed-toroidal-angle plane   | direction remains well defined.               |
+------------------------------+-----------------------------------------------+
| Output points at a requested | Constant-output-phi normal extension, while   |
| cylindrical toroidal angle   | checking iterative convergence.              |
+------------------------------+-----------------------------------------------+
| An exterior shape specified  | Fourier extension with compatible angular    |
| independently                | coordinates and carefully checked joins.      |
+------------------------------+-----------------------------------------------+
| Thickness that varies over   | A distance matrix on top of a suitable        |
| the surface                  | underlying extension.                         |
+------------------------------+-----------------------------------------------+

These are not simply interchangeable algorithms for the same geometry. They
encode different meanings of “outward” and “thickness.” A result can only be
interpreted correctly if the construction is documented alongside its
coordinates and units.

9.10 Practical checks before using an extended surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before using an extension in a volume, mesh, or physics calculation:

#. Confirm that the final input plasma surface is the intended LCFS and that
   the theta and phi conventions match the extension data.
#. Record the coordinate units. For normal offsets, s-1 is a length in those
   units; for other constructions, describe s according to the specified
   surfaces or thickness data.
#. Plot the LCFS and several exterior surfaces together. Looking at only one
   surface can hide crossings between layers.
#. Inspect representative paths from the LCFS. Confirm that their direction
   and length match the intended interpretation of thickness.
#. Check for self-intersections, surface crossings, sharp kinks, and loss of
   nesting across the full toroidal period or modeled symmetry sector.
#. For projected normals, inspect whether the projected direction is close
   to zero anywhere.
#. For constant-output-phi extensions, check the iteration result and
   residual rather than assuming every point converged.
#. For Fourier rows and distance matrices, inspect periodic seams, angular
   coverage, interpolation resolution, and behavior at the first and last
   layers.
#. If the next calculation needs normals or curvature, verify that the
   selected extension actually defines them in the exterior region.
#. Repeat checks at the resolution used by the downstream mesh or integral;
   a coarse visualization may miss a narrow crossing or fold.

A converged numerical volume calculation cannot repair invalid geometry.
Likewise, a visually plausible plot is only an initial check, not proof that
the mapping is smooth, nested, or free of intersections.

9.11 Chapter summary
^^^^^^^^^^^^^^^^^^^^

The LCFS provides the starting boundary for exterior geometry. A straight
normal extension gives each point a clear perpendicular travel direction and
uses s-1 as the offset length in the coordinate units. Other constructions
preserve different properties: projected normals keep cylindrical toroidal
angle but give up perpendicular distance; constant-output-phi extension
iteratively matches the output angle; Fourier families prescribe outer
shapes; and distance matrices represent sampled, variable thickness.

Each method has limits. Offsets can collide, interpolation can kink, sampled
thickness can miss detail, and angle-preserving constructions can become
ill-conditioned or fail to converge. Inspect the complete family of surfaces
and the paths connecting them before treating the result as a valid region.

**Reader outcome:** Choose an extension based on the intended meaning of
outward distance or outer shape, explain the assumptions in that choice, and
check that the resulting family remains usable.

10. Coil centerlines, cross-sections, and frames
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A coil can be represented in more than one way. The simplest model is a
centerline: a closed curve showing the path followed by the middle of the
conductor. This is enough for some calculations, including the filament
approximation introduced in the next chapter. A real conductor has a
nonzero cross-section, however. To represent its surface or volume, we must
describe how that cross-section is placed at every point along the curve.

That placement requires a local frame: a set of directions that moves with
the coil. The tangent points along the path, while two other directions span
the plane across the conductor. Choosing those directions is not automatic.
A frame can rotate as it travels, and different frame rules can twist the
cross-section by different amounts.

This chapter introduces the path parameter, tangent, cross-section, and
several frame choices used by the project. It also explains how these choices
affect meshes and what to inspect when constructing a finite-size coil.

10.1 A coil centerline is a closed path
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let C(s) be the position on the coil centerline. The project uses a
dimensionless parameter s that goes around the coil once, with 0 and 1
representing the same location on a closed coil. In computations, samples
usually omit the endpoint at s=1 to avoid storing the starting point twice.
Values outside one turn are treated periodically by the coil implementations.

The parameter s is often described as normalized arc length. Arc length is
the physical distance measured along a curve; normalized arc length divides
that distance by the total loop length. If s is truly normalized arc length,
equal increments in s correspond to equal distances along the wire. This
makes uniform sampling straightforward.

A parameter can instead describe progress through a curve without advancing
at a constant physical speed. For example, a Fourier curve is initially
defined by Fourier coefficients, and its parameterization may need conversion
to equal arc length if uniform physical spacing is required. A discrete coil
uses a sequence of input points with piecewise-linear interpolation; its
parameter is distributed across the segments and its tangent changes at
sample points. Therefore, a uniform grid in s should not automatically be
assumed to have the same physical spacing for every coil representation.
Check the parameterization when mesh spacing or integration accuracy depends
on distance along the conductor.

The curve is closed, but its start point and direction still matter for
sampling and orientation. Reversing the parameterization follows the same
geometric path in the opposite direction. This reverses the tangent and can
also change frame orientation conventions.

10.2 The tangent: direction along the conductor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At a point on a smooth curve, the tangent is the direction the curve is
heading. It points along the conductor and is perpendicular to the
cross-sectional plane. For a unit-speed parameterization, it is the
derivative of position with respect to arc length. The project represents
tangents as unit directions for its coil types.

The tangent helps determine the two cross-sectional directions. If e1 and e2
span the cross-sectional plane, they should both be perpendicular to the
tangent. The three directions together describe a local coordinate system:
one direction along the coil and two across it.

A discrete centerline has corners in its piecewise-linear representation.
At such a corner there is no single smooth tangent. The implementation uses
the forward segment as the tangent at a sample point, so the tangent can jump
from one segment to the next. This can make a swept cross-section change
abruptly even when the list of positions looks reasonable. More points or a
smoother centerline representation may be needed when a smooth conductor
surface is desired.

10.3 Why a moving frame is needed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine a small rectangle centered at one point of the coil. Its sides are
aligned with e1 and e2. To build the conductor, we move this rectangle along
the centerline while updating the directions. This operation is called
sweeping the cross-section along the curve.

For a point C(s) on the centerline and cross-sectional coordinates u and v,
the idealized swept surface is described by

.. math::

   X(s,u,v)=C(s)+u\,e_1(s)+v\,e_2(s).

The vectors e1(s) and e2(s) change as s changes, but remain in the plane
perpendicular to the tangent. In the project's rectangular cross-section
routine, the four corners are generated using positive and negative offsets
along these two directions. The parameters named width_radial and width_phi
act as offsets from the centerline to each side; therefore, each full
cross-section dimension is twice its corresponding supplied value.

The labels radial and phi describe the two cross-sectional directions used by
the coil model. They do not mean that these directions are globally fixed
cylindrical directions at every location. The frame determines their actual
orientation in three-dimensional space.

Without a consistent frame, the rectangles can rotate unpredictably, flip,
or jump between samples. Neighboring cross-sections may then connect into a
twisted or distorted surface, even though the centerline itself is smooth.

10.4 Frames are choices, not unique answers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The tangent fixes the direction along the coil, but it does not fix the
orientation of e1 and e2 within the plane perpendicular to it. Rotating both
cross-sectional directions around the tangent leaves them perpendicular to
the path. This remaining freedom is sometimes called twist about the
tangent.

A frame rule chooses how to use that freedom along the curve. A useful rule
depends on what the finite-size geometry represents: a cross-section pointing
away from the center of a coil, one following local curvature, or one that
rotates as little as possible. The project provides several such approaches.

Centroid frame
""""""""""""""

The centroid frame starts with the vector from the coil's center to the
current centerline point. It projects that vector into the plane perpendicular
to the tangent and normalizes it to form the first cross-sectional direction.
The second is formed from the tangent and first direction.

This is intuitive for a coil that loops around a well-defined center: the
first direction points roughly outward from that center. It can be
ill-defined when the projected center-to-point vector is nearly zero, such
as at a point where the tangent aims directly toward or away from the
chosen center. The direction can also change sharply if the coil shape makes
that projected vector change rapidly.

Frenet–Serret frame
"""""""""""""""""""

For a smooth curve with nonzero curvature, the Frenet–Serret frame uses the
curve's local bending to define a normal direction. The normal points toward
the side of the curve's instantaneous bend; a binormal direction completes
the frame together with the tangent.

This frame has a direct relationship to curvature, but it is fragile where
curvature is zero or very small. At an inflection point, a straight segment,
or a nearly straight region, the normal may be undefined or change suddenly.
A discrete coil's piecewise-linear segments have zero curvature between
corners, so its Frenet–Serret normal is not a suitable frame; the project
returns NaNs for that discrete-coil case.

Rotation-minimizing frame
"""""""""""""""""""""""""

A rotation-minimizing frame tries to carry the cross-section along the curve
while adding as little unnecessary rotation around the tangent as possible.
The frame still has to turn when the tangent itself changes direction, but
it avoids the extra twisting that can occur in other constructions.

This is often a useful choice for sweeping a stable cross-section along a
complicated coil. In this project, the frame is computed from samples spaced
uniformly in s, beginning with an initial orientation based on the coil's
center, and the stored directions are interpolated between samples. The
sample count affects how accurately the frame follows the curve. As with any
frame on a closed loop, inspect the join between the final and initial
cross-sections for a twist or mismatch.

Precomputed radial-vector frame
"""""""""""""""""""""""""""""""

The project also accepts a set of radial vectors sampled along the coil.
These are interpolated and combined with the tangent to form the cross-
sectional frame. This makes the frame rule flexible: the vectors can come
from another calculation or a design convention. The vectors must correspond
to the same coil and sampling convention, and they should remain perpendicular
to the tangent after frame construction and well behaved through the periodic
seam.

10.5 Comparing the frame choices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The table summarizes the basic tradeoffs:

+----------------------------+--------------------------------+-------------------------------+
| Frame choice               | What sets its first direction | Main concern                  |
+============================+================================+===============================+
| Centroid                   | Coil center projected onto the | Projection can become small   |
|                            | cross-sectional plane          | or change sharply             |
+----------------------------+--------------------------------+-------------------------------+
| Frenet–Serret              | Direction of local curve bend  | Undefined at zero curvature   |
|                            |                                | and unstable near it           |
+----------------------------+--------------------------------+-------------------------------+
| Rotation-minimizing        | Transport along sampled curve | Sampling accuracy and the     |
|                            | with little added twist        | periodic join                 |
+----------------------------+--------------------------------+-------------------------------+
| Precomputed radial vectors | User-provided sampled          | Data must match coil, tangent,|
|                            | directions                     | and periodic sampling         |
+----------------------------+--------------------------------+-------------------------------+

A frame is not correct merely because its vectors look smooth in one plot.
It must also have the intended orientation, remain usable around the complete
loop, and support the geometry that will be built from it.

10.6 From a centerline to a conductor surface or volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At each sampled value of s, the project uses the centerline position and
frame to generate four cross-sectional corners. Connecting corresponding
corners at neighboring samples creates a quadrilateral strip around the coil.
The surface meshing routine splits these strips into triangles, producing a
triangular surface mesh.

A volume mesh fills the rectangular cross-sections with a grid and connects
successive grids along the coil to create volume elements. The exact element
connectivity is a bookkeeping description of which mesh vertices belong to
each element; it does not change the underlying geometric construction.

The path closes by connecting the final sample back to the first. This is why
sampling normally excludes s=1 but mesh connectivity wraps around. If the
cross-section at the end does not align with the one at the start, this
closing connection can create a seam, twisted elements, or inverted cells.

The mesh has finite resolution in two ways: along the centerline and across
the cross-section. More samples can better follow bends and frame changes.
More grid points across the section can better represent its interior. Higher
resolution costs more memory and computation, so it should be increased until
the geometry and downstream quantities are sufficiently stable.

10.7 Geometric problems to look for
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A mathematically defined frame does not guarantee a valid conductor mesh.
Inspect the actual swept geometry for the following:

* **Frame singularities:** a direction is formed by normalizing a vector that
  is almost zero, such as a tiny centroid projection or near-zero curvature.
* **Frame jumps or flips:** consecutive cross-sections rotate abruptly or
  reverse orientation, creating folded strips or poor elements.
* **A bad periodic join:** the final frame does not meet the initial frame
  consistently when the coil closes.
* **Centerline self-intersection:** separate parts of the path cross or come
  closer than the conductor thickness allows.
* **Cross-section overlap:** the conductor intersects itself on tight bends
  or where different path segments approach one another.
* **Insufficient sampling:** sharp bends or rapid frame changes are missed,
  so triangles or volume elements poorly approximate the intended shape.
* **Poor element orientation:** cells can be inverted or degenerate if
  neighboring cross-sections are badly ordered or nearly collapse.

A centerline can be smooth and closed while its finite-size conductor is
invalid. The conductor thickness must be considered when checking clearance:
two distant values of s may produce overlapping cross-sections even if the
centerline points are distinct.

10.8 A practical workflow
^^^^^^^^^^^^^^^^^^^^^^^^^

When constructing a finite-size coil, use the following sequence:

#. Inspect the centerline by itself. Confirm that it is closed, has the
   intended orientation, and uses a parameterization appropriate to the
   required sampling.
#. Check tangent directions around the entire loop, especially near discrete
   corners or regions of very small curvature.
#. Choose a frame based on the desired cross-section orientation. Use
   centroid framing when the coil center gives a meaningful outward
   direction; avoid Frenet–Serret framing for discrete or nearly straight
   paths; consider a rotation-minimizing frame when limiting twist is
   important.
#. Compare cross-sections at neighboring samples and across the periodic
   seam. Look for abrupt rotation, flips, or near-zero frame vectors.
#. Choose cross-section offsets and inspect the swept surface for
   self-intersections and clearance problems.
#. Increase longitudinal and cross-sectional sampling until the geometry
   stops changing materially at the resolution needed by later calculations.
#. For a volume mesh, inspect for collapsed or inverted cells before using it
   in a downstream solver.

10.9 Chapter summary
^^^^^^^^^^^^^^^^^^^^

A coil centerline gives the path of the conductor's middle. A tangent points
along that path, and two perpendicular directions define the plane across
the conductor. The project sweeps a rectangular cross-section along the
centerline to build a finite-size surface or volume mesh.

The frame that carries the cross-section is a modeling choice. Centroid
frames point away from a chosen coil center, Frenet–Serret frames follow
local bending but fail at zero curvature, and rotation-minimizing frames
limit added twist while depending on sampled data. Precomputed radial
vectors allow other orientation rules. Each method needs checks for
singularities, abrupt changes, and a consistent periodic join.

**Reader outcome:** Explain how a centerline and moving frame define a
finite-size coil, choose a frame that fits the geometry, and recognize when
the resulting surface or volume mesh may be unreliable.

11. Magnetic field from current-carrying coils
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A current-carrying coil produces a magnetic field in the space around it. The
field has both a strength and a direction at every point. This chapter
explains the basic rule used to calculate that field, how the project turns a
coil path into a numerical sum, and why the answer depends on how finely the
path is sampled.

The calculation is based on a thin-wire model: current flows along an ideal
centerline with no conductor thickness. This is useful for many geometric
studies and for evaluating fields away from the wire. It does not describe
the detailed field inside a thick conductor or changes caused by magnetic
materials. Understanding that boundary is part of understanding the result.
The implementation currently labels its Biot–Savart module experimental, so
check its behavior carefully before relying on it in a production analysis.

11.1 What a magnetic field tells us
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A magnetic field is a vector quantity. “Vector” means it has a size and a
direction. We usually write the magnetic field as B. At one point, B might
point mostly upward; at another, it might point sideways. Its magnitude is
written |B|.

The field can be visualized using field lines: imaginary curves whose
direction at each point follows B. These lines help with intuition, but they
are not physical wires and do not replace the vector value. A field
calculation returns the vector components at selected query points.

The coil model in this chapter calculates the magnetic field made by
specified coil currents. It does not automatically include every magnetic
field in a fusion device, such as fields generated by plasma currents,
magnetized materials, or other current sources that were not included in the
input coil set.

11.2 Current and the right-hand rule
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Electric current is the amount of electric charge flowing through a wire per
unit time. In this model, a coil is assigned a current I. The sign of I
matters: it indicates which direction the current follows around the chosen
coil parameterization.

The direction of the magnetic field around a wire can be remembered with the
right-hand rule. Point your right thumb in the direction of conventional
current; your curled fingers show the direction in which the magnetic field
circles the wire. The Biot–Savart calculation gives this direction through a
cross product, which is a mathematical operation that produces a vector
perpendicular to two input vectors.

Reversing the current reverses the magnetic field from that coil. Reversing
the coil path also reverses the segment directions. When currents and coil
orientation are specified together, keep their sign conventions consistent.

11.3 The Biot–Savart idea
^^^^^^^^^^^^^^^^^^^^^^^^^

The Biot–Savart law describes how a small piece of current-carrying wire
contributes to the field at a query point. In words, a wire piece contributes
more when its current or length is larger, and less when it is farther from
the query point. The contribution points perpendicular to both the direction
of the wire and the direction from the wire to the query point.

For a thin wire with current I, the continuous form is

.. math::

   \mathbf{B}(\mathbf{q})
   =
   \frac{\mu_0 I}{4\pi}
   \int
   \frac{d\boldsymbol{\ell}\times
   \left(\mathbf{q}-\mathbf{r}'\right)}
   {\left|\mathbf{q}-\mathbf{r}'\right|^3}.

Here q is the query point, r' is a location along the wire, and
dℓ is a tiny directed piece of wire. The vector from the wire location to
the query point is q-r'. The constant μ₀ is the permeability of free space.
The integral means: add the contributions from all the tiny pieces of the
wire.

If several coils are present, their fields add as vectors. This is called
superposition. For example, two contributions pointing in the same direction
reinforce one another; contributions pointing in opposite directions partly
cancel. Adding only magnitudes would lose this directional information and
give the wrong result.

11.4 Replacing a smooth coil by short segments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A computer cannot usually evaluate the continuous integral exactly for an
arbitrary coil. The project approximates the curve by a set of short directed
segments. For segment i, it stores a position p_i and a displacement vector
Δℓ_i pointing from that position to the next sampled position. The
implementation calculates a contribution of the form

.. math::

   \mathbf{B}_i(\mathbf{q})
   =
   \frac{\mu_0 I_i}{4\pi}
   \frac{\Delta\boldsymbol{\ell}_i\times
   (\mathbf{q}-\mathbf{p}_i)}
   {|\mathbf{q}-\mathbf{p}_i|^3},

then sums the contributions from all segments:

.. math::

   \mathbf{B}(\mathbf{q})\approx\sum_i \mathbf{B}_i(\mathbf{q}).

For a closed coil, the last segment connects the final sample back to the
first. In the project's coil-array helper, positions are sampled over one
period without duplicating the endpoint, and each segment displacement is
formed by subtracting the current sample position from the next one,
including this wraparound segment.

This is a numerical approximation to the line integral. It treats each
short piece using its displacement and a representative position, rather
than integrating the exact changing direction and distance along that piece.
The approximation improves as the segments become short enough to follow
the coil's shape and as their contributions are resolved accurately at the
query points.

The core routine accepts segment currents, segment positions, segment
displacements, and query points. It computes a contribution for every
segment and sums over segments for each query point. A batching variant
evaluates query points in smaller groups to manage memory for large
calculations; batching changes how the work is organized, not the underlying
field model.

11.5 What the field depends on
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The computed field depends on several pieces of input:

* **Coil path:** segment positions and directions define where current flows.
* **Current:** larger current scales the contribution proportionally, and a
  negative current reverses it.
* **Query location:** the field changes with position because both the
  direction and distance from every segment change.
* **Segment sampling:** the locations and displacement vectors approximate
  the continuous path.
* **Units:** the numerical constant assumes SI units. With current in
  amperes and positions and segment displacements in metres, the result is
  in tesla.

The permeability constant in this implementation is μ₀=4π×10⁻⁷ in SI
units. If coordinates are supplied in centimetres or another unit without
conversion, the distances in the denominator will be inconsistent with this
constant and the resulting field scale will be wrong. Unit consistency is
therefore essential.

11.6 Why segment resolution matters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If a coil is represented by too few segments, its polygonal path may poorly
approximate the intended smooth curve. The field can then have noticeable
errors in both magnitude and direction. A coarse sampling can also miss
rapid changes in coil direction around tight bends.

The error is especially sensitive near the wire. Each segment contribution
contains distance in the denominator, so a query point close to a segment can
receive a much larger contribution than a distant point. A small change in
the query point or in the approximated path can therefore have a large
effect on the computed field nearby. Farther away, small path details tend to
matter less, though convergence should still be checked for the quantity of
interest.

There is no single segment count that guarantees accuracy for all coils and
query locations. A practical check is to compute the field with increasing
numbers of samples per coil and compare the vector components and magnitude
at representative points. Include points near the coils if those locations
matter to the application, and inspect the direction as well as the
magnitude. Stability at a few distant points does not prove accuracy close
to the conductor.

Uniform samples in the parameter s are only uniformly spaced in physical
distance when the coil parameterization has that property. If segment lengths
vary widely, a uniform count may leave some parts under-resolved. Sampling
should be dense enough to resolve both geometric bends and the field
variation relevant to the query region.

11.7 The filament model and its limits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A filament model concentrates the entire current into a line with zero
thickness. It is computationally convenient, but a real conductor has a
cross-section. The line model therefore does not resolve how current is
distributed across that cross-section or the detailed field within the
conductor. In particular, the idealized expression becomes singular when a
query point lies exactly on a line element, and it can be highly sensitive
very close to the wire. Do not interpret that singular or near-wire result as
a resolved field inside a real conductor.

The model also assumes the surrounding space is represented by free-space
permeability. It does not account for magnetic materials that can alter the
field, nor does it calculate resistive heating, mechanical forces, or
electrical circuit behavior. Those require additional models.

A finite-size coil surface or volume mesh from Chapter 10 describes the
conductor's geometry, but that does not automatically change this
Biot–Savart routine into a finite-cross-section current model. Geometry and
field formulation are separate choices.

11.8 A practical field-calculation workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before interpreting a computed field:

#. Confirm that every coil is closed and that its direction of traversal and
   current sign agree with the intended current direction.
#. Check that positions, segment displacements, query points, and currents
   use consistent SI units.
#. Confirm that the segment displacements follow the coil in the correct
   order and that the final segment closes the loop.
#. Increase the number of coil samples and compare field vectors at the
   locations that matter.
#. Check both field magnitude and direction, with particular attention to
   regions near the coils.
#. Avoid evaluating the ideal line model on the wire, where the expression is
   singular, and treat very near-wire predictions cautiously.
#. Confirm that the requested field includes the physical sources relevant
   to the question; this routine includes only the supplied coil currents.

These checks address numerical representation and model assumptions. They do
not validate the physical design or prove that all important sources have
been included.

11.9 Chapter summary
^^^^^^^^^^^^^^^^^^^^

A current flowing along a wire creates a magnetic field. The Biot–Savart law
assigns a vector contribution to each small wire element, and the total field
is the vector sum of those contributions. The project approximates the
integral by summing segment contributions from sampled coil paths, including
a closing segment for each loop.

The result depends on current, coil direction, query position, geometric
sampling, and consistent SI units. More segments generally improve the path
approximation, but accuracy must be checked for the query region, especially
near the wire. Because the model treats coils as ideal thin filaments in
free space, it does not resolve conductor thickness, magnetic materials, or
the detailed field inside the conductor.

**Reader outcome:** Explain the Biot–Savart segment sum, interpret the role
of current direction and coil sampling, check convergence at relevant
locations, and recognize when a thin-wire field model is insufficient.


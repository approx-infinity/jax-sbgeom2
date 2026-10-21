3. Calculus of parameterized curves and surfaces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Calculus and surface geometry: Chapters 3–4
   :local:
   :depth: 2

Curves and surfaces are often given to a computer as formulas that take
parameters and return physical points. Calculus explains what those formulas
say locally: their derivatives identify tangent directions, describe local
stretching, and reveal where a parameterization ceases to behave like a
smooth curve or surface. This chapter develops those ideas carefully, with
special attention to the distinction between a defect in coordinates and a
defect in the actual geometry.

Parameter domains and geometric maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A parameterization is a map from a simpler domain into physical space. A
curve is represented by

.. math::

   \mathbf{x}: I\subseteq\mathbb{R}\to\mathbb{R}^3,
   \qquad t\mapsto\mathbf{x}(t),

where :math:`I` is an interval or a periodic parameter domain. A surface is
represented by

.. math::

   \mathbf{x}: D\subseteq\mathbb{R}^2\to\mathbb{R}^3,
   \qquad (u,v)\mapsto\mathbf{x}(u,v).

The domain may be a rectangle, a periodic rectangle with identified edges, or
several coordinate patches. Its points are labels, not physical points. The
map assigns a physical location to each label. Different labels may even map
to the same physical point, as happens at the seam of a periodic angular
coordinate or at a pole of a spherical coordinate chart.

The **image** of the map is the set of physical points it reaches. A
parameterization and its image are related but not identical concepts. The
image is the geometric set; the parameterization also describes how that set
is traversed or covered. Repeated coverage, uneven parameter speed, and
coordinate singularities can affect calculations even if the image looks
unchanged.

For a stellarator surface, angular parameters often range over intervals of
length :math:`2\pi`, with periodic identification at the interval boundaries.
The physical point can be written :math:`\mathbf{x}(s,\theta,\zeta)`, where
:math:`s` selects a member of a surface family and :math:`\theta,\zeta` label a
position on that surface. If :math:`s` is fixed, the remaining map has a
two-dimensional parameter domain and a three-dimensional physical image.
The exact names and scaling of these coordinates are conventions of the
representation and must be read from the data source.

Derivatives of a curve
^^^^^^^^^^^^^^^^^^^^^^

For a differentiable curve :math:`\mathbf{x}(t)`, the derivative

.. math::

   \mathbf{x}'(t)=\frac{d\mathbf{x}}{dt}

is the instantaneous change in physical position per unit parameter change.
To see why it is tangent, consider a small increment :math:`h`. Differentiability
means

.. math::

   \mathbf{x}(t+h) = \mathbf{x}(t) + h\mathbf{x}'(t) + o(h),

where :math:`o(h)` denotes an error whose size divided by :math:`|h|` tends to zero
as :math:`h\to0`. Thus, at sufficiently small scale, the curve's displacement
is aligned with :math:`\mathbf{x}'(t)`. The derivative is a vector in physical
space, not a point on the curve.

Its magnitude

.. math::

   \left\|\mathbf{x}'(t)\right\|

is the curve's speed with respect to the chosen parameter. It is not always
one. If :math:`t` is time, the magnitude is physical speed; if :math:`t` is an
angle or an arbitrary spline parameter, it is physical distance per unit of
that parameter. The infinitesimal arc length is

.. math::

   d\ell = \|\mathbf{x}'(t)\|\,dt,

assuming the parameter is traversed in the increasing direction. The total
length over :math:`[a,b]` is the integral of this speed. A curve is **regular**
at :math:`t` if :math:`\mathbf{x}'(t)\ne\mathbf{0}`; it is regular on an interval
if this holds throughout the interval. At a regular point, there is a
well-defined tangent direction. A zero derivative means this particular
parameterization pauses or loses its first-order direction. It does not by
itself prove the geometric curve has a sharp corner; it may be a removable
parameterization problem.

For example, the unit circle can be parameterized by

.. math::

   \mathbf{x}(t)=(\cos t,\sin t,0),
   \qquad
   \mathbf{x}'(t)=(-\sin t,\cos t,0).

The speed is one, so :math:`t` is arc length on this unit circle (up to an
additive constant). If we instead use :math:`\mathbf{y}(q)=(\cos q^2,\sin q^2,0)` for :math:`q\ge0`, the image is still the circle arc covered by the
allowed values, but the speed is :math:`2q`. At :math:`q=0` the derivative vanishes:
the parameterization starts at rest even though the circle itself is smooth
there. This example separates the shape from the rate at which parameters
move over that shape.

Reparameterization of a curve
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`t=\phi(q)` be a differentiable change of curve parameter. The new
description is :math:`\widetilde{\mathbf{x}}(q)=\mathbf{x}(\phi(q))`, so the
chain rule gives

.. math::

   \frac{d\widetilde{\mathbf{x}}}{dq}
   = \mathbf{x}'(\phi(q))\,\phi'(q).

If :math:`\phi'(q)>0`, the curve is traversed in the same direction and its
tangent vector is scaled by a positive factor. If :math:`\phi'(q)<0`, the
direction is reversed. If :math:`\phi'(q)=0`, the new parameterization may lose
regularity even though the original one was regular. Arc length and the
geometric tangent line are invariant under a smooth, one-to-one
reparameterization, but the derivative vector and its magnitude change.

This matters for coil curves and sampled surface contours. A discretization
that uses equal increments of a parameter will not generally use equal
physical spacing unless the parameter is proportional to arc length. The
resulting point density can affect quadrature accuracy, mesh quality, and
finite-difference estimates.

Derivatives of a surface
^^^^^^^^^^^^^^^^^^^^^^^^

For a differentiable surface map :math:`\mathbf{x}(u,v)`, the partial
derivatives are

.. math::

   \mathbf{x}_u = \frac{\partial\mathbf{x}}{\partial u},
   \qquad
   \mathbf{x}_v = \frac{\partial\mathbf{x}}{\partial v}.

Each is a physical vector. The first describes the change in position from
varying :math:`u` while holding :math:`v` fixed; the second does the reverse. For
small parameter changes :math:`\Delta u,\Delta v`, the first-order displacement
is

.. math::

   \Delta\mathbf{x}
   \approx \mathbf{x}_u\Delta u + \mathbf{x}_v\Delta v.

Consequently, all first-order displacements from the point lie in the span
of these two vectors. If they are independent, this span is a plane: the
surface's tangent plane. If they are dependent, the first-order image is only
a line or a point, and the parameterization is not a regular surface there.

Collecting the two tangent vectors as columns gives the derivative matrix
(Jacobian):

.. math::

   J_{\mathbf{x}}(u,v)
   = \begin{bmatrix} \vert & \vert \\
       \mathbf{x}_u & \mathbf{x}_v \\
       \vert & \vert \end{bmatrix}
   \in\mathbb{R}^{3\times2}.

For an increment :math:`\Delta\mathbf{q}=(\Delta u,\Delta v)^T`,

.. math::

   \Delta\mathbf{x}\approx J_{\mathbf{x}}\Delta\mathbf{q}.

This is a linear map from parameter increments to physical displacements.
The approximation becomes accurate to first order as the increment tends to
zero if the map is differentiable. It does not claim that a finite parameter
step follows a straight line in physical space; the surface may curve, and
higher-order terms account for that curvature.

The tangent plane is an approximation to the surface near a point. It can be
useful for local geometry, projection, and linearization, but its accuracy is
local. Moving far from the point can make the tangent-plane approximation
poor even when the surface map is perfectly smooth.

Regular surfaces and degeneracy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A surface parameterization is **regular** at :math:`(u,v)` when
:math:`\mathbf{x}_u` and :math:`\mathbf{x}_v` are linearly independent. Equivalent
tests are

.. math::

   \operatorname{rank}(J_{\mathbf{x}})=2,
   \qquad
   \mathbf{x}_u\times\mathbf{x}_v\ne\mathbf{0}.

At a regular point, the tangent plane has dimension two, and the normalized
cross product gives a unit normal after an orientation has been chosen:

.. math::

   \mathbf{n}
   = \frac{\mathbf{x}_u\times\mathbf{x}_v}
          {\|\mathbf{x}_u\times\mathbf{x}_v\|}.

The denominator is the local area scale, so this formula is undefined where
the tangent vectors become dependent. Numerically, it can also be unreliable
where their cross product is merely very small. Dividing by a tiny number
amplifies roundoff and derivative errors.

Regularity is a local property of a parameterization. It does not ensure the
map is globally one-to-one. Two distant parameter pairs can map to the same
physical point, producing a self-intersection or repeated coverage. Conversely,
a particular parameterization can fail at a point even when the geometric
surface itself is smooth and another chart could describe it regularly.
Local regularity and global injectivity answer different questions:

* **Local regularity:** Does the map span two independent tangent directions
  near this parameter value?
* **Global injectivity:** Does each physical point in the image have a unique
  parameter value, apart from intended periodic identifications?

Many geometric algorithms need the first condition locally. Operations that
assume a unique inverse parameterization, however, may also need a suitable
form of the second.

Worked example: a cylindrical surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider a cylinder of radius :math:`a>0`, with angular coordinate :math:`u` and
axial coordinate :math:`v`:

.. math::

   \mathbf{x}(u,v)=(a\cos u,\;a\sin u,\;v).

Its parameter derivatives are

.. math::

   \mathbf{x}_u=(-a\sin u,\;a\cos u,\;0),
   \qquad
   \mathbf{x}_v=(0,0,1).

They are perpendicular and have lengths :math:`a` and :math:`1`. Their cross
product is :math:`(a\cos u,a\sin u,0)`, which is nonzero for :math:`a>0`. The map
is regular, and the outward unit normal is
:math:`(\cos u,\sin u,0)` under the parameter ordering :math:`(u,v)`. The norm of
the cross product is :math:`a`, meaning a small angular increment :math:`du` and
axial increment :math:`dv` span approximately area :math:`a\,du\,dv`. The angle
parameter is dimensionless, and the area scale has units of length; after
multiplication by :math:`dv`, which has units of length, the result has units of
area.

If the same cylinder is parameterized with :math:`w=2u`, the angular tangent
vector doubles in magnitude and the parameter domain must cover only half as
much :math:`w`-range for one complete wrap. The geometry is unchanged, but the
coordinate area scale and integration limits both change. A correctly
transformed integral gives the same physical area.

Orientation and the order of parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The normal formula uses an ordered pair of tangent directions. Reversing
their order reverses the normal:

.. math::

   \mathbf{x}_v\times\mathbf{x}_u
   = -\left(\mathbf{x}_u\times\mathbf{x}_v\right).

Thus a surface parameterization induces an orientation through its parameter
ordering. Choosing the opposite orientation does not change the underlying
surface, but it changes the sign of oriented quantities such as flux through
the surface and signed volume. Unsigned area uses the norm and is unchanged.

In discrete meshes, the same issue appears as vertex ordering. Swapping two
vertices of an oriented triangle reverses its normal. Tetrahedral vertex
ordering similarly affects the sign of its signed volume. Consistent
orientation is therefore not cosmetic: it controls signs in calculations
and can reveal errors in mesh connectivity or boundary conventions.

The convention “outward” is meaningful only when the surface bounds a region
and a consistent outward side can be selected. For a closed stellarator
boundary, an outward normal is usually intended, but the formula's sign still
depends on the order and orientation of the angular parameters. It should be
checked against a known location or an independent geometric test rather than
assumed from the cross-product formula alone.

Coordinate changes on surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let new parameters :math:`(p,q)` describe the same surface through a smooth
coordinate map :math:`(u,v)=\boldsymbol{\phi}(p,q)`. The new surface map is
:math:`\widetilde{\mathbf{x}}=\mathbf{x}\circ\boldsymbol{\phi}`. Applying the
chain rule gives

.. math::

   J_{\widetilde{\mathbf{x}}}
   = J_{\mathbf{x}}J_{\boldsymbol{\phi}}.

The columns of :math:`J_{\boldsymbol{\phi}}` tell how the new coordinate
directions combine the old ones. If this coordinate change is locally
invertible, its two-by-two Jacobian has nonzero determinant. The tangent
plane as a physical subspace is unchanged, although its coordinate basis
vectors and their lengths may change. The cross product's orientation is
preserved if the coordinate change has positive determinant and reversed if
that determinant is negative.

This chain rule also explains how derivatives propagate through a sequence
of maps. If parameters first map to an intermediate representation and then
to physical space, the total Jacobian is the product of the component
Jacobians in the order of composition. The same principle underlies
automatic differentiation: it repeatedly applies the chain rule to the
operations that form a geometry calculation.

Coordinate singularities versus geometric singularities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **coordinate singularity** occurs when a chosen coordinate description
breaks down even though the geometric object is smooth. Longitude is
undefined at the poles of a sphere, for example. A spherical parameterization
may have one angular derivative vanish at a pole, but the sphere itself has
no sharp point there. A different local coordinate chart covers the pole
regularly.

A **geometric singularity** is a defect in the object itself, such as a
corner, cusp, pinch, or self-intersection, depending on the mathematical
definition and context. A rank drop in one parameterization does not
automatically distinguish these cases. One must inspect whether an alternate
regular chart exists and whether the physical image has a genuine defect.

There are also maps that are smooth and regular locally but not globally
one-to-one. A surface can wrap around and intersect itself. In such a case,
each local patch may have a valid tangent plane, while a global operation
such as finding a unique nearest parameter value becomes ambiguous. This is
why local derivative checks cannot replace global collision or injectivity
checks.

For an axisymmetric torus parameterized by two angles, the map can remain
regular on the toroidal surface, while a larger flux-coordinate map that
includes a radial-like coordinate may become singular at the magnetic axis.
At the axis, the poloidal angle can lose a unique physical meaning because
the minor radius has collapsed to zero. That behavior may reflect the
coordinate system rather than a defect in each finite-radius surface. The
right interpretation depends on which map is being examined: the fixed
surface map or the full three-coordinate map.

What derivatives can and cannot guarantee
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Derivatives provide local information. At a regular point, they specify the
best linear approximation to the map, the tangent directions, and local
stretching. They do not by themselves guarantee that:

* the parameterization covers the intended physical surface exactly once;
* two separate parts of the surface do not collide or intersect;
* a finite mesh is sufficiently resolved to capture curvature;
* numerically approximated derivatives are accurate;
* a field or integral computed from the geometry is physically valid.

Those questions require additional global checks, discretization studies, or
physical assumptions. In particular, smooth formulas can produce poorly
resolved geometry if their high-frequency features are sampled too coarsely.
And finite differences can be inaccurate when the step is too large to be
local or so small that floating-point cancellation dominates.

For robust calculations, derivative-based checks should be interpreted with
scales and tolerances. A condition such as
:math:`\|\mathbf{x}_u\times\mathbf{x}_v\|>0` is exact mathematics; in floating
point, software needs a threshold relative to characteristic lengths and
parameter scaling. A fixed absolute threshold may incorrectly classify a
small object as degenerate or miss degeneration in a very large one.

Summary and bridge to Chapter 4
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A curve is a one-parameter map and a surface is a two-parameter map into
physical space. Their derivatives map parameter increments to local physical
displacements. For a regular curve, the derivative defines its tangent
direction; for a regular surface, two independent partial derivatives define
the tangent plane. Their cross product gives an oriented normal and local
area scale. Reparameterization changes coordinate derivatives while
preserving the represented geometry when the coordinate change is valid.

The next chapter formalizes measurement on a parameterized surface. It uses
tangent vectors to build the metric coefficients that determine lengths,
angles, and area, and distinguishes coordinate effects from intrinsic
geometric measurements.

4. Surface metrics and differential geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The derivatives of a surface parameterization give tangent vectors, but the
vectors alone do not yet tell us how to measure an arbitrary small movement
on the surface. The **metric** packages the lengths and angles induced by the
embedding into physical space. It lets us compute distances and areas from
parameter changes, compare different coordinate systems, and identify when
coordinates are becoming singular. This chapter develops the surface metric,
often called the first fundamental form, and explains what it can reveal—and
what it cannot reveal—about a curved surface.

From parameter changes to physical displacement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let a regular surface be parameterized by
:math:`\mathbf{x}(u,v)\in\mathbb{R}^3`. A small parameter displacement is
:math:`d\mathbf{q}=(du,dv)^T`. By the differential, or first-order part of the
change in the map, the associated physical displacement is

.. math::

   d\mathbf{x}=\mathbf{x}_u\,du+\mathbf{x}_v\,dv.

Here :math:`d\mathbf{x}` is a vector tangent to the surface at the point under
consideration. Its squared Euclidean length is

.. math::

   d\ell^2 = d\mathbf{x}\cdot d\mathbf{x}.

Substituting the expression for :math:`d\mathbf{x}` and expanding the dot
product gives

.. math::

   d\ell^2 = E\,du^2 + 2F\,du\,dv + G\,dv^2,

where

.. math::

   E=\mathbf{x}_u\cdot\mathbf{x}_u,
   \qquad F=\mathbf{x}_u\cdot\mathbf{x}_v,
   \qquad G=\mathbf{x}_v\cdot\mathbf{x}_v.

These three scalar fields are the **metric coefficients** in the coordinates
:math:`(u,v)`. They depend on position in parameter space in general. The
coefficient :math:`E` gives the squared physical length per squared unit of the
:math:`u`-parameter direction; :math:`G` does the same for :math:`v`; and :math:`F`
measures how much the two coordinate directions are aligned. If :math:`F=0`,
the coordinate tangent directions are perpendicular at that point. If
:math:`F\ne0`, changes in :math:`u` and :math:`v` are not orthogonal in physical space.

The differential notation describes the local approximation. For a finite
change, the straight-line displacement between endpoints is not usually
equal to the length of a path along the surface. To find the length of a
parameterized path :math:`(u(t),v(t))`, substitute its rates into the metric and
integrate:

.. math::

   L = \int_{t_0}^{t_1}
       \sqrt{E\dot u^2+2F\dot u\dot v+G\dot v^2}\,dt.

The dot above a parameter denotes derivative with respect to path parameter
:math:`t`. The metric gives the infinitesimal length element; integration
accumulates it along the selected path. The shortest surface path between two
points is a separate optimization problem over possible paths.

The first fundamental form as a matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The metric coefficients can be collected in the symmetric matrix

.. math::

   g = \begin{bmatrix} E & F \\ F & G \end{bmatrix}.

Then the length formula is compactly written

.. math::

   d\ell^2 = d\mathbf{q}^{T}g\,d\mathbf{q},
   \qquad d\mathbf{q}=\begin{bmatrix}du\\dv\end{bmatrix}.

This quadratic form is the **first fundamental form**. It is called
“fundamental” because it contains the intrinsic length and angle information
induced on the surface by its embedding in Euclidean space. The matrix is
positive definite at a regular point: for any nonzero parameter increment,
:math:`d\mathbf{q}^{T}g\,d\mathbf{q}>0`. If it vanishes for a nonzero
increment, that increment produces no first-order physical displacement and
the parameterization is degenerate.

The metric is a Gram matrix: it is formed by taking pairwise dot products of
the tangent vectors. In matrix form, if :math:`J=[\mathbf{x}_u\;\mathbf{x}_v]`
is the :math:`3\times2` derivative matrix, then

.. math::

   g=J^T J.

This identity is valuable computationally and conceptually. It shows that
the metric is determined by the local derivative of the parameterization,
and it guarantees symmetry. It also means :math:`g` is positive definite
exactly when the two tangent vectors are independent (for a regular surface).

Lengths, angles, and projections
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The metric measures the physical length of a parameter direction. For a
parameter-space direction :math:`\mathbf{a}=(a^u,a^v)^T`, its corresponding
physical tangent vector is
:math:`J\mathbf{a}=a^u\mathbf{x}_u+a^v\mathbf{x}_v`. Its squared length is

.. math::

   \|J\mathbf{a}\|^2 = \mathbf{a}^T g\mathbf{a}.

For two parameter directions :math:`\mathbf{a}` and :math:`\mathbf{b}`, their
physical tangent vectors have inner product

.. math::

   (J\mathbf{a})\cdot(J\mathbf{b}) = \mathbf{a}^Tg\mathbf{b}.

Their angle :math:`\alpha` can therefore be computed without separately
constructing the physical vectors, as long as neither vector is zero:

.. math::

   \cos\alpha =
   \frac{\mathbf{a}^Tg\mathbf{b}}
        {\sqrt{\mathbf{a}^Tg\mathbf{a}}\sqrt{\mathbf{b}^Tg\mathbf{b}}}.

This formula generalizes the ordinary dot-product angle formula to
coordinates whose axes need not be unit length or orthogonal. For the
coordinate directions themselves, the angle between :math:`\mathbf{x}_u` and
:math:`\mathbf{x}_v` satisfies

.. math::

   \cos\alpha = \frac{F}{\sqrt{EG}}.

The inequality :math:`|F|\le\sqrt{EG}` follows from the Cauchy–Schwarz
inequality. Equality means the tangent vectors are parallel and the metric
has lost rank, so a regular surface requires strict inequality.

Area from the metric determinant
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The physical area scale of a small parameter patch is the area of the
parallelogram spanned by :math:`\mathbf{x}_u du` and :math:`\mathbf{x}_v dv`:

.. math::

   dA = \|\mathbf{x}_u\times\mathbf{x}_v\|\,du\,dv.

The square of the cross-product magnitude can be expanded using dot
products:

.. math::

   \|\mathbf{x}_u\times\mathbf{x}_v\|^2
   = (\mathbf{x}_u\cdot\mathbf{x}_u)
     (\mathbf{x}_v\cdot\mathbf{x}_v)
     -(\mathbf{x}_u\cdot\mathbf{x}_v)^2
   = EG-F^2.

Since :math:`\det g=EG-F^2`, the unsigned area element is

.. math::

   dA = \sqrt{\det g}\,du\,dv
      = \sqrt{EG-F^2}\,du\,dv.

The determinant measures the squared area scale; its square root is the
area scale. It is nonnegative for a valid metric, and it is positive at
regular points. If it is zero, the tangent parallelogram has zero area and
the parameterization fails to span a two-dimensional tangent plane there.

This is the rectangular-Jacobian counterpart of the determinant rule from
Chapter 2. The derivative matrix :math:`J` has two columns and three rows, so it
has no determinant. Its Gram matrix :math:`J^TJ` is square, and
:math:`\sqrt{\det(J^TJ)}` gives the area scale. In higher dimensions the same
idea is used for embedded surfaces: the determinant of the Gram matrix
measures the squared volume of the parallelepiped spanned by tangent vectors.

Units provide a useful check. If :math:`u,v` are dimensionless angles and
:math:`\mathbf{x}` is measured in meters, then :math:`E,F,G` have units of square
meters and :math:`\sqrt{\det g}` has units of square meters. If the coordinates
carry units, the metric coefficients also carry the corresponding parameter
units in their denominators, and multiplication by :math:`du\,dv` restores
physical area units.

Orthogonal and non-orthogonal coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If :math:`F=0`, the parameter coordinate curves meet at right angles. The
metric is diagonal and

.. math::

   d\ell^2=E\,du^2+G\,dv^2,
   \qquad dA=\sqrt{EG}\,du\,dv.

It is common to write :math:`h_u=\sqrt E` and :math:`h_v=\sqrt G`, called scale
factors. A parameter increment :math:`du` along a coordinate curve then
corresponds locally to physical distance :math:`h_u|du|`, and similarly for
:math:`v`. Orthogonal coordinates simplify many formulas, but orthogonality is
not guaranteed and is not required for the metric framework.

When :math:`F\ne0`, the parameter directions are oblique. Dropping the cross
term :math:`2Fdu\,dv` would then give incorrect lengths. For example, if the
two coordinate tangent vectors are nearly parallel, moving in one parameter
direction can partly cancel movement in the other. The cross term captures
that interaction. This is one reason it is safer to derive length and area
from tangent vectors or the full metric rather than assume coordinates are
orthogonal.

Worked example: the cylinder revisited
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use the cylindrical surface from Chapter 3:

.. math::

   \mathbf{x}(u,v)=(a\cos u,a\sin u,v).

The tangent vectors have lengths :math:`a` and :math:`1`, and are perpendicular.
Thus

.. math::

   E=a^2,\qquad F=0,\qquad G=1,
   \qquad
   g=\begin{bmatrix}a^2&0\\0&1\end{bmatrix}.

For a path :math:`u(t),v(t)`, its speed along the cylinder is
:math:`\sqrt{a^2\dot u^2+\dot v^2}`. A full revolution at fixed height has
:math:`\dot v=0` and :math:`u` running from 0 to :math:`2\pi`, so its length is
:math:`\int_0^{2\pi}a\,du=2\pi a`, as expected. The area element is
:math:`a\,du\,dv`; integrating over one full angular turn and a height interval
of length :math:`H` gives lateral area :math:`2\pi aH`.

The metric coefficients distinguish coordinate increments from physical
distances. One radian of angular change corresponds locally to distance
:math:`a`, whereas one unit of axial change corresponds to one physical unit
along the axis. If :math:`a` is very large or very small, the same angular grid
spacing gives a different physical mesh spacing around the cylinder.

Worked example: a sphere and a chart singularity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A sphere of radius :math:`R>0` can be parameterized by longitude :math:`\lambda`
and latitude :math:`\varphi`:

.. math::

   \mathbf{x}(\lambda,\varphi) =
   (R\cos\varphi\cos\lambda,
    R\cos\varphi\sin\lambda,
    R\sin\varphi).

Computing the dot products of its parameter derivatives gives

.. math::

   E=R^2\cos^2\varphi,\qquad F=0,\qquad G=R^2,
   \qquad
   dA=R^2|\cos\varphi|\,d\lambda\,d\varphi.

For latitude in :math:`[-\pi/2,\pi/2]`, :math:`\cos\varphi\ge0`, so the absolute
value can be removed. At either pole, :math:`E=0`: changing longitude does not
move the physical point. The coordinate metric is singular there because
longitude is not defined at a pole. The sphere remains smooth; another chart
can cover that neighborhood without this degeneracy. This is a concrete
example of a coordinate singularity rather than a geometric singularity.

Coordinate transformation law
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose :math:`(p,q)` are new coordinates related to the old ones by
:math:`(u,v)=\boldsymbol{\phi}(p,q)`. Define the two-dimensional coordinate
Jacobian

.. math::

   C=\frac{\partial(u,v)}{\partial(p,q)}.

The chain rule gives :math:`J_{new}=J_{old}C`. Since :math:`g=J^TJ`, the new
metric is

.. math::

   g_{new}=C^Tg_{old}C.

This is called the transformation law for a covariant metric. The component
matrix changes, but the physical length does not. Indeed,

.. math::

   d\mathbf{p}^Tg_{new}d\mathbf{p}
   = (C d\mathbf{p})^Tg_{old}(C d\mathbf{p}),

which is the old length expression for the same physical displacement.

Taking determinants yields
:math:`\det g_{new}=(\det C)^2\det g_{old}`, so
:math:`\sqrt{\det g_{new}}=|\det C|\sqrt{\det g_{old}}`. This is exactly the
factor needed to transform a parameter-domain area integral. The absolute
value ensures unsigned area does not depend on whether the coordinate change
preserves or reverses orientation. For oriented integrals, the sign of
:math:`\det C` must instead be tracked consistently.

The transformation law is also a practical consistency check. If two
parameterizations describe the same patch and a smooth invertible
coordinate change connects them, their metric coefficients need not match,
but lengths and areas computed with the corresponding transformed
coordinates must agree.

Intrinsic and extrinsic information
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The metric describes the geometry that can be measured while remaining on
the surface: lengths of paths, angles between tangent directions, and area.
These are called **intrinsic** measurements. They can be determined from the
first fundamental form without reference to how the surface sits in the
surrounding three-dimensional space.

The metric alone does not fully describe the surface's bending in ambient
space. A flat sheet and a cylinder can have the same local metric after
appropriate coordinates: both can be unrolled without stretching, even
though the cylinder bends in three dimensions. To describe how the surface
normal changes and how the surface bends relative to its surroundings, one
needs **extrinsic** information such as the second fundamental form and
curvature. That is the subject of Chapter 5.

This distinction does not mean the embedding is irrelevant to the metric. In
this chapter the metric was derived from the embedding :math:`\mathbf{x}(u,v)`.
It means that after the metric is known, intrinsic measurements can be made
without retaining the full three-dimensional coordinates. Different
embeddings may share the same intrinsic metric while having different
extrinsic shapes.

Coordinate degeneracy and numerical diagnostics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The metric is positive definite at a regular point. Its determinant is the
square of the area scale, and its eigenvalues are the squared singular values
of the surface derivative matrix. If the smaller eigenvalue approaches zero,
the parameterization becomes highly compressed in one tangent direction.
The surface may still be geometrically smooth, but calculations that invert
the metric or solve for parameter changes can become poorly conditioned.

In numerical work, it is useful to inspect scale as well as exact rank. A
very small :math:`\det g` can arise because the physical patch is genuinely
small, because the coordinates have been scaled unusually, or because the
parameterization is nearly degenerate. Comparing :math:`\det g` to a fixed
absolute threshold without accounting for characteristic length scales can
be misleading. Ratios of metric eigenvalues or singular values are often
more informative about anisotropic distortion, while the overall magnitude
records physical area scaling.

The metric also depends on derivatives. If derivatives are estimated from a
coarse grid, the resulting metric can be inaccurate even when point locations
look plausible. A robust check can compare analytic or automatic derivatives
with refined finite differences, evaluate expected symmetry and periodicity,
and confirm that integrated areas converge as resolution increases. Such
checks assess numerical representation; they do not establish that the input
surface is the physically correct one.

How the metric is used in stellarator geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For Fourier-defined surfaces, evaluate the surface and its two angular
derivatives, then form :math:`E,F,G`. These coefficients support local length,
angle, and area calculations and can identify distorted or nearly singular
parameter regions. If surfaces are sampled to make meshes, the metric
indicates how a uniform angular grid translates into physical edge lengths.
Regions with large metric scale may need finer angular sampling to achieve a
target physical resolution.

For families of nested surfaces, one can also include a radial-like
coordinate and build a three-dimensional metric from all three coordinate
derivatives. Its determinant relates coordinate volume to physical volume.
That construction depends on the chosen flux-coordinate map and may become
singular at locations such as the magnetic axis. A fixed surface's two-
dimensional metric and the full three-coordinate metric answer different
questions, so one should state which map is being analyzed.

The metric is therefore a bridge between analytic geometry and numerical
work. It translates parameter spacing into physical spacing, supports
quadrature and mesh design, and helps diagnose degeneracy. It is not by
itself a guarantee of mesh quality, global non-self-intersection, or physical
validity.

Summary and bridge to Chapter 5
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The first fundamental form is the quadratic rule that converts parameter
increments into physical squared length. Its coefficients are dot products
of surface tangent vectors, and its matrix is the Gram matrix :math:`J^TJ`.
Its determinant gives the squared local area scale, so the area element is
:math:`\sqrt{\det g}\,du\,dv`. Under a coordinate change the matrix transforms
as :math:`C^TgC`, while physical lengths and areas remain unchanged when the
measure is transformed consistently. The metric records intrinsic
measurements but does not fully describe the surface's bending in space.

Chapter 5 develops that missing extrinsic information through the changing
normal, the shape operator, and curvature. These concepts explain how the
surface bends and why curvature controls the behavior of normal offsets.


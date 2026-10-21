Part II — Curved surfaces and stellarator representations
---------------------------------------------------------

.. contents:: Curvature: Chapter 5
   :local:
   :depth: 2

5. Curvature beyond the beginner's picture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Curvature measures how directions and surface normals change as we move
through space. Chapter 4 described measurements made along a surface using
its metric. This chapter adds information about how the surface is bent
inside three-dimensional space. We derive curvature from the changing
unit normal, distinguish several related curvature quantities, and make
their sign conventions explicit. We also study curvature of curves,
because coil geometry and moving frames rely on it.

Curvature of a plane curve
^^^^^^^^^^^^^^^^^^^^^^^^^^

Start with a regular curve :math:`\mathbf{x}(t)`, where
:math:`\mathbf{x}'(t)\ne\mathbf{0}`. Its unit tangent is

.. math::

   \mathbf{T}(t)=\frac{\mathbf{x}'(t)}{\|\mathbf{x}'(t)\|}.

The curve's direction changes as we move along it. Curvature measures the
rate of this change with respect to physical arc length :math:`\ell`, not with
respect to an arbitrary parameter:

.. math::

   \boldsymbol{\kappa}=\frac{d\mathbf{T}}{d\ell},
   \qquad
   \kappa=\left\|\frac{d\mathbf{T}}{d\ell}\right\|.

The vector :math:`\boldsymbol{\kappa}` points toward the instantaneous center of
bending, and its magnitude :math:`\kappa` is the scalar curvature. A straight
line has zero curvature. A circle of radius :math:`R` has curvature
:math:`1/R`: smaller circles turn more sharply. Curvature has units of inverse
length.

If the curve is parameterized by arc length, its speed is one and
:math:`\boldsymbol{\kappa}=\mathbf{x}''(\ell)`. For a general parameter :math:`t`,
write :math:`v=\|\mathbf{x}'(t)\|`. Since :math:`d/d\ell=(1/v)d/dt`, the curvature
vector is

.. math::

   \boldsymbol{\kappa}
   = \frac{1}{v}\frac{d}{dt}
     \left(\frac{\mathbf{x}'}{v}\right).

In three dimensions, its magnitude can also be calculated as

.. math::

   \kappa = \frac{\|\mathbf{x}'\times\mathbf{x}''\|}
                  {\|\mathbf{x}'\|^3},

provided the curve is twice differentiable and regular. This formula is
invariant under regular reparameterization: changing the parameter changes
the derivatives in the expression, but not the physical curvature.

The osculating circle is the circle that best matches a sufficiently smooth
curve near a point to second order. Its radius is the **radius of curvature**
:math:`\rho=1/\kappa` when :math:`\kappa>0`. When curvature is zero, the osculating
radius is infinite, consistent with a locally straight curve. This local
circle is a useful approximation, not a claim that the curve remains circular
over a finite interval.

The Frenet frame and torsion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At a point where curvature is nonzero, define the principal normal

.. math::

   \mathbf{N}=\frac{d\mathbf{T}/d\ell}{\kappa},
   \qquad \mathbf{B}=\mathbf{T}\times\mathbf{N}.

The three unit vectors :math:`(\mathbf{T},\mathbf{N},\mathbf{B})` form the
Frenet frame. For a sufficiently smooth curve, their derivatives with
respect to arc length satisfy the Frenet–Serret equations:

.. math::

   \frac{d\mathbf{T}}{d\ell}=\kappa\mathbf{N},\qquad
   \frac{d\mathbf{N}}{d\ell}=-\kappa\mathbf{T}+\tau\mathbf{B},\qquad
   \frac{d\mathbf{B}}{d\ell}=-\tau\mathbf{N}.

The scalar :math:`\tau` is **torsion**, which measures how the curve twists out
of its osculating plane. A planar curve has zero torsion wherever the Frenet
frame is defined. Like curvature, torsion has units of inverse length.

The Frenet frame has a limitation: it depends on :math:`\kappa>0`. At a point
where curvature vanishes, the direction of :math:`\mathbf{N}` is undefined or
may change abruptly. Near such points, small numerical errors can cause large
frame rotations. This is one reason finite-size coil constructions often
use rotation-minimizing frames instead of Frenet frames; those frames are
designed to avoid unnecessary twist and can remain better behaved through
low-curvature regions. Chapter 11 develops this in the context of swept coil
geometry.

A curve parameterized by Fourier series may be smooth in exact arithmetic,
yet its discretely estimated curvature can be noisy. Curvature uses second
derivatives (or equivalent changes in tangent), which amplify high-frequency
errors and sampling noise more than position itself. Curvature diagnostics
therefore need adequate resolution and should be checked under refinement.

Surface normals and their derivatives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`\mathbf{x}(u,v)` be a regular surface with a chosen unit normal
:math:`\mathbf{n}(u,v)`. The normal is perpendicular to both tangent vectors:

.. math::

   \mathbf{n}\cdot\mathbf{x}_u=0,
   \qquad \mathbf{n}\cdot\mathbf{x}_v=0,
   \qquad \mathbf{n}\cdot\mathbf{n}=1.

Differentiate the last identity with respect to either parameter. For
example,

.. math::

   \mathbf{n}\cdot\mathbf{n}_u=0.

Thus each normal derivative is tangent to the surface. The normal changes
within the tangent plane as we move along the surface, and this change
encodes how the surface bends in space.

We choose the following sign convention throughout this chapter: the
**shape operator** (also called the Weingarten map) is minus the derivative
of the unit normal along tangent directions:

.. math::

   S(\mathbf{w})=-D_{\mathbf{w}}\mathbf{n}.

Here :math:`\mathbf{w}` is tangent and :math:`D_{\mathbf{w}}\mathbf{n}` is the
directional derivative of the normal as one moves along the surface in
direction :math:`\mathbf{w}`. Because the derivative is tangent, :math:`S` maps the
tangent plane to itself. Some texts define the shape operator without the
minus sign; every signed curvature then changes sign. Stating the convention
is essential when comparing formulas or software.

The minus sign has a useful consequence for an outward-oriented sphere: its
principal curvatures under this convention are negative. Other conventions
make them positive. Neither is inherently wrong; errors arise when formulas
from different conventions are combined without conversion.

Second fundamental form
^^^^^^^^^^^^^^^^^^^^^^^

The shape operator is a linear map on the tangent plane. It can be represented
by a bilinear form, the **second fundamental form**. Under the convention
above, define its coefficients by

.. math::

   b_{ij}=\mathbf{n}\cdot\mathbf{x}_{ij},
   \qquad i,j\in\{u,v\}.

This formula follows by differentiating
:math:`\mathbf{n}\cdot\mathbf{x}_j=0`:
:math:`\mathbf{n}_i\cdot\mathbf{x}_j=-\mathbf{n}\cdot\mathbf{x}_{ij}`, and
:math:`S(\mathbf{x}_i)=-\mathbf{n}_i`, so
:math:`S(\mathbf{x}_i)\cdot\mathbf{x}_j=b_{ij}`. The second fundamental form
therefore measures the normal component of second derivatives of the
parameterization.

The matrix

.. math::

   b=\begin{bmatrix}L&M\\M&N\end{bmatrix},
   \qquad L=\mathbf{n}\cdot\mathbf{x}_{uu},\quad
   M=\mathbf{n}\cdot\mathbf{x}_{uv},\quad
   N=\mathbf{n}\cdot\mathbf{x}_{vv},

is symmetric for a sufficiently smooth parameterization because mixed
partial derivatives agree. Do not confuse the coefficient named :math:`N` here
with the principal normal :math:`\mathbf{N}` of a curve; context and bold type
distinguish them. The coefficients :math:`E,F,G` from the first fundamental
form describe dot products of first derivatives, while :math:`L,M,N` describe
normal components of second derivatives.

If a tangent displacement has coordinate components :math:`d\mathbf{q}`, the
quadratic expression :math:`d\mathbf{q}^T b\,d\mathbf{q}` gives the normal
component of the surface's second-order displacement, up to the usual
Taylor factor of one half. It is a local measure of bending in a selected
tangent direction. Unlike the first fundamental form, the second fundamental
form changes sign when the chosen normal is reversed.

Shape operator in coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The metric matrix :math:`g` converts coordinate components of tangent vectors
into inner products, while :math:`b` records the second fundamental form. The
coordinate matrix of the shape operator is

.. math::

   [S]=g^{-1}b.

This is generally not a symmetric matrix under the ordinary Euclidean dot
product on coordinate tuples, because :math:`(u,v)` are not necessarily
orthonormal coordinates. It is self-adjoint with respect to the surface
metric: for tangent vectors :math:`\mathbf{a},\mathbf{c}`,
:math:`\langle S\mathbf{a},\mathbf{c}\rangle_g =\langle\mathbf{a},S\mathbf{c}\rangle_g`. This ensures its eigenvalues
are real and its principal directions can be chosen perpendicular in the
physical tangent-plane metric.

The matrix formula also clarifies the role of the two fundamental forms:
the first fundamental form is needed to interpret coordinate components as
physical tangent directions, and the second says how those directions bend.
Using only :math:`b` while ignoring :math:`g` would treat coordinate directions as
though they were orthonormal, which is generally incorrect.

Principal curvatures and directions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The eigenvectors of the shape operator are the **principal directions**.
Along such a direction, the normal changes parallel to the direction itself.
The corresponding eigenvalues are the **principal curvatures**, denoted
:math:`k_1` and :math:`k_2`:

.. math::

   S(\mathbf{e}_i)=k_i\mathbf{e}_i,\qquad i=1,2.

For a unit tangent direction :math:`\mathbf{w}`, its normal curvature is
:math:`\langle S\mathbf{w},\mathbf{w}\rangle`. The principal curvatures are
the maximum and minimum values of this normal curvature over all unit tangent
directions, under the stated sign convention. The principal directions are
orthogonal when the surface is regular and the shape operator is treated
with the induced metric.

Every tangent direction has some combination of the principal curvatures.
If :math:`\mathbf{w}=\cos\alpha\,\mathbf{e}_1+\sin\alpha\,\mathbf{e}_2`,
then its normal curvature is

.. math::

   k_n(\alpha)=k_1\cos^2\alpha+k_2\sin^2\alpha.

This is Euler's formula for normal curvature. It explains why a surface can
bend differently in different directions at the same point. At an umbilic
point, :math:`k_1=k_2`, and every tangent direction is principal; a sphere is
umbilic everywhere.

Mean and Gaussian curvature
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two commonly used scalar summaries are the **mean curvature** and
**Gaussian curvature**:

.. math::

   H=\frac{k_1+k_2}{2},
   \qquad K=k_1k_2.

Mean curvature is the average signed bending in the two principal directions.
Gaussian curvature is their product and records the local type of bending.
Both have units of inverse length for :math:`H`, and inverse length squared for
:math:`K`.

The possible signs of :math:`K` have direct geometric interpretations:

* If :math:`K>0`, the principal curvatures have the same sign. The surface bends
  to the same side in both principal directions, as at a sphere-like point.
* If :math:`K<0`, the principal curvatures have opposite signs. The surface is
  saddle-like: it bends toward one side in one direction and the other side
  in a perpendicular direction.
* If :math:`K=0`, at least one principal curvature vanishes. A cylinder has zero
  curvature along its axis and nonzero curvature around its circumference.

The sign of :math:`H` depends on orientation under our convention; the sign of
:math:`K` does not. Mean curvature is useful in surface evolution and in
describing average bending. Gaussian curvature has a deeper intrinsic
property: it can be computed from the first fundamental form and its
derivatives alone. This is the content of the Theorema Egregium. It means
that bending a sheet without stretching preserves Gaussian curvature, even
though its embedding and principal directions can change. Mean curvature
does not have this same intrinsic invariance.

Example: sphere and cylinder
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a sphere of radius :math:`R` with outward unit normal
:math:`\mathbf{n}=\mathbf{x}/R`, moving in a tangent direction changes the
normal by :math:`D_{\mathbf{w}}\mathbf{n}=\mathbf{w}/R`. Under
:math:`S=-D\mathbf{n}`,

.. math::

   k_1=k_2=-\frac{1}{R},\qquad
   H=-\frac{1}{R},\qquad K=\frac{1}{R^2}.

The negative principal curvatures indicate that the outward normal points
away from the sphere's center and the shape operator includes a minus sign.
If the inward normal were selected, both principal curvatures and :math:`H`
would be positive, while :math:`K` would remain positive.

For a circular cylinder of radius :math:`R`, the outward normal turns around the
circumference but does not change along the axis. With this convention, one
principal curvature is :math:`-1/R` and the other is zero. Therefore
:math:`H=-1/(2R)` and :math:`K=0`. The cylinder is curved in space but intrinsically
flat: its Gaussian curvature vanishes, consistent with its ability to be
unrolled onto a plane without stretching.

Orientation and coordinate dependence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Reversing the unit normal changes :math:`\mathbf{n}` to :math:`-\mathbf{n}`. The
shape operator and second fundamental form then change sign, so both
principal curvatures and mean curvature change sign. Gaussian curvature,
being a product of two principal curvatures, is unchanged. This is why
curvature reports should include the normal convention when signed values
are important.

Changing surface coordinates does not change the principal curvatures or the
geometric tangent directions they represent, although their coordinate
components change. The matrices :math:`g` and :math:`b` transform differently, and
the coordinate matrix :math:`g^{-1}b` changes by the corresponding change of
basis. Its eigenvalues remain the same under an invertible coordinate
change. This is analogous to representing the same linear map in different
bases.

The labels “maximum” and “minimum” for principal curvature refer to signed
normal curvature under a selected orientation. If the normal is reversed,
their numerical ordering reverses as well. Some applications report
unsigned curvature magnitudes instead; those should not be confused with the
signed principal curvatures used in differential geometry.

Curvature and normal offsets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Curvature controls how nearby normal-offset surfaces change size. For a
constant signed offset distance :math:`d`, define

.. math::

   \mathbf{x}_d=\mathbf{x}+d\mathbf{n}.

With the convention :math:`S=-D\mathbf{n}`, the derivative of this map in a
principal direction :math:`\mathbf{e}_i` is

.. math::

   D_{\mathbf{e}_i}\mathbf{x}_d
   = (1-dk_i)\mathbf{e}_i.

Thus a local tangent length in that direction is scaled by :math:`1-dk_i`, and
the local area scale relative to the original surface is
:math:`(1-dk_1)(1-dk_2)`, as long as the offset remains regular and the factors
have the intended orientation. When one factor reaches zero, the offset map
loses rank in that principal direction and can develop a focal singularity.
For an outward sphere, :math:`k_i=-1/R`, so an outward offset has scale
:math:`1+d/R`, correctly increasing the radius from :math:`R` to :math:`R+d`.

This is a local condition only. Even if neither factor vanishes, offset
parts from distant regions can intersect globally. Chapter 10 examines
local reach, focal distance, variable offsets, and self-intersection in
detail. The present relation already shows why curvature must be considered
when choosing layer thicknesses or interpreting normal extensions.

Curvature in numerical geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The formulas above involve derivatives of the normal or second derivatives
of the surface. Higher derivatives are more sensitive to representation
errors than positions. A surface may look visually smooth while its
calculated curvature oscillates because the sampling grid is too coarse, a
Fourier mode is unresolved, or derivatives are approximated inconsistently.
Curvature should therefore be evaluated with adequate spectral or mesh
resolution and checked under refinement.

The normal itself requires a regular surface parameterization. If
:math:`\mathbf{x}_u\times\mathbf{x}_v` is nearly zero, normalization magnifies
errors; differentiating that normal can magnify them again. A spike in
curvature near a point may indicate genuine sharp bending, but it may also
indicate parameter degeneracy, noisy derivatives, or a coordinate chart
problem. Diagnostics should compare the area scale, tangent conditioning,
and curvature together.

When computing the shape operator numerically, one may form :math:`g` and :math:`b`
and solve the generalized eigenvalue problem

.. math::

   b\mathbf{c}=k\,g\mathbf{c},

rather than explicitly invert :math:`g`. This is typically a better numerical
formulation when :math:`g` is ill-conditioned. The generalized eigenvalues are
the principal curvatures, and the coordinate eigenvectors :math:`\mathbf{c}`
specify principal directions. Near an umbilic point, the eigenvalues are
nearly equal and the individual principal directions can vary sharply even
though the curvature values themselves are stable; the direction basis is
not uniquely determined at exact equality.

For geometry validation, useful checks include comparing analytic or
automatic derivatives to refined finite differences, checking expected
symmetries and periodicity, testing simple shapes with known curvature, and
tracking extrema as resolution increases. A computed curvature is a
mathematical property of the represented surface, not automatically a
physical curvature measurement: errors or simplifications in the underlying
geometry data carry through to it.

Summary and bridge to Chapter 6
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Curve curvature measures tangent change per unit arc length. Surface
curvature comes from how the unit normal changes along tangent directions.
Under the convention :math:`S=-D\mathbf{n}`, the principal curvatures are the
eigenvalues of the shape operator, the mean curvature is their average, and
the Gaussian curvature is their product. Reversing the normal reverses
signed principal and mean curvature but leaves Gaussian curvature unchanged.
Curvature also controls local scaling and singularity formation in normal
offsets, while numerical curvature estimates require careful resolution and
conditioning checks.

Chapter 6 turns from local differential geometry to the representation of
stellarator surfaces by Fourier series. It explains how periodic modes encode
shapes, how derivatives act on those modes, and how truncation and sampling
affect geometric accuracy.


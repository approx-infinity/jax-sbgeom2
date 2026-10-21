Part III — Integrals, offsets, and coils
----------------------------------------

.. contents:: Integration and offsets: Chapters 9–10
   :local:
   :depth: 2

9. Surface and volume integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Integration turns a local geometric description into a global quantity.
Lengths, areas, enclosed volumes, and integrated physical fields are all
obtained by adding local contributions over curves, surfaces, or regions.
For parameterized geometry, the key step is converting a small parameter
patch into its physical length, area, or volume. The resulting Jacobian
factor must be included before numerical quadrature is applied.

This chapter derives the relevant measures, explains orientation and
symmetry-sector factors, and develops practical convergence checks. It also
separates error in the integral from error in the geometry being integrated:
a quadrature can accurately integrate the wrong or under-resolved surface.

Integrals over curves
^^^^^^^^^^^^^^^^^^^^^

Let a curve be parameterized by :math:`\mathbf{x}(t)`. A small parameter
interval :math:`dt` corresponds to physical arc length
:math:`d\ell=\|\mathbf{x}'(t)\|dt`. Therefore, integrating a scalar field
:math:`f` along the curve with respect to physical length means

.. math::

   \int_C f\,d\ell
   =\int_{t_0}^{t_1} f(\mathbf{x}(t))\,
      \|\mathbf{x}'(t)\|\,dt.

If :math:`f=1`, this integral is the curve length. If :math:`f` is a line density
with units of mass per length, the integral has units of mass. The speed
factor is essential: integrating :math:`f(\mathbf{x}(t))dt` alone generally
depends on how the curve was parameterized and is not a physical line
integral with respect to length.

An oriented line integral of a vector field :math:`\mathbf{F}` is different:

.. math::

   \int_C \mathbf{F}\cdot d\mathbf{x}
   =\int_{t_0}^{t_1}
      \mathbf{F}(\mathbf{x}(t))\cdot\mathbf{x}'(t)\,dt.

It measures the field's component along the direction of traversal. Reversing
the curve orientation changes its sign. This differs from the scalar length
integral, which is nonnegative and orientation-independent.

Surface integrals and the area Jacobian
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let a surface be parameterized by :math:`\mathbf{x}(u,v)`, with linearly
independent tangent vectors :math:`\mathbf{x}_u` and :math:`\mathbf{x}_v`. The
physical area of the small patch spanned by :math:`du,dv` is

.. math::

   dA=\|\mathbf{x}_u\times\mathbf{x}_v\|\,du\,dv
      =\sqrt{\det g}\,du\,dv,

where :math:`g` is the first fundamental form from Chapter 4. Therefore, a
scalar surface integral is

.. math::

   \int_S f\,dA
   =\int_D f(\mathbf{x}(u,v))
      \|\mathbf{x}_u\times\mathbf{x}_v\|\,du\,dv.

For :math:`f=1`, the result is surface area. If :math:`f` is a surface density
with units of quantity per area, the integral has units of that quantity.
Again, integrating over the parameter rectangle without the area scale
would generally produce a coordinate-dependent answer.

The scalar area element is unsigned. For a flux integral of a vector field,
orientation is required. Given a chosen unit normal :math:`\mathbf{n}`,

.. math::

   \int_S \mathbf{F}\cdot\mathbf{n}\,dA
   =\int_D \mathbf{F}(\mathbf{x}(u,v))\cdot
      (\mathbf{x}_u\times\mathbf{x}_v)\,du\,dv

for the orientation induced by the ordered parameters :math:`(u,v)`. Reversing
the order changes the sign. The vector area element is
:math:`(\mathbf{x}_u\times\mathbf{x}_v)du\,dv`; its norm gives unsigned area,
while its direction carries orientation.

For stellarator Fourier surfaces, the parameter domain is typically a
periodic rectangle in :math:`(\theta,\phi)`. The area integral becomes

.. math::

   \int_S f\,dA
   =\int_{\phi_0}^{\phi_1}\int_0^{2\pi}
       f(\mathbf{x}(\theta,\phi))
       \|\mathbf{x}_\theta\times\mathbf{x}_\phi\|
       \,d\theta\,d\phi.

The derivatives must be Cartesian physical tangent vectors. For a cylindrical
representation, differentiate through the conversion to Cartesian space;
:math:`R_\theta,Z_\theta,R_\phi,Z_\phi` by themselves are not the complete
three-dimensional tangent vectors because the cylindrical basis also rotates
with :math:`\phi`.

Volume from a three-coordinate map
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If a volume region is parameterized by
:math:`\mathbf{x}(s,u,v)`, then a small coordinate box maps to a physical
parallelepiped. Its signed volume element is

.. math::

   dV = \det[\mathbf{x}_s,\mathbf{x}_u,\mathbf{x}_v]
        \,ds\,du\,dv
      = \bigl(\mathbf{x}_s\cdot
        (\mathbf{x}_u\times\mathbf{x}_v)\bigr)
        \,ds\,du\,dv.

The absolute value is used for unsigned volume if the map's orientation is
not fixed. A consistent orientation is preferable because a sign change can
signal that the coordinate map folds or reverses. If the determinant
vanishes, the map locally collapses a volume direction.

For nested surfaces :math:`\mathbf{x}(s,\theta,\phi)`, the volume between
:math:`s=s_0` and :math:`s=s_1` can be integrated using

.. math::

   V=\int_{s_0}^{s_1}\int\int
      \left|\det[\mathbf{x}_s,
             \mathbf{x}_\theta,\mathbf{x}_\phi]\right|
      \,d\theta\,d\phi\,ds,

provided the parameterization covers the region appropriately and without
unintended overlap. This is a direct volume-coordinate formula. It can be
problematic near a magnetic axis because angular coordinates degenerate
there; the vanishing Jacobian may be an expected coordinate singularity.

An alternative is to compute the volume enclosed by a closed boundary surface
using a surface integral. This avoids constructing a regular radial
coordinate throughout the interior and is often convenient when only the
boundary Fourier surface is available.

The divergence theorem and oriented volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The divergence theorem states that for a sufficiently regular closed region
:math:`\Omega` with outward unit normal :math:`\mathbf{n}`,

.. math::

   \int_{\Omega}\nabla\cdot\mathbf{F}\,dV
   =\int_{\partial\Omega}\mathbf{F}\cdot\mathbf{n}\,dA.

Choose :math:`\mathbf{F}(\mathbf{x})=\mathbf{x}/3` in three dimensions. Since
:math:`\nabla\cdot\mathbf{x}=3`, its divergence is one, so

.. math::

   V=\int_{\Omega}1\,dV
    =\frac{1}{3}\int_{\partial\Omega}
       \mathbf{x}\cdot\mathbf{n}\,dA.

For a parameterized boundary, with outward orientation induced by its
parameter order, this becomes

.. math::

   V=\frac{1}{3}\int_D
       \mathbf{x}\cdot
       (\mathbf{x}_u\times\mathbf{x}_v)\,du\,dv.

The cross-product order must agree with the outward normal. If it points
inward, the computed signed volume is negative. Taking an absolute value at
the end can report a positive magnitude but may conceal an orientation error;
check the normal direction independently.

The position vector :math:`\mathbf{x}` depends on the chosen origin, while the
enclosed volume does not. For a closed surface, translating the origin
changes the integral by a term proportional to the integral of the outward
normal over the surface, which is zero. This provides a useful theoretical
consistency check: a correctly oriented, closed boundary gives the same
volume when the coordinate origin is shifted. Large origin dependence in a
numerical result can indicate an open surface, inconsistent orientation, or
quadrature error.

One may use other vector fields with divergence one, such as
:math:`(x,0,0)`, but each places more weight on a particular normal component.
The symmetric choice :math:`\mathbf{x}/3` treats coordinates evenly. For
numerical integration, different valid choices can yield different
discretization errors; agreement among them can provide an additional check.

Worked example: volume of a sphere
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a sphere of radius :math:`R` centered at the origin, the outward normal is
:math:`\mathbf{n}=\mathbf{x}/R`, and the position has constant magnitude
:math:`\|\mathbf{x}\|=R`. Thus :math:`\mathbf{x}\cdot\mathbf{n}=R` everywhere, and

.. math::

   V=\frac{1}{3}\int_S R\,dA
    =\frac{R}{3}(4\pi R^2)
    =\frac{4\pi R^3}{3}.

This checks both the formula and its units: position times area gives
length cubed. If the surface orientation is inward, the same calculation
returns :math:`-4\pi R^3/3`, indicating reversed orientation rather than
negative physical volume.

Periodic domains and symmetry sectors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Many stellarator equilibria repeat after one field period. If the integrand
and geometry have exact :math:`N_{fp}`-fold symmetry, the full-device integral
can be obtained from one field-period integral by multiplying by :math:`N_{fp}`:

.. math::

   I_{full}=N_{fp}I_{period}.

This factor is valid only when the integrated quantity is invariant under
the symmetry and the sector covers exactly one period without duplication or
omission. For a scalar area or volume integrand this is often the intended
use. For an oriented flux or a vector quantity, symmetry transformations
can rotate or reflect vector components, so simple scalar multiplication
may not apply to every component.

The angular interval for one field period is commonly
:math:`[0,2\pi/N_{fp})` in the toroidal angle when the mode phase includes the
field-period multiplier. A grid should generally exclude the repeated
endpoint. If both ends are included, the boundary is counted twice unless
quadrature weights correct for it. Half-period or other reduced sectors
require their own boundary treatment and symmetry transformation; multiplying
by the number of sectors is not sufficient if boundary contributions or
orientation are handled incorrectly.

Numerical quadrature on periodic surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An integral is rarely evaluated symbolically for a complicated surface. A
quadrature rule approximates it by a weighted sum. For a two-dimensional
periodic integrand sampled on uniform grids,

.. math::

   \int_0^{2\pi}\int_0^{2\pi/N_{fp}}
     f(\theta,\phi)\,d\phi\,d\theta
   \approx \sum_{i=0}^{N_\theta-1}
            \sum_{j=0}^{N_\phi-1}
       f(\theta_i,\phi_j)\,\Delta\theta\,\Delta\phi,

where :math:`\Delta\theta=2\pi/N_\theta` and
:math:`\Delta\phi=2\pi/(N_{fp}N_\phi)`. For periodic smooth functions, the
trapezoidal rule on an equally spaced grid is particularly effective: it
assigns equal weights and, for resolved trigonometric polynomials, integrates
their modes exactly when no unresolved aliasing occurs. For smooth analytic
periodic integrands its error often decreases rapidly with refinement.

The full geometric integrand may not be a finite trigonometric polynomial.
For example, the area density contains a square root of a sum of products of
derivatives, and the volume integrand contains products of surface positions
and derivatives. Nonlinear operations create higher frequencies, so the
grid needed to integrate the final quantity can be finer than the grid
needed merely to represent the input coordinates.

Quadrature error can be studied by refining :math:`N_\theta` and :math:`N_\phi`
independently. If both are doubled together and the integral changes, one
knows the combined grid was insufficient but not which direction caused the
error. Independent refinement helps distinguish poloidal from toroidal
under-resolution. For anisotropic geometry or unequal maximum modes, the
two directions may require different resolutions.

The project's Fourier volume calculation uses the divergence-theorem
formula. It samples a single toroidal field-period interval and a full
poloidal interval, forms the oriented vector area using the cross product
of Cartesian derivatives in the order
:math:`\mathbf{x}_\phi\times\mathbf{x}_\theta`, computes the dot product with
position, applies the periodic trapezoidal sum, divides by three, and
multiplies by :math:`N_{fp}` for the full device. This order is chosen for the
project's outward-normal convention; a different parameter orientation must
be handled consistently. Its sample counts are selected in relation to the
configured Fourier mode limits. This is an implementation choice, not a
universal guarantee of convergence; the volume should be checked by
refining resolution, especially for large or strongly shaped modes.

Error sources and a convergence study
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Several distinct errors affect an integral:

* **Representation error:** the finite Fourier series or mesh does not
  exactly match the intended geometry.
* **Interpolation error:** coefficients or positions between supplied
  surfaces are approximated.
* **Derivative error:** tangent vectors or Jacobians are inaccurate, whether
  from finite differences, automatic differentiation of an approximate map,
  or insufficient input data.
* **Quadrature error:** the integral of the represented integrand is
  approximated by a finite weighted sum.
* **Floating-point error:** finite precision affects evaluation and
  accumulation, especially for cancellation or badly scaled quantities.
* **Model or input error:** the geometry itself may not represent the
  physical device accurately.

Increasing quadrature resolution primarily reduces quadrature and sampling
error. It cannot repair a biased Fourier fit, incorrect coefficient units,
bad interpolation, or an incorrect physical model. This is why a converged
integral can still be wrong relative to the intended device.

A practical convergence study starts with a baseline grid and increases
resolution systematically. Record the integral :math:`I_N` at each level and
compare successive values, for example with the relative change

.. math::

   \epsilon_N=\frac{|I_{2N}-I_N|}{\max(|I_{2N}|,I_{scale})},

where :math:`I_{scale}` is a physically meaningful nonzero scale to avoid
division by a nearly zero result. This relative change is an indicator, not
a rigorous error bound. If the values converge monotonically and the
quadrature order is known, extrapolation may estimate the limiting value;
for periodic spectral convergence, behavior can be rapid but is not always
well described by a fixed algebraic order.

Also inspect local integrand values and geometric Jacobians. A global sum
can hide local cancellation, a small region of poor resolution, or an
orientation error. For volume from the divergence theorem, confirm outward
normals and compare against an independent volume method when feasible, such
as a three-coordinate Jacobian integral or a trusted mesh calculation. The
methods have different error sources, so agreement is informative.

What an integral does not certify
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A stable area or volume does not prove pointwise geometric accuracy. A small
local wrinkle can change shape substantially while barely affecting total
volume. Likewise, a correct total volume does not prove the surface is
non-self-intersecting or correctly oriented everywhere. Integral quantities
are useful global checks but should be paired with local checks such as
area-scale positivity, normal consistency, surface separation, and
convergence of pointwise derivatives.

For meshes, comparing a geometric integral before and after tessellation
tests one aspect of discretization. It does not establish watertightness,
topological correctness, or local element quality. Those require separate
mesh checks, discussed in Chapter 13.

Summary and bridge to Chapter 10
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Physical integrals require the correct measure: curve speed for length,
surface area scale :math:`\|\mathbf{x}_u\times\mathbf{x}_v\|` for area, and a
volume Jacobian determinant for a three-coordinate map. The divergence
theorem gives enclosed volume as one third of the oriented position-normal
surface integral. Periodic symmetry can reduce computation, but sector
factors and orientations must match the symmetry. Numerical quadrature
should be refined and checked independently in each angular direction, while
representation, interpolation, and physical-model errors remain separate.

Chapter 10 studies normal-offset surfaces. Their local area and volume
behavior depends on curvature, so the metric and integration tools from this
chapter help quantify how offset layers change size and where they may
become singular.

10. Normal offsets and tubular geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A normal offset moves each point of a surface along its normal by a specified
distance. This is a natural way to describe a nearby layer, but “move by a
distance” is only locally simple. Curvature changes the spacing and area of
the offset; sufficiently large offsets can develop singularities, and
distant parts of the surface can collide even when every local patch remains
regular. This chapter derives the local behavior, distinguishes local focal
failure from global self-intersection, and treats variable-distance layers.

We use the Chapter 5 convention throughout: the shape operator is
:math:`S=-D\mathbf{n}`, and its eigenvalues :math:`k_1,k_2` are the signed principal
curvatures for the chosen unit normal. With this convention the outward
principal curvatures of a sphere are negative. Keeping that convention
visible prevents sign mistakes in offset formulas.

The normal map
^^^^^^^^^^^^^^

Let :math:`S` be a regular oriented surface with position :math:`\mathbf{x}(u,v)`
and unit normal :math:`\mathbf{n}(u,v)`. A constant signed normal offset of
distance :math:`d` is the map

.. math::

   \mathbf{x}_d(u,v)=\mathbf{x}(u,v)+d\mathbf{n}(u,v).

Positive :math:`d` moves in the direction of the selected normal; negative
:math:`d` moves to the opposite side. If :math:`d` has units of length, the offset
position does too. A distance is a geometric length, not a flux label or
surface-array index, unless an explicit mapping converts that input into
length.

The normal map describes points reached by moving along the source surface's
normals. It does not, by definition alone, prove that each offset point has
the source point as its unique nearest point. That property holds only
within a sufficiently small neighborhood determined by curvature and the
global shape.

Deriving the offset tangent map
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Differentiate the constant-offset map in a tangent direction :math:`\mathbf{w}`:

.. math::

   D_{\mathbf{w}}\mathbf{x}_d
      =\mathbf{w}+dD_{\mathbf{w}}\mathbf{n}.

By the definition :math:`S=-D\mathbf{n}`, this becomes

.. math::

   D_{\mathbf{w}}\mathbf{x}_d=(I-dS)\mathbf{w}.

In a principal direction :math:`\mathbf{e}_i`, where
:math:`S\mathbf{e}_i=k_i\mathbf{e}_i`,

.. math::

   D_{\mathbf{e}_i}\mathbf{x}_d
      =(1-dk_i)\mathbf{e}_i.

So the local tangent length scale in that direction is multiplied by
:math:`1-dk_i`, with sign recording whether that direction has passed through a
fold or orientation reversal. The signed area scale relative to the original
oriented area is

.. math::

   J_A(d)=(1-dk_1)(1-dk_2)
         =1-2Hd+Kd^2,

where :math:`H=(k_1+k_2)/2` and :math:`K=k_1k_2`. The unsigned area factor is
:math:`|J_A(d)|` as long as the offset surface is regular. Before a factor
changes sign, it is positive and can be read directly as the local area
ratio.

This is a local differential result. It assumes a smooth source surface,
well-defined normal, and a point where the offset map remains regular. It
does not account for collisions between distant surface patches.

Focal singularities and focal distances
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The offset map loses rank in principal direction :math:`i` if

.. math::

   1-dk_i=0,
   \qquad\text{or equivalently}\qquad
   d=\frac{1}{k_i}

when :math:`k_i\ne0`. At that signed distance, neighboring source points in
that direction map together to first order. The offset develops a local
focal singularity, also called a focal point or focal set in the family of
normal lines. The magnitude :math:`1/|k_i|` is the local radius of curvature in
that principal direction.

For a particular side of the surface, only focal distances with the
corresponding sign of :math:`d` are encountered. A flat direction with :math:`k_i=0`
has no finite focal distance in that direction. The first local singularity
on a side is controlled by the smallest positive distance at which any
factor :math:`1-dk_i` vanishes there.

For an outward-oriented sphere of radius :math:`R`, the convention from Chapter
5 gives :math:`k_1=k_2=-1/R`. An outward offset has :math:`d>0`, so each scale factor
is :math:`1+d/R`, and no outward focal singularity occurs. An inward offset has
:math:`d<0`; at :math:`d=-R`, both factors vanish and the sphere collapses to its
center. The signed convention predicts the expected behavior without
ambiguity.

For an outward-oriented circular cylinder of radius :math:`R`, the principal
curvatures are :math:`-1/R` around the circumference and zero along the axis.
An outward offset increases the radius and scales area by :math:`1+d/R`. An
inward offset reaches the axis at :math:`d=-R`, where the circumferential
direction collapses, although the axial direction remains regular. This
illustrates that rank loss can occur in one tangent direction before the
whole patch collapses to a point.

Offset curvature
^^^^^^^^^^^^^^^^

As long as the constant offset is regular and the normal orientation is
continued consistently, principal directions are preserved by the offset
map, and the new principal curvatures are

.. math::

   k_i(d)=\frac{k_i}{1-dk_i}.

For the outward sphere, this gives
:math:`(-1/R)/(1+d/R)=-1/(R+d)`, the curvature of a sphere of radius
:math:`R+d` under the same outward-normal convention. As a focal factor tends
to zero, the corresponding offset curvature becomes unbounded. Large
curvature on an offset is therefore an early sign that the offset is
approaching a local singularity.

The relation also shows that curvature is not simply copied from the source
surface. It changes with offset distance, and different principal
directions change at different rates. A layer thickness that appears small
relative to the overall device size may still be large compared with a local
radius of curvature.

Local offsets versus global self-intersection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Avoiding focal singularities is necessary for local regularity, but it is
not sufficient for the offset to be globally one-to-one. Two source patches
that are far apart along the surface may be close in ordinary 3D distance.
Their normal rays can meet before either patch reaches its local focal
distance. The resulting offset has a self-intersection or two sheets that
coincide, even though each sheet is locally smooth.

Imagine a surface with a narrow gap between two nearby folds. Moving each
fold toward the gap can close it. The curvature on each fold may be modest,
so the local factors remain nonzero, yet the gap closes because of the
global separation. A similar issue can occur around concave regions, narrow
necks, or neighboring parts of a strongly shaped torus.

The **reach** of a surface is, informally, the largest distance around the
surface within which every nearby point has a unique nearest point on the
surface. Curvature limits the reach locally through focal distances; global
near-collisions limit it through the proximity of distinct surface regions.
The precise reach is a global geometric property and can be smaller than the
minimum radius of curvature. Thus checking principal curvatures alone cannot
certify a safe offset thickness.

For engineering layers, useful global checks include measuring minimum
separation between non-neighboring patches, detecting triangle or surface
intersections, and evaluating nearest-point ambiguity. A dense sampled
check can still miss a small intersection between samples, so resolution and
geometric robustness matter. Topological and mesh-level checks are discussed
in Chapter 13.

Variable-distance offsets
^^^^^^^^^^^^^^^^^^^^^^^^^^

In applications, the offset distance may vary over the source surface. Let
:math:`d=d(u,v)`, and define

.. math::

   \mathbf{y}(u,v)=\mathbf{x}(u,v)+d(u,v)\mathbf{n}(u,v).

Differentiating with respect to a coordinate :math:`u^i` gives

.. math::

   \mathbf{y}_{u^i}
      =(I-dS)\mathbf{x}_{u^i}
       + d_{u^i}\mathbf{n}.

The first term is the constant-offset tangent transformation. The second
term points in the normal direction and arises because neighboring source
points move by different distances. As a result, variable-distance offset
coordinate curves are not generally tangent to the constant-distance
parallel surface. Their area element must be calculated from the full cross
product :math:`\mathbf{y}_u\times\mathbf{y}_v`; the constant-distance factor
:math:`(1-dk_1)(1-dk_2)` alone is no longer sufficient.

If the distance field changes rapidly, the normal-gradient terms can tilt
the layer and create steep transitions or local folds. Even if
:math:`d` stays below all local curvature radii, a sharp angular variation
in :math:`d(u,v)`
can make the map poorly conditioned or non-injective. Smoothness and
resolution of the distance field are therefore as important as its maximum
magnitude.

The term “thickness” also has multiple geometric meanings. A value may be
measured along the source normal, along a fixed coordinate direction, as a
radial distance from an axis, or as a shortest distance to a target surface.
These are generally different. The construction must specify which distance
is intended before a thickness matrix can be interpreted physically.

Volume of a constant-offset layer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a regular constant normal offset, the area factor at signed distance
:math:`t` is :math:`1-2Ht+Kt^2`. A thin layer of thickness :math:`dt` therefore has
volume :math:`(1-2Ht+Kt^2)dA\,dt` in the normal-coordinate map. Integrating
from the source surface to constant distance :math:`d`, before any focal or
global collision occurs, gives

.. math::

   V_{layer}
      =\int_S\int_0^d (1-2Ht+Kt^2)\,dt\,dA
      =\int_S\left(d-Hd^2+\frac{K d^3}{3}\right)dA.

For signed inward offsets, the integral is interpreted with its signed
orientation and must remain within the regular region. For a physical shell
on a chosen side, use the corresponding positive volume and verify that the
normal coordinate map does not overlap itself.

For a sphere of radius :math:`R`, with outward normal and constant outward
thickness :math:`d`, the result is

.. math::

   V_{layer}=4\pi R^2d+4\pi Rd^2+\frac{4\pi}{3}d^3,

which equals the volume of the sphere of radius :math:`R+d` minus that of the
original sphere. This is a useful check on the signs and factors in the
formula. For variable distance, curvature and distance vary over the
surface and the simple integrated expression must be replaced by the full
Jacobian of the variable-offset map.

How offsets relate to layer coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The normal map can be considered a three-dimensional coordinate map

.. math::

   \mathbf{F}(u,v,d)=\mathbf{x}(u,v)+d\mathbf{n}(u,v).

Its local volume Jacobian factors into the source area scale and the two
principal stretch factors:

.. math::

   dV=(1-dk_1)(1-dk_2)\,dA\,dd,

with sign determined by orientation. This creates a natural coordinate
through a constant-normal layer. But it is a valid coordinate system only
while the Jacobian stays nonzero and the map remains one-to-one. After a
focal singularity or global collision, the same :math:`(u,v,d)` can describe
folded or multiply covered volume.

This distinction matters when meshing blanket layers. A family of surfaces
generated by constant increments in :math:`d` has predictable local spacing
along normals, but physical cell volumes vary with curvature. Uniform steps
in :math:`d` do not create equal-volume cells or uniform Cartesian cell sizes.
If the layers are generated by another rule, such as maintaining fixed
toroidal angle or fitting a Fourier family, the normal-coordinate Jacobian
may not describe their actual spacing.

Project extension methods and their meanings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The project offers several ways to represent geometry beyond the LCFS. They
should not be treated as interchangeable:

* **Full normal extension:** move the LCFS point along its three-dimensional
  unit normal. This is the direct normal map and generally changes the
  Cartesian toroidal angle of the point.
* **Normal extension constrained to preserve the toroidal coordinate:**
  adjust the source toroidal angle so the output has the requested
  :math:`\phi`, while moving along the normal. This requires solving for a
  corresponding source location and is numerically more involved.
* **Projected normal in the poloidal plane:** use a normal projected into
  the :math:`R`-:math:`Z` plane to preserve the toroidal-coordinate convention.
  Because the projected direction is not generally the full surface normal,
  its parameter is not necessarily the true shortest distance to the LCFS.
* **Fourier extension:** represent additional surfaces with Fourier
  coefficients. These surfaces may be fitted or specified independently;
  they are not automatically exact constant-normal offsets.

The documentation for the extension method and its coordinate constraints
must be consulted when interpreting a value beyond :math:`s=1`. In the direct
normal-extension formula, the increment :math:`s-1` is used as the displacement
multiplier in the selected length convention. If the input :math:`s` elsewhere
means normalized flux or row index, do not assume that interpretation
automatically makes :math:`s-1` a physical length; verify the method's scaling.

The geometric theory in this chapter applies directly to a true normal map.
For constrained, projected, or fitted extensions, compute their actual
derivatives and Jacobians rather than applying constant-normal formulas
without checking the construction. In particular, preserving a coordinate
such as :math:`\phi` can change which source points correspond and how local
area expands.

Worked assessment of a proposed layer thickness
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a surface is to be extended outward by a nominal constant thickness
:math:`d>0`. A careful assessment proceeds in stages:

#. Confirm the unit normal points outward and identify the exact offset
   definition (full normal, projected normal, constrained normal, or fit).
#. Compute or estimate the signed principal curvatures under the same normal
   convention. Evaluate :math:`1-dk_i` over the surface to detect local focal
   approach; include uncertainty and discretization error in that check.
#. Check global separation between distinct surface regions and test for
   offset intersections, since curvature alone cannot catch collisions.
#. Evaluate the resulting offset map's tangent cross products, Jacobian, and
   orientation on a refined grid.
#. Build a trial mesh and inspect cell volumes and quality; a regular
   continuous surface can still be poorly represented by a coarse mesh.
#. Refine the geometry and distance-field resolution and repeat the checks.

If any local factor approaches zero, the normal map is close to losing rank.
If factors remain comfortably away from zero but two distinct patches
approach each other, the layer is limited by global geometry instead. If
both checks are clear yet mesh cells invert, the discretization or meshing
correspondence may be the problem. Separating these failure modes guides the
appropriate remedy.

Summary and bridge to Chapter 11
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A constant normal offset has tangent map :math:`I-dS`, so its principal length
scales are :math:`1-dk_i`, its area scale is :math:`(1-dk_1)(1-dk_2)`, and its
principal curvatures become :math:`k_i/(1-dk_i)`. A vanishing factor signals a
local focal singularity. Offsets can also self-intersect globally before
that limit, so safe thickness depends on both curvature and separation.
Variable distance adds normal-gradient terms and requires a fresh Jacobian
calculation. Project extension methods preserve different geometric
constraints, so the direct normal-offset formulas apply only when the
construction is actually a normal map.

Chapter 11 turns to curves and finite-size coils. It uses related ideas—
moving frames, swept maps, local Jacobians, and global self-intersection—
but transports cross-sections along a curve rather than offsetting a surface
along its normal.


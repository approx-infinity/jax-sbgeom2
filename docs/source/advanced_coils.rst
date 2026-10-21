11. Coil curves, frames, and swept geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Coils and magnetic fields: Chapters 11–12
   :local:
   :depth: 2

A filamentary coil is a curve. A finite-size coil requires more information:
at every point along the centerline, we must define two directions across
the conductor. Together with the tangent direction, these vectors form a
moving frame. Sweeping a cross-section along that frame produces a surface
and, when a cross-section has nonzero area, a volume. This chapter develops
the geometry of that construction and explains why frame choice, sampling,
and closure matter.

Curve parameters and physical arc length
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let the coil centerline be a regular closed curve :math:`\mathbf{x}(t)`. Its
speed with respect to parameter :math:`t` is :math:`v(t)=\|\mathbf{x}'(t)\|`, and
its arc length from the start is

.. math::

   \ell(t)=\int_{t_0}^{t}v(\tau)\,d\tau,
   \qquad L=\ell(t_1).

An arbitrary parameter may advance quickly in one region and slowly in
another. Equal parameter steps then do not correspond to equal physical
distances. Arc length :math:`\ell` removes this speed variation: the unit
tangent is :math:`\mathbf{T}=d\mathbf{x}/d\ell`, with
:math:`\|\mathbf{T}\|=1`.

Coil APIs often use a normalized parameter

.. math::

   s=\frac{\ell}{L},\qquad 0\le s<1.

Equal steps in :math:`s` correspond to equal fractions of total coil length,
and the curve closes periodically at :math:`s=0` and :math:`s=1`. The derivative
with respect to this normalized parameter is not a unit tangent:

.. math::

   \frac{d\mathbf{x}}{ds}=L\mathbf{T},
   \qquad
   \left\|\frac{d\mathbf{x}}{ds}\right\|=L.

This distinction matters when interpreting derivatives or integrating along
the coil. A line integral with respect to arc length uses :math:`d\ell=L,ds`,
not simply :math:`ds`, unless the total length factor is included elsewhere.

The tangent direction alone is not enough for finite-size geometry. A
cross-section lies in the plane perpendicular to :math:`\mathbf{T}`, and this
plane has infinitely many possible orientations around the tangent axis.
Choosing one orientation consistently along the full curve is the frame
problem.

Moving orthonormal frames
^^^^^^^^^^^^^^^^^^^^^^^^^

A moving orthonormal frame along the curve consists of three mutually
perpendicular unit vectors :math:`(\mathbf{T},\mathbf{e}_1,\mathbf{e}_2)`,
where :math:`\mathbf{T}` is tangent and :math:`\mathbf{e}_1,\mathbf{e}_2` span
the normal plane. The frame must satisfy

.. math::

   \mathbf{T}\cdot\mathbf{e}_1=0,\quad
   \mathbf{T}\cdot\mathbf{e}_2=0,\quad
   \mathbf{e}_1\cdot\mathbf{e}_2=0,
   \qquad \|\mathbf{T}\|=\|\mathbf{e}_1\|=\|\mathbf{e}_2\|=1.

There is no unique frame determined by the centerline alone. If
:math:`(\mathbf{e}_1,\mathbf{e}_2)` is one valid pair, rotating it by any
angle :math:`\psi(s)` in its plane gives another valid pair:

.. math::

   \widetilde{\mathbf{e}}_1
       =\cos\psi\,\mathbf{e}_1+\sin\psi\,\mathbf{e}_2,
   \qquad
   \widetilde{\mathbf{e}}_2
       =-\sin\psi\,\mathbf{e}_1+\cos\psi\,\mathbf{e}_2.

This freedom is called **twist** about the centerline. For a circular
cross-section, rotating the frame does not change the ideal swept shape. For
a rectangular, elliptical, or otherwise oriented cross-section, it changes
the physical orientation of the conductor and can alter its clearance from
nearby objects.

Frenet–Serret frames
^^^^^^^^^^^^^^^^^^^

At points where curve curvature :math:`\kappa>0`, the Frenet frame chooses
:math:`\mathbf{e}_1=\mathbf{N}`, the principal normal, and
:math:`\mathbf{e}_2=\mathbf{B}=\mathbf{T}\times\mathbf{N}`, the binormal.
With arc length as parameter its equations are

.. math::

   \mathbf{T}'=\kappa\mathbf{N},\qquad
   \mathbf{N}'=-\kappa\mathbf{T}+\tau\mathbf{B},\qquad
   \mathbf{B}'=-\tau\mathbf{N},

where primes denote arc-length derivatives and :math:`\tau` is torsion. This
frame follows the curve's instantaneous bending plane. It is mathematically
natural when curvature is nonzero and the curve is sufficiently smooth.

Its weakness is that it becomes undefined where :math:`\kappa=0`. Near a
straight segment, the normal direction can swing rapidly in response to a
small perturbation. At an inflection point, it may flip. A coil can be
perfectly smooth while its Frenet frame is unstable or undefined, so using
that frame to orient a finite conductor may introduce unwanted twists or
discontinuities.

Frenet frames are useful when the bending direction itself is meaningful,
but should not be selected automatically just because a curve is smooth.
The relevant question is whether the intended cross-section should follow
the instantaneous curvature normal.

Rotation-minimizing frames and Bishop frames
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **rotation-minimizing frame (RMF)** chooses how the normal-plane basis
changes so that it undergoes no instantaneous rotation about the tangent
that is unnecessary to follow the changing tangent. In a continuous Bishop
frame, the derivatives can be written

.. math::

   \mathbf{T}'=\kappa_1\mathbf{e}_1+\kappa_2\mathbf{e}_2,
   \qquad
   \mathbf{e}_1'=-\kappa_1\mathbf{T},
   \qquad
   \mathbf{e}_2'=-\kappa_2\mathbf{T}.

There is no extra :math:`\mathbf{e}_2` component in :math:`\mathbf{e}_1'` or
:math:`\mathbf{e}_1` component in :math:`\mathbf{e}_2'`; such components would
represent spin about the tangent. RMFs can remain well behaved through
zero-curvature points because they do not define a normal by normalizing
:math:`\mathbf{T}'`.

“Rotation-minimizing” does not mean that the frame never rotates. As the
tangent changes direction, the normal plane itself must turn. The frame
tracks that change while avoiding additional twist. It also depends on the
initial normal direction: different initial choices produce frames rotated
by a constant angle about the tangent.

Discrete algorithms transport the frame from one sampled tangent to the
next, often using one or more minimal rotations. Their accuracy depends on
the sample spacing and the change in tangent between samples. Abrupt tangent
changes, coarse sampling, or nearly antiparallel successive tangents can
make transport ambiguous or unstable. Interpolating stored frame vectors
also requires renormalization and re-orthogonalization if linear
interpolation has moved them off the unit circle in the normal plane.

Closure, holonomy, and twist correction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a closed centerline, position and tangent return to their starting
values after one circuit. A transported normal-plane frame need not return
with the same orientation. After one loop it may be rotated by an angle
:math:`\Delta\psi` around the tangent. This accumulated rotation is a form of
**holonomy**. It is a geometric effect of transporting directions around a
closed path, not necessarily a numerical bug.

If the cross-section must close smoothly, this residual rotation must be
handled. One can distribute a compensating twist around the loop, place a
correction in a selected region, or choose a frame with an appropriate
closure condition. These choices are not identical: distributing the
correction smoothly avoids a sharp seam but changes local orientation
slightly; concentrating it preserves the transported frame elsewhere but
can create a visible or physical twist near the seam.

For a circular cross-section, frame mismatch may not change the ideal tube
surface, though it still affects meshing correspondence. For a rectangular
conductor, mismatch can make the cross-section fail to connect consistently
or rotate abruptly at closure. Closure should therefore be checked on both
the frame and the swept boundary, not inferred from the centerline alone.

The project's RMF implementation computes frames at uniform normalized
arc-length samples and transports a radial vector discretely. It then
applies a periodic correction to align the endpoint frame with the initial
orientation. This is a numerical construction whose quality depends on the
sample count and curve smoothness. Refining the RMF samples and measuring
the residual frame mismatch are sensible checks, especially for sharply
bending coils.

Alternative frame choices in practice
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The frame choice encodes a design decision. Several common choices are:

* **Frenet frame:** follows the curvature normal; can be unstable at low or
  zero curvature.
* **Rotation-minimizing frame:** limits additional twist; needs an initial
  direction and a closure treatment for a loop.
* **Centroid or radial frame:** projects a vector from a chosen coil center
  toward the current point into the normal plane. This can align a coil's
  cross-section with a natural radial direction, but can fail when the
  projected vector is very small or the chosen center is not meaningful.
* **User-supplied frame:** allows a design-specific orientation but must be
  checked for unit length, perpendicularity to the tangent, continuity, and
  periodic closure.

The project provides Frenet, rotation-minimizing, centroid-based, and
precomputed radial-vector frame methods. For the centroid frame, a
center-to-point vector is projected onto the plane normal to the tangent and
normalized. If that projected vector approaches zero, normalization becomes
ill-conditioned. For discrete coils, tangents can jump at vertices; the
implementation interpolates radial vectors to obtain a smoother frame, but
the result remains dependent on point spacing and interpolation.

Sweeping a cross-section
^^^^^^^^^^^^^^^^^^^^^^^^

Given a centerline :math:`\mathbf{x}(s)` and an orthonormal frame
:math:`(\mathbf{T},\mathbf{e}_1,\mathbf{e}_2)`, a planar cross-section with
coordinates :math:`(a,b)` can be swept along the curve by

.. math::

   \mathbf{y}(s,a,b)
      =\mathbf{x}(s)+a\mathbf{e}_1(s)+b\mathbf{e}_2(s).

For a circular conductor of radius :math:`r`, use
:math:`a=r\cos\alpha`, :math:`b=r\sin\alpha`. For a rectangular conductor,
:math:`(a,b)` ranges over a rectangle. The centerline is the special case
:math:`a=b=0`.

The sweep depends on both the cross-section and its orientation. Even if the
centerline is fixed, changing frame twist changes a noncircular section's
placement. A finite-size geometry model should therefore document the frame
method, initial orientation, closure rule, cross-section dimensions, and
whether dimensions refer to half-widths or full widths.

The project constructs rectangular finite-size cross-sections from two
perpendicular frame directions. At a sampled centerline point, its four
corners are formed by adding and subtracting the two direction vectors
scaled by the supplied radial and second-direction widths. Thus the values
act as center-to-edge extents in that construction. A collection of those
cross-sections is connected to form the coil surface mesh.

Local regularity of the sweep
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To see when a swept volume locally folds, use arc length :math:`\ell` and a
rotation-minimizing frame. Write the tangent's components of curvature as
:math:`\kappa_1,\kappa_2`, so

.. math::

   \mathbf{e}_1'=-\kappa_1\mathbf{T},
   \qquad \mathbf{e}_2'=-\kappa_2\mathbf{T}.

For the sweep
:math:`\mathbf{y}(\ell,a,b)=\mathbf{x}+a\mathbf{e}_1+b\mathbf{e}_2`,

.. math::

   \mathbf{y}_\ell
      =(1-a\kappa_1-b\kappa_2)\mathbf{T},
   \qquad \mathbf{y}_a=\mathbf{e}_1,
   \qquad \mathbf{y}_b=\mathbf{e}_2.

The local volume Jacobian, up to orientation, is therefore

.. math::

   J=1-a\kappa_1-b\kappa_2.

When :math:`J=0`, the sweep loses rank in the longitudinal direction: nearby
cross-sections touch or fold locally. A useful rough condition for a
circular cross-section of radius :math:`r` is :math:`r\kappa<1`, where
:math:`\kappa=\sqrt{\kappa_1^2+\kappa_2^2}` is centerline curvature. This
ensures the tube radius is smaller than the local curvature radius at that
point. For a rectangle with half-widths :math:`w_1,w_2`, the maximum directional
curvature displacement must remain below one, approximately
:math:`w_1|\kappa_1|+w_2|\kappa_2|<1` in this frame.

These are local conditions. A tube can satisfy them everywhere and still
intersect itself where non-neighboring parts of the centerline approach
closely. Global clearance depends on both local curvature and distances
between distinct portions of the curve. A safe coil thickness is limited by
the smaller of those local and global geometric scales.

Twisting frames and the sweep Jacobian
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a general orthonormal frame, its derivatives can include a twist rate
:math:`\omega`:

.. math::

   \mathbf{e}_1'=-\kappa_1\mathbf{T}+\omega\mathbf{e}_2,
   \qquad
   \mathbf{e}_2'=-\kappa_2\mathbf{T}-\omega\mathbf{e}_1.

Then the sweep derivative includes cross-section-plane components:

.. math::

   \mathbf{y}_\ell
   =(1-a\kappa_1-b\kappa_2)\mathbf{T}
     -b\omega\mathbf{e}_1+a\omega\mathbf{e}_2.

The determinant with columns :math:`(\mathbf{y}_\ell,\mathbf{y}_a,\mathbf{y}_b)`
still has magnitude :math:`|1-a\kappa_1-b\kappa_2|`, because the added twist
terms lie within the cross-section plane and do not contribute to the
component along its normal. However, twist changes the actual surface
orientation and can make a rectangular coil collide with nearby components.
The local Jacobian alone therefore does not assess physical clearance.

Discrete and Fourier centerlines
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Fourier centerline represents each Cartesian component by a periodic
trigonometric polynomial. Its position and derivatives can be evaluated
smoothly and analytically for the finite series. However, omitted high modes
still affect the true curve, and derivative errors grow with mode number as
explained in Chapter 6. A Fourier coil is smooth as a mathematical curve but
may still have high curvature, near-self-intersections, or a frame that is
poorly conditioned for a chosen method.

A discrete centerline stores vertices or samples. Tangents may be computed
from neighboring points, which can be piecewise constant or discontinuous
at vertices. Interpolation can smooth the curve and its frame but introduces
approximation choices. Equal-arclength resampling makes point density more
uniform along the represented curve, but it does not remove geometric
corners or recover information absent from the original samples.

The coil's parameterization and the frame's sampling are separate
resolutions. A well-resolved centerline can be paired with an under-resolved
frame, or vice versa. Finite-size meshing also has longitudinal and
cross-section resolution. Each should be refined independently when checking
surface smoothness, volume, clearance, or field integrals.

Worked example: a circular coil
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider a circular centerline of radius :math:`R` in the :math:`xy`-plane:

.. math::

   \mathbf{x}(\theta)=(R\cos\theta,R\sin\theta,0),
   \qquad 0\le\theta<2\pi.

Its length is :math:`2\pi R`, and its curvature is :math:`1/R`. The Frenet normal
points toward the circle's center. A rotation-minimizing frame for this
planar circle can be chosen with a radial in-plane direction and a constant
out-of-plane direction; depending on initial choice and sign convention,
this coincides with the Frenet frame up to an in-plane orientation choice.

For a circular tube of cross-section radius :math:`r<R`, sweeping the disk
around the circle produces a regular ring torus. The local factor in the
inner radial direction is :math:`1-r/R>0`; at :math:`r=R`, the inner side collapses
onto the axis and the tube map becomes singular. For :math:`r>R`, the sweep
folds locally. This simple example shows why conductor thickness must be
compared with local bend radius, not only with coil diameter.

If instead the cross-section is a rectangle, rotating the frame around the
circle rotates the rectangle. The centerline is unchanged, but its swept
surface and clearances relative to neighboring coils can change. Frame
orientation is therefore part of the finite-size coil geometry, not merely
an implementation detail.

Worked frame-selection example: a loop with an inflection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose the centerline is smooth and periodic but includes a nearly straight
arc. In a Frenet frame, the principal normal is

.. math::

   \mathbf{N}=\frac{d\mathbf{T}/d\ell}
   {\lVert d\mathbf{T}/d\ell\rVert}.

When curvature approaches zero, the denominator approaches zero, so a small
change in sampled tangent can produce a large change in the computed normal.
That can rotate a rectangular cross-section abruptly even though the
centerline itself barely changes. A rotation-minimizing frame instead
transports the previous normal direction by the smallest rotation that maps
the old tangent to the new tangent, followed by re-orthogonalization. For
discrete unit tangents :math:`\mathbf{T}_i,\mathbf{T}_{i+1}`, the rotation axis
is proportional to their cross product and the rotation angle is
:math:`\operatorname{atan2}(\lVert\mathbf{T}_i\times\mathbf{T}_{i+1}\rVert, \mathbf{T}_i\cdot\mathbf{T}_{i+1})`. Nearly antiparallel tangents require
a special policy because the rotation axis is then not uniquely determined.

For a closed loop, transporting a frame once around may return it with a
residual twist. A closure correction distributes the mismatch around the
loop; applying all correction at one sample creates a visible seam. For a
rectangular coil, compare frame vectors and cross-section corners across the
periodic seam, not only centerline positions. This example illustrates the
choice: use Frenet frames when curvature-following orientation is physically
intended and curvature remains controlled; use an RMF when minimizing
unwanted twist is the design goal, with an explicit initial frame and loop
closure convention.

Validation of finite-size coils
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before trusting a finite-size coil surface, check:

* the centerline closes in position and tangent;
* frame vectors remain finite, unit length, and perpendicular to the tangent
  and to each other;
* the frame is periodic at the seam, with any correction distributed as
  intended;
* cross-section widths and frame orientation match the design convention;
* the local sweep Jacobian stays away from zero;
* non-neighboring coil segments and neighboring coils retain required
  clearance;
* mesh refinement does not change the surface or its minimum clearance
  materially.

Frame checks should be performed on the underlying vectors before relying
on a rendered mesh. A mesh can look visually continuous while hiding a
frame flip or a thin inverted region. Conversely, a frame may be smooth but
the swept coil can still collide globally.

Summary and bridge to Chapter 12
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A finite-size coil is a centerline plus a moving cross-section frame. Arc
length provides a parameter tied to physical distance; Frenet frames follow
curvature but fail at zero curvature, while rotation-minimizing frames avoid
unnecessary twist and require a closure treatment on loops. Sweeping a
cross-section creates a map whose local Jacobian depends on centerline
curvature, while global collisions depend on distances between distinct
curve portions. The project supports multiple centerline and frame choices,
so frame construction and cross-section conventions are part of the model.

Chapter 12 turns to the magnetic field generated by a coil. It uses the
centerline and its tangent in the Biot–Savart integral, then discusses how
discrete and finite-size coil representations affect field evaluation.

12. Magnetostatics and the Biot–Savart integral
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Biot–Savart law maps a current-carrying wire into a magnetic field in
space. It combines the wire's geometry, current direction, and distance to
each observation point. This chapter derives the line-current formula,
explains its vector direction and parameterization invariance, and follows
the continuous integral into a discrete segment calculation. It also
examines the model's singular behavior near the wire and why a filament
approximation is not the same as a conductor with finite cross-section.

Magnetostatic setting and assumptions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Biot–Savart law is used in magnetostatics: the current is steady, and
the field is treated as time-independent. For a thin wire carrying current
:math:`I`, the source is idealized as a one-dimensional curve. In vacuum, the
magnetic field contribution from a small oriented current element is
proportional to the element's direction and inversely proportional to the
square of its distance in the field's magnitude. In vector form, the
standard filament law is

.. math::

   d\mathbf{B}(\mathbf{r})
      =\frac{\mu_0 I}{4\pi}
       \frac{d\boldsymbol{\ell}'\times
             (\mathbf{r}-\mathbf{x}')}
            {\|\mathbf{r}-\mathbf{x}'\|^3}.

Here :math:`\mathbf{x}'` is the source location on the wire,
:math:`d\boldsymbol{\ell}'` points in the direction of conventional current,
:math:`\mathbf{r}` is the observation point, and
:math:`\mu_0=4\pi\times10^{-7}` henries per meter in SI. The prime marks a
source variable, not a derivative. The denominator is the cube of distance
because the cross product's magnitude contains one factor of perpendicular
distance; the resulting field magnitude from a short element decays as
inverse distance squared.

This model assumes a prescribed current and does not solve for it. It also
does not include magnetic materials, induced currents, time-varying fields,
or the redistribution of current across a conductor's cross-section. Those
effects require additional physical models. The law is a source-to-field
calculation under stated assumptions, not a complete electromagnetic device
simulation.

The field of a filamentary coil
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a curve :math:`C` carrying constant current :math:`I`, integrate the element
contributions along the entire wire:

.. math::

   \mathbf{B}(\mathbf{r})
      =\frac{\mu_0 I}{4\pi}
       \int_C
       \frac{d\boldsymbol{\ell}'\times
             (\mathbf{r}-\mathbf{x}')}
            {\|\mathbf{r}-\mathbf{x}'\|^3}.

If the curve is parameterized by :math:`\mathbf{x}(t)`, then
:math:`d\boldsymbol{\ell}'=\mathbf{x}'(t)dt`, giving

.. math::

   \mathbf{B}(\mathbf{r})
      =\frac{\mu_0 I}{4\pi}
       \int_{t_0}^{t_1}
       \frac{\mathbf{x}'(t)\times
             (\mathbf{r}-\mathbf{x}(t))}
            {\|\mathbf{r}-\mathbf{x}(t)\|^3}\,dt.

For a closed coil, the start and end points coincide, but the curve has a
chosen traversal direction. That direction defines the sign of current
orientation. A coil's geometric centerline alone does not specify whether
current flows one way or the other.

The cross product controls the field direction. Its right-hand rule says
that each contribution is perpendicular to both the current element and the
source-to-observation vector. Reversing either the current sign or the curve
orientation reverses the magnetic field. For multiple coils, fields add by
superposition when the medium is linear and the currents are prescribed:

.. math::

   \mathbf{B}_{total}(\mathbf{r})
       =\sum_{k=1}^{N_c}\mathbf{B}_k(\mathbf{r}).

Currents can be positive or negative relative to each coil's parameter
orientation. If a coil parameterization is reversed, the current sign must
also be adjusted to preserve the same physical current direction.

Parameterization invariance
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The integral describes the physical wire, not the speed of a chosen
parameter. Let :math:`t=\phi(q)` be a smooth, one-to-one reparameterization.
Then

.. math::

   \frac{d\mathbf{x}}{dq}
      =\frac{d\mathbf{x}}{dt}\frac{dt}{dq},
   \qquad dt=\frac{dt}{dq}\,dq.

The product :math:`\mathbf{x}'(t)dt` becomes
:math:`(d\mathbf{x}/dq)dq`, so the physical line element and the integral are
unchanged if traversal orientation is preserved. If the parameter change
reverses orientation, the line element changes sign and so does the field
unless the current sign is reversed at the same time. This invariance is a
useful diagnostic: sampling uniformly in a poor parameter may reduce
numerical accuracy, but it should not alter the exact continuous field.

Units provide another check. In SI, current has units of amperes, line
element and source distance have meters, and :math:`\mu_0` has tesla-meters per
ampere. The integral therefore has units of tesla. A result with a different
unit scale often indicates that coordinate lengths and current units were
mixed or that the constant was applied incorrectly.

Worked check: an infinitely long straight wire
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For an ideal straight wire carrying current :math:`I`, symmetry implies that
the magnetic field circles the wire and has constant magnitude on a circle
of perpendicular radius :math:`\rho`. Integrating Biot–Savart along the full
infinite line gives

.. math::

   B(\rho)=\frac{\mu_0 I}{2\pi\rho}.

This exact result is useful for testing numerical implementations using a
long finite approximation to a straight wire at observation points far from
its ends. The field points according to the right-hand rule. It also shows
that the field magnitude diverges like :math:`1/\rho` as the observation point
approaches an ideal filament. A physical wire does not have this singular
current distribution at its center.

From a continuous curve to line segments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The curve integral usually has no simple closed form for a complicated
coil, so it is approximated by a sum. Sample the centerline at points
:math:`\mathbf{x}_i`, and define segment vectors

.. math::

   \Delta\boldsymbol{\ell}_i
       =\mathbf{x}_{i+1}-\mathbf{x}_i,
   \qquad \mathbf{x}_{N}=\mathbf{x}_0

for a closed polygonal coil. A simple line-element approximation is

.. math::

   \mathbf{B}(\mathbf{r})\approx
      \frac{\mu_0}{4\pi}\sum_{i=0}^{N-1}
      I_i\,
      \frac{\Delta\boldsymbol{\ell}_i\times
             (\mathbf{r}-\mathbf{x}_i)}
           {\|\mathbf{r}-\mathbf{x}_i\|^3}.

Here :math:`\mathbf{x}_i` is the chosen representative source point for the
segment, such as its start or midpoint, and :math:`I_i` is the segment current.
The exact discrete formula depends on this source-point convention and on
whether a segment is treated as a point element or integrated analytically
as a finite straight segment. Segment length alone does not specify the
quadrature rule.

The project's current evaluator (in a module marked experimental) accepts
arrays of segment currents, segment positions, segment displacement vectors,
and query points. For each segment
it computes

.. math::

   \mathbf{B}_i=\frac{\mu_0 I_i}{4\pi}
      \frac{\Delta\boldsymbol{\ell}_i\times
       (\mathbf{r}-\mathbf{x}_i)}
       {\|\mathbf{r}-\mathbf{x}_i\|^3},
   \qquad \mathbf{B}=\sum_i\mathbf{B}_i.

It evaluates the contribution at the supplied segment position, rather than
integrating the exact field of the finite straight segment. Coil sample
arrays can be converted into these positions and displacements by pairing
each sample with the next one, wrapping the final sample to the first for a
closed coil. The result is a discrete approximation to a filament field.

Worked derivation: exact field of one straight segment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The point-element approximation assigns a representative point to a segment
and evaluates the kernel there. For a straight segment, the integral can
instead be evaluated analytically. Let its endpoints be :math:`\mathbf{x}_1`
and :math:`\mathbf{x}_2`, and let the query point be :math:`\mathbf{r}`. Define

.. math::

   \mathbf{R}_1=\mathbf{r}-\mathbf{x}_1,\qquad
   \mathbf{R}_2=\mathbf{r}-\mathbf{x}_2,\qquad
   R_i=\lVert\mathbf{R}_i\rVert.

For a straight segment carrying current :math:`I` from endpoint 1 to endpoint
2, and a query not on its supporting line, the exact segment contribution
is

.. math::

   \mathbf{B}_{seg}(\mathbf{r})=
   \frac{\mu_0 I}{4\pi}
   \frac{\mathbf{R}_1\times\mathbf{R}_2}
        {R_1R_2+\mathbf{R}_1\cdot\mathbf{R}_2}
   \left(\frac{1}{R_1}+\frac{1}{R_2}\right).

The cross product fixes direction by the right-hand rule. The scalar factor
encodes the endpoint angles and inverse distance to the wire. The formula
has units of tesla: the cross-product ratio is dimensionless and the final
parenthesis has units of inverse length, which combine with
:math:`\mu_0 I`. Reversing the endpoints swaps :math:`\mathbf{R}_1` and
:math:`\mathbf{R}_2`, reversing the field sign as expected.

For a query on the segment, the field is singular under the filament model.
For a point on the extension of the segment but outside it, the cross product
is zero and the ideal segment's contribution is zero; numerical evaluation
of the displayed expression can nevertheless suffer cancellation. Near
collinearity, use a numerically stable implementation and an explicit
near-source policy. Summing exact straight-segment fields removes the
representative-point quadrature error for each polygon edge, but it does not
remove error from approximating a curved coil by a polygon. Increase the
number of edges and compare against an independent smooth-curve or analytic
case to assess that remaining error.

Quadrature error and convergence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The discrete sum approximates an integral whose integrand varies along the
coil. Far from the source, the kernel usually changes smoothly from one
segment to the next, and a moderate number of well-spaced samples may be
adequate. Near the wire, the denominator changes rapidly and the field
direction can vary quickly; the same segment spacing can produce much
larger errors.

Important error sources include:

* **Centerline representation:** a discrete or truncated Fourier coil may
  differ from the intended physical path.
* **Quadrature resolution:** too few segments fail to resolve variation in
  the Biot–Savart kernel.
* **Segment convention:** start-point, midpoint, or exact segment formulas
  have different errors for a fixed polygonal geometry.
* **Nonuniform samples:** long segments in highly curved or field-sensitive
  regions can dominate error.
* **Floating-point accumulation:** many vector contributions can have large
  components that partly cancel in the total field.

A reliable calculation compares results under systematic coil refinement.
Increase the number of samples while preserving the same represented curve,
and compare field values at common query points. Refine locally where the
curve bends sharply or approaches the queries. If the source is represented
by a Fourier series, distinguish increasing the quadrature sample count
from increasing the Fourier mode limit: the former better integrates the
current represented curve, while the latter changes the represented curve
itself.

For a closed periodic smooth integrand, uniform periodic sampling can
converge rapidly. But the field integrand's smoothness depends on distance
to the coil, and a query near the wire can defeat that rapid convergence.
There is no single sample count that is accurate for every query location.
Validation should include the closest expected coil-query distances.

Behavior near a filament
^^^^^^^^^^^^^^^^^^^^^^^^

At a point on an ideal current filament, the denominator in the line-current
law vanishes and the field is singular. A query point that is very close
also produces a large field and strong sensitivity to small changes in
position. Locally, a smooth coil resembles a straight wire, so its field
magnitude scales approximately as

.. math::

   B\sim\frac{\mu_0 I}{2\pi\rho}

for perpendicular distance :math:`\rho` small compared with the coil's local
radius of curvature and other geometric scales. The spatial derivative of
the field then scales roughly like :math:`1/\rho^2`, making gradients even more
sensitive.

In a point-element discretization, a query exactly equal to a segment source
position yields division by zero. The computation may return infinities or
NaNs; nearby queries can be dominated by the particular sample placement.
This is not fixed by adding more segments alone. A robust application must
decide how to handle points on or near the conductor: exclude them, use a
finite-cross-section current model, or use an appropriate regularized or
analytically integrated formulation. Any regularization changes the model
and should be documented.

Filament versus finite-size conductor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A filament model assumes current is concentrated on a one-dimensional
centerline. A real conductor has a cross-section and a current density
:math:`\mathbf{J}` distributed over volume. In magnetostatics, the field of a
volume current can be written

.. math::

   \mathbf{B}(\mathbf{r})=\frac{\mu_0}{4\pi}
      \int_{\Omega_c}
       \frac{\mathbf{J}(\mathbf{x}')\times
             (\mathbf{r}-\mathbf{x}')}
            {\|\mathbf{r}-\mathbf{x}'\|^3}\,dV',

where :math:`\Omega_c` is the conductor volume. This accounts for spatial
current distribution, subject to the assumptions of the magnetostatic
model. Outside a sufficiently thin conductor and sufficiently far away,
the filament approximation may be accurate. Near the conductor, its
cross-section and current distribution matter.

Creating a finite-size coil mesh describes the conductor's geometry, but it
does not automatically change a line-filament Biot–Savart evaluator into a
volume-current solver. To calculate the field of the finite conductor, one
must integrate or approximate current over its cross-section or volume, or
use a validated approximation appropriate to the observation region.

Current orientation and coil reversal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The sign of the field depends on current orientation. If the curve is
reparameterized in reverse, then
:math:`d\boldsymbol{\ell}'\mapsto-d\boldsymbol{\ell}'`, and the field changes
sign if the current value is left unchanged. To represent the same physical
coil current after reversing the parameterization, also change
:math:`I\mapsto-I`. This is important in coil sets because a geometric routine
may reverse coils to enforce a standard direction; current arrays must stay
consistent with that direction.

The cross product order is also part of the convention. The source element
must be crossed with the vector from source to query:
:math:`d\boldsymbol{\ell}'\times(\mathbf{r}-\mathbf{x}')`. Reversing this
order negates the field. A right-hand-rule check on a simple loop is a good
way to detect a sign error.

Sensitivity and gradients
^^^^^^^^^^^^^^^^^^^^^^^^^

The field depends on coil positions, tangent or segment vectors, current,
and query location. Small changes in any of these affect the result. Far
from the coil, contributions vary smoothly and sensitivities are often
moderate. Close to a coil, the inverse-distance kernel makes sensitivities
large. If the total field is formed by cancellation between segment
contributions, small numerical errors in the individual terms can cause a
large relative error in the total even when the absolute error is modest.

Differentiating the continuous integral with respect to a coil design
parameter is mathematically possible when the geometry varies smoothly and
the query stays away from the filament. Differentiating a discrete sum gives
the exact gradient of that discrete approximation, not automatically the
gradient of the continuous physical field. As the coil sampling is refined,
both field and gradient should be checked for convergence. Near-wire
singularities and discrete changes in coil topology or sampling require
special care; Chapter 14 discusses differentiation through geometric
computations more generally.

Practical validation checklist
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a Biot–Savart field calculation, verify:

* positions and segment vectors use the same length units, and currents use
  amperes if the SI permeability constant is used;
* each displacement vector points in the intended current direction and
  the final segment closes a loop correctly;
* reversing a coil together with its current sign preserves the same
  physical field;
* a simple geometry, such as a circular loop on its axis or a long straight
  wire far from its ends, gives the expected direction and scale;
* field values converge as centerline sampling is refined at the closest
  relevant query locations;
* points on the ideal filament are excluded or handled by a stated
  finite-size/regularization model;
* a finite-size mesh is not mistaken for a finite-cross-section current
  calculation.

Summary and bridge to Chapter 13
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Biot–Savart law integrates oriented current elements along a coil, with
each contribution proportional to :math:`d\boldsymbol{\ell}\times\mathbf{r}`
and inversely proportional to distance cubed. The continuous result is
invariant under smooth reparameterization when orientation is preserved; a
discrete segment sum introduces quadrature and source-point errors. The
filament field is singular on the wire and becomes highly sensitive nearby.
A finite-size coil mesh describes conductor geometry but does not by itself
model a distributed current. Accurate fields require consistent current
orientation, adequate sampling, unit checks, and convergence tests.

Chapter 13 turns from continuous curves and fields to meshes as discrete
geometric and topological objects. It explains how orientation, connectivity,
and element quality affect the representation of surfaces, volumes, and
finite-size components.


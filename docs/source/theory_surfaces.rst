Part II — How the project describes stellarator surfaces
--------------------------------------------------------

.. contents:: Stellarator surfaces: Chapters 4–8
   :local:
   :depth: 2

4. From a torus to nested plasma surfaces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Chapter 3 introduced surfaces as boundaries. Here we look at the particular
family of surfaces used to describe a stellarator plasma. The key picture is
“shells inside shells”: many nested surfaces, each surrounding the magnetic
axis, with the outermost plasma surface marking the plasma edge.

Start with the torus
^^^^^^^^^^^^^^^^^^^^

A simple torus looks like a doughnut. A stellarator has the same broad
ring-shaped layout, but the plasma boundary is generally not a perfect circle
or a perfectly symmetric doughnut. It can be wider in some places, narrower in
others, and twisted around the ring. Chapter 5 will explain how the project
stores these shape variations.

Instead of describing only the outer boundary, an equilibrium can describe
many closed surfaces inside it. Picture a set of nested balloons: each smaller
balloon sits inside the next, and all surround a central path. These are
**nested surfaces**. They are mathematical surfaces used to describe the
equilibrium geometry; they are not separate material walls inside the plasma.

.. code-block:: text

   Imagine looking at one cross-section of the torus:

                    outer plasma surface
                .-------------------------.
             .-'      another surface       '-.
           .'        .---------------.          '.
          /        .'    inner         '.         \
         |        /      surface         \         |
         |       |           •             |        |
         |       |      magnetic axis      |        |
          \       '.                     .'        /
           '.       '-------------------'        .'
             '-.                             .-'
                '---------------------------'

This cross-section sketch is only a guide. In the full device, every one of
these cross-sections continues around the torus, and their shapes can change
as they go around it.

The magnetic axis and flux surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **magnetic axis** is the central curve around which the nested plasma
surfaces are arranged. In a simple doughnut it would be the circular path
through the middle of the tube. In a stellarator it can itself be a 3D curve
that bends and twists around the device.

Why are the surfaces called **flux surfaces**? In a magnetic confinement
picture, magnetic field lines run along the surfaces rather than crossing
from one nested surface to another. A field line is the path a small compass
needle would follow if it always pointed along the magnetic field. The
surfaces provide a way to organize the plasma by how close a location is to
the magnetic axis. “Flux” refers to magnetic field passing through an area; a
flux surface is a surface that follows this organization of the magnetic
field.

This is the physical interpretation of the input equilibrium data. The
geometry code reads and evaluates the supplied surface shapes; it does not
calculate the magnetic field lines or verify the equilibrium that produced
them. Nested flux surfaces are an assumption of the VMEC-like representation
used here. They are a useful model for many equilibrium calculations, but they
are not a claim that every possible magnetic field has this structure.

The last closed flux surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **last closed flux surface**, usually shortened to **LCFS**, is the outer
plasma surface in this nested-surface description. “Last” means the outermost
surface still treated as closed around the plasma. It is a useful boundary for
engineering geometry because components such as a blanket begin outside the
plasma region.

The LCFS is not automatically the outside wall of the machine, nor is it the
outer boundary of a blanket. Those are separate geometric objects. In this
project, extension classes use :math:`s=1` as the join at the LCFS: values up
to that label refer to the original surface family, while values above it
describe the chosen exterior construction. The later extension chapter
compares those choices.

What the surface label :math:`s` means in the code
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To ask the computer for a point, we need to specify which nested surface we
mean. The project calls this input :math:`s`. The most important caution is:

.. important::

   In :code:`jax-sbgeom`, :math:`s` is a label used to select or interpolate
   between supplied surface rows. By itself, it is not a distance from the
   magnetic axis or from the LCFS.

For the standard flux-surface representation, the coefficient arrays contain
rows of surface data. The code maps :math:`s` from 0 to 1 across those rows
and linearly interpolates between neighboring rows. For example, if there are
five rows, :math:`s=0` selects the first row, :math:`s=1` selects the last
row, and :math:`s=0.5` selects the middle row. A value between row locations
interpolates their Fourier coefficients to create an intermediate shape.

.. list-table:: A simple five-row example
   :header-rows: 1

   * - Label
     - What it selects
   * - :math:`s=0`
     - First stored surface row
   * - :math:`s=0.125`
     - Halfway between rows 0 and 1 (counting from 0)
   * - :math:`s=0.25`
     - Second stored surface row
   * - :math:`s=0.5`
     - Middle stored surface row
   * - :math:`s=0.75`
     - Fourth stored surface row
   * - :math:`s=0.875`
     - Halfway between rows 3 and 4 (counting from 0)
   * - :math:`s=1`
     - Last stored surface row

The equally spaced values in this example describe position in the array, not
necessarily equal physical spacing between the surfaces. A shape may expand
slowly between two rows and quickly between another pair. The software does
not automatically measure those distances and redistribute :math:`s`.

Some equilibrium formats also use a normalized magnetic-flux coordinate,
often written with a symbol such as :math:`s` or related to :math:`\psi`.
That physical coordinate may be the reason a data producer chose particular
surface rows. But the standard reader uses the row order and interpolates
uniformly across it; it does not read an independent coordinate value for
every row and reconstruct that physical mapping. Therefore, do not assume that
the code's :math:`s` is a square root of normalized flux, a distance, or any
other physical quantity unless your data preparation explicitly makes it so.

In the extension classes, :math:`s=1` is the LCFS join by convention. This
only lines up with the physical last closed surface if the final stored row
has been chosen to represent that boundary. Confirm how the input data was
prepared before building material layers beyond it.

Interpolation is not a new equilibrium
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When :math:`s` falls between two stored rows, the code interpolates the
surface-shape coefficients and evaluates the resulting shape. This is a
geometric construction. It does not rerun an equilibrium solver, calculate a
new magnetic field, or guarantee that all physical quantities between the
input surfaces satisfy the original equilibrium equations.

An analogy: if we have drawings of two neighboring cross-sections, we can
blend their outlines to make an outline between them. That gives a useful
intermediate shape, but it does not tell us what forces or physical laws
created that shape. The same distinction applies here: the interpolation is
useful for geometry, while the physics remains whatever the source equilibrium
calculation established.

The interpolation also affects how smoothly geometry changes with :math:`s`.
The standard coefficient interpolation is linear between rows. Values change
continuously at a row, but their rate of change can differ on either side of
that row. Chapter 6 will explain derivatives and why such details matter for
some calculations.

Chapter recap
^^^^^^^^^^^^^

A VMEC-like stellarator description provides a family of nested surfaces
around a magnetic axis. The outermost closed surface is the LCFS, which is the
reference boundary for exterior geometry. In this project, :math:`s` selects
among stored surface rows and linearly interpolates between them. It is a
geometric label; it is not automatically a distance or a physical flux
coordinate. Interpolating surfaces creates an intermediate geometry, not a
new equilibrium solution.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. In the nested-shell picture, where is the magnetic axis relative to the
   plasma surfaces?
2. What does “last closed” describe about the LCFS?
3. If :math:`s=0.5` selects a middle row in a five-row example, does that mean
   the selected surface is halfway between the axis and the LCFS in physical
   distance?
4. What does the code do when :math:`s` is between two stored row locations?
5. Does interpolation between rows solve the equilibrium equations again?
6. For an exterior extension to start at the plasma boundary, what must be
   true about the final stored row?

**Reader outcome:** Understand nested plasma surfaces, the magnetic axis, and
the LCFS, and describe exactly what :math:`s` selects in the project without
mistaking it for physical distance or assuming interpolation recalculates the
equilibrium.

5. Fourier shapes: building a wavy surface from simple patterns
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Chapter 4 introduced a family of nested surfaces. This chapter explains how
each surface can be stored as a collection of simple repeating waves. This
representation is called a **Fourier series**. Its main idea is familiar:
combine smooth repeating patterns to make a more detailed shape.

Begin with a round torus
^^^^^^^^^^^^^^^^^^^^^^^

Imagine a round tube bent into a ring. Two smooth waves describe its
cross-section: one gives distance from the device axis, the other gives
height. For a simple axisymmetric round torus:

.. math::

   R = R_0 + a\cos\theta,\qquad Z=a\sin\theta.

Here :math:`R_0` is the distance from the device axis to the center of the
tube, and :math:`a` is the tube radius. As :math:`\theta` goes around once,
the cosine and sine trace a circle in the :math:`(R,Z)` cross-section. The
surface is carried around the device by the toroidal angle :math:`\varphi`.

This is only a starting picture. A real stellarator surface may be stretched,
pinched, triangular, or twisted as it goes around the torus. More waves let
the representation describe these variations.

What is a mode?
^^^^^^^^^^^^^^^

A **mode** is one repeating wave pattern. A wave that repeats once in a turn
has a low mode number; one that repeats many times has a higher mode number.
Each mode has a **coefficient**, a number that controls how strongly the wave
contributes to the shape. A zero coefficient removes that contribution; a
larger magnitude makes it stronger.

For stellarator surfaces, patterns can repeat around the small
cross-section and around the large toroidal ring. The project labels these
mode numbers :math:`m` and :math:`n`. A pair :math:`(m,n)` contributes a wave
with phase

.. math::

   \chi_{mn}=m\theta-nN_{\rm fp}\varphi.

The phase is the angle fed into the sine or cosine for that wave.
:math:`N_{\rm fp}` is the number of field periods from Chapter 2. Multiplying
the toroidal mode number by this value makes the pattern repeat consistently
around the full torus.

The surface adds up contributions from all the included mode pairs:

.. math::

   R(s,\theta,\varphi) &= \sum_{m,n} R_{mn}^{c}(s)
      \cos(m\theta-nN_{\rm fp}\varphi),\\
   Z(s,\theta,\varphi) &= \sum_{m,n} Z_{mn}^{s}(s)
      \sin(m\theta-nN_{\rm fp}\varphi).

You do not need to calculate these sums by hand. Each pair chooses a
repeating wave, its coefficients set the strength on each surface, and all
the waves are added to make the radial and vertical positions. In the basic
representation, the physical toroidal position is :math:`\phi=\varphi`.

What the mode numbers change
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :math:`m` counts variation around the poloidal direction. Larger :math:`m`
  allows faster changes around a cross-section.
* :math:`n` counts variation around the toroidal direction, in units of a
  field period. A mode with :math:`n=0` does not vary toroidally.
* The sign in :math:`m\theta-nN_{\rm fp}\varphi` sets how a combined
  poloidal/toroidal pattern winds.
* :math:`R` and :math:`Z` have separate coefficients for the same mode pair,
  so their radial and vertical contributions can differ.

For the round torus, the constant radial term gives the main ring size; the
first poloidal cosine and sine terms make the tube cross-section. Higher
poloidal modes let the cross-section depart from a circle. Nonzero toroidal
modes let the shape vary around the torus, creating helical structure.

The coefficients used in this project
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The standard input stores radial coefficients in :code:`rmnc` and vertical
coefficients in :code:`zmns`:

* :code:`rmnc` means coefficients for :math:`R` with cosine dependence.
* :code:`zmns` means coefficients for :math:`Z` with sine dependence.

Each array has a row for each stored surface and an entry for each included
mode. Matching mode numbers are stored separately. A coefficient only has
meaning when paired with its mode numbers and surface row. Interpolating
between rows was described in Chapter 4.

This is a particular VMEC-like convention, not a container for every possible
Fourier surface. Data using other sine/cosine families, angle signs, or mode
ordering must be converted consistently before use.

Mode limits and field periods
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three settings describe which patterns are included:

.. list-table:: Mode settings used by the project
   :header-rows: 1

   * - Setting
     - Meaning
   * - :code:`mpol`
     - Largest included poloidal mode number :math:`m`
   * - :code:`ntor`
     - Largest included toroidal mode number magnitude :math:`|n|`
   * - :code:`nfp`
     - Number of repeated field periods around the full device

For :math:`m=0`, positive and negative :math:`n` produce the same cosine
pattern and sign-reversed sine pattern, so one toroidal sign is enough. The
stored ordering uses
:math:`n=0,1,\ldots,\mathrm{ntor}`. For each :math:`m>0`, it includes
:math:`n=-\mathrm{ntor},\ldots,0,\ldots,+\mathrm{ntor}`. The code
multiplies these toroidal mode numbers by :code:`nfp` before using them in the
phase. Constructors and the file reader handle this ordering, but it matters
when supplying custom coefficient arrays.

VMEC files use an :code:`mpol` convention one larger than the largest
included :math:`m`; the reader adjusts it to the package's inclusive maximum.
It also checks that the file's :code:`xm` and :code:`xn` vectors match the
ordering expected from :code:`mpol`, :code:`ntor`, and :code:`nfp`. These
checks help catch cases where coefficients are paired with the wrong waves.

More modes allow more shape detail, but do not guarantee a more accurate
physical model. Omitting important modes can smooth away features. Including
many weak or noisy modes can add small-scale variation that the source data
does not support or a later mesh cannot resolve. Mode limits should match the
source data and the detail needed for the task.

How to think about an input file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When using VMEC-like HDF5 input, remember:

1. Each surface row contains radial and vertical shape coefficients.
2. The mode vectors say which wave belongs to each coefficient.
3. :code:`mpol`, :code:`ntor`, and :code:`nfp` define the expected mode set.
4. The file's mode ordering must agree with its coefficient ordering.
5. The data source determines what the rows mean physically; the geometry
   code evaluates their shapes and interpolates between them.

You normally do not need to rearrange arrays when loading a supported file.
If constructing arrays manually, keep coefficient rows, mode vectors, units,
and angle conventions together. A wrong pairing can produce an evaluable but
physically unintended shape.

Chapter recap
^^^^^^^^^^^^^

A Fourier surface is built by adding smooth repeating waves. Mode numbers say
how each wave repeats around the small cross-section and large torus; its
coefficients say how much it contributes to radial and vertical shape. The
project uses :code:`rmnc` radial cosine coefficients and :code:`zmns` vertical
sine coefficients. Mode limits and field-period count define the expected
wave set, so file ordering must match. More modes allow more detail, but the
data and mesh must support that detail.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. What does one Fourier mode contribute, and what does its coefficient
   control?
2. Which direction does :math:`m` describe? Which direction does :math:`n`
   describe?
3. Which coefficients describe radial position, and which describe vertical
   position in this project?
4. In the round-torus example, what do the main ring radius and tube radius
   represent?
5. Why must a coefficient stay paired with its correct mode numbers?
6. Does increasing :code:`mpol` or :code:`ntor` automatically make the input
   more physically accurate? Why not?

**Reader outcome:** Explain how mode numbers and coefficients combine to make
a surface, identify the roles of :code:`rmnc`, :code:`zmns`, :code:`mpol`,
:code:`ntor`, and :code:`nfp`, and recognize which file conventions must
match.

6. Moving along and around a surface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In Chapter 3, a parameter was a control that selects a point on a shape.
Now we ask: if we change one control a little, how does the point move? The
answer is a **derivative**. We can understand the idea by watching a point
travel along a simple circle.

A small change in the input
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine standing at one point on a path and taking a very small step along it.
The step has a direction and a length. If the input parameter changes only a
little, the point's movement tells us which way the path is going at that
location.

A derivative describes this local movement per change in the input. It is not
the full trip around the curve; it describes what happens right here. If we
change the input by a tiny amount, the derivative predicts the direction of
movement and approximately how far the point moves.

The direction part is a vector: an arrow with a direction and a size. On a
curve, this arrow is called the **tangent vector**. It points along the path
at the selected point. Its length tells how quickly the position changes as
the parameter changes.

An example: moving around a circle
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider a circle of radius a centered at the origin in the horizontal plane.
Its position at angle theta is:

.. math::

   \mathbf{x}(\theta)=(a\cos\theta, a\sin\theta, 0).

At theta equal to zero, the point is at (a, 0, 0), on the positive x side of
the circle. If theta increases a little, the point moves toward positive y.
The tangent vector is:

.. math::

   \frac{d\mathbf{x}}{d\theta}
   =(-a\sin\theta, a\cos\theta, 0).

At theta equal to zero, this becomes (0, a, 0): the arrow points along
positive y, as expected. Its length is a. For a small angle change, the
distance traveled is approximately a times that angle change. An angle step
does not mean the same physical distance for circles of different radii.

The formula makes the picture concrete; readers do not need to differentiate
it by hand to use the project. The key idea is that a tangent points where
the path is heading, and its length says how sensitive position is to a
small parameter change.

Two directions describe movement on a surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A surface has two directions for moving while staying on it. On a flux
surface, hold the surface label s fixed and change one angle at a time:
change theta while holding varphi fixed, or change varphi while holding theta
fixed. Each change traces a different curve on the surface, with its own
tangent vector.

.. math::

   \mathbf{x}_{\theta}
   =\frac{\partial\mathbf{x}}{\partial\theta},
   \qquad
   \mathbf{x}_{\varphi}
   =\frac{\partial\mathbf{x}}{\partial\varphi}.

The partial-derivative symbol means “change just this input while holding the
others fixed.” The two arrows usually point in different directions and can
have different lengths. They do not have to meet at a right angle. When both
are well-defined and independent, they span the small surface patch around
the point. Chapter 7 uses these arrows to explain the surface normal.

Angle steps are not equal distances
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Even if theta changes by the same amount at two locations, the point may
travel different distances. A shaped surface may be stretched in one region
and compressed in another. The physical distance moved for a fixed change in
varphi also depends on location and shape.

The tangent length gives this local rate of movement. In words, the length of
the theta tangent tells how much the point moves for a small change in theta,
while holding s and varphi fixed. Adding up this rate along an interval gives
the distance traveled along that path. The project includes utilities for
calculating such arc lengths.

This is why evenly spaced parameter values do not necessarily give evenly
spaced points in physical space. Chapter 12 discusses how parameter sampling
affects meshes.

How JAX obtains derivatives
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The position function is a recipe made from operations: Fourier waves,
coefficient interpolation, and coordinate conversion. JAX follows how a small
change in an input affects the output of those operations. This is called
**automatic differentiation**. It applies the chain rule from calculus to
the operations in the program.

This differs from estimating a derivative by subtracting two nearby
positions and dividing by the step size. That finite-difference estimate can
be noisy if the step is too small or inaccurate if it is too large.
Automatic differentiation follows the implemented operations directly,
subject to ordinary floating-point precision. It does not estimate the
derivative by drawing a line through two sampled points.

In jax-sbgeom, JAX differentiates the Cartesian position map with respect to
theta and varphi to obtain the surface tangent vectors. The same position
map produces the actual point coordinates, so the tangents describe the
geometry the code evaluates. They are used in later calculations such as
normals, curvature, and arc length.

What affects the derivative?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Automatic differentiation gives the derivative of the computation that was
written. It does not know about a different ideal shape or an external
equilibrium solver. Several details matter:

* Fourier sums vary smoothly with their angles.
* Standard coefficient interpolation is linear between surface rows.
  Position remains continuous at a row, but the rate of change with s can
  change there.
* Periodic wrapping, clipping, or conditional choices can create locations
  where a derivative is discontinuous or has a one-sided interpretation.
* A collapsed or degenerate surface parameterization can make tangent
  directions vanish or become dependent. Normals and curvature then also
  become unreliable.

For the usual surface tangents, s is held fixed and the angles are varied.
Interpolation in s still determines which particular surface is being
differentiated.

Chapter recap
^^^^^^^^^^^^^

A derivative describes how a point moves when one input changes a little.
The resulting tangent vector points along the curve of motion, and its length
tells how quickly position changes per parameter step. A surface has two
such directions at a point, one for each surface angle. JAX uses automatic
differentiation to obtain these tangents from the same position function
that produces the geometry. Equal angle steps do not necessarily mean equal
physical distances, and derivatives can be unreliable where the model has a
discontinuity or degeneracy.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. What does a tangent vector tell you about a path at one point?
2. On a flux surface, which input do you change to get the poloidal tangent?
3. If a tangent vector is longer at one location, what does that mean for the
   same small parameter step?
4. Does a change of 0.1 in an angle always correspond to the same physical
   distance? Why not?
5. In plain words, how does automatic differentiation differ from estimating
   movement using two nearby sampled points?
6. What kinds of model behavior can make a derivative discontinuous or
   unreliable?

**Reader outcome:** Understand what a derivative means geometrically, what
surface tangent vectors describe, and why the library computes them.

7. Surface orientation, normals, and curvature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Chapter 6 introduced two tangent arrows: one points along the surface as
theta changes, and the other as varphi changes. Together they describe a small
patch of the surface. This chapter uses those arrows to answer two questions:
which way does the surface face, and how sharply does it bend?

Which way does a surface face?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine a tiny flat tile resting on a curved surface. A small arrow sticking
straight out of the tile is perpendicular to its face. This perpendicular
direction is called the **normal**. At each point on a smooth surface, there
are two possible normal directions: one way and the opposite way.

The tangent arrows from the previous chapter lie along the tile. A direction
perpendicular to both is therefore perpendicular to the surface. In three
dimensions, the cross product of the two tangent vectors gives such a
perpendicular arrow:

.. math::

   \mathbf{a}=\mathbf{x}_{\varphi}\times\mathbf{x}_{\theta},
   \qquad
   \hat{\mathbf{n}}=
   \frac{\mathbf{a}}{\lVert\mathbf{a}\rVert}.

Here the cross product is an operation on two 3D arrows that produces a third
arrow perpendicular to both. The first arrow, a, is not usually length one.
Dividing it by its length gives the **unit normal**, written n-hat, whose
length is one. The unit normal describes direction only.

Why does the order matter?
^^^^^^^^^^^^^^^^^^^^^^^^^^

If we swap the order of the two tangent arrows in a cross product, the
resulting arrow points in the opposite direction. Thus
x-varphi crossed with x-theta points one way, while x-theta crossed with
x-varphi points the other. The surface itself has not changed; only the
chosen orientation has changed.

For a closed plasma boundary, the useful convention is usually that the
normal points outward, away from the enclosed plasma. For the expected
orientation of the project’s VMEC-like surfaces, the code uses
x-varphi crossed with x-theta. When reading or constructing coefficients,
the optional orientation handling can reverse the poloidal parameterization
if needed to make the chosen normals point outward near the outboard
midplane. This relies on the expected surface shape and input conventions;
custom or unusual geometry should still be checked.

.. code-block:: text

   Same surface patch, two possible normal directions:

                  outward normal
                       ↑
                  ____/ \____
                 /           \
                / surface     \
                ----------------
                       ↓
                  inward normal

The exact arrows depend on where we are on the surface. The point is that
“outward” is a consistent choice for the whole closed boundary, while the
cross-product order determines which of the two directions is selected.
Consistent orientation matters for volume calculations and for constructing
meshes whose faces are expected to point outward.

How sharply does the surface bend?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A flat sheet has no bend: if we move across it, its direction does not turn.
A sphere bends in every direction. A cylinder bends around its circular
cross-section but remains straight along its axis. **Curvature** gives a
numerical description of this bending.

One way to picture curvature is to imagine rolling a small circle along a
surface. A tight bend has a small radius and strong curvature; a gentle bend
has a large radius and weak curvature. A perfectly flat direction has zero
curvature. The sign can say which side of the surface the bend faces, but sign
conventions differ between mathematics libraries and books.

At one point on a general surface, the bend may be stronger in one direction
than another. The **principal curvatures** are the two bending values in the
special perpendicular directions where the local bend is largest and
smallest. On a sphere, those two values are equal. On a cylinder, one
describes the bend around the cylinder and the other is zero along its axis.

The project’s principal-curvature method returns the two values at each
requested point. It does not return the directions themselves. The values
help describe local shape, for example when identifying sharp bends or
comparing nearby surfaces, but they do not by themselves tell the whole
surface shape.

A little more detail: how curvature comes from the surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To measure bending, the calculation looks at two things together:

* how lengths and angles change as we move along the surface, described by the
  tangent arrows; and
* how quickly those tangent directions turn, described by second derivatives
  of the position.

The unit normal tells which part of that turning is bending out of the
surface. Combining these measurements gives the two principal curvatures.
This is why the calculation needs both first and second derivatives of the
position map. JAX obtains those derivatives from the same parameterized
geometry described in Chapter 6.

For readers who encounter the names **mean curvature** and **Gaussian
curvature**, they summarize the pair of principal curvatures:

.. math::

   H=\frac{k_1+k_2}{2},\qquad K=k_1k_2.

Mean curvature averages the two bends; Gaussian curvature multiplies them.
For example, a flat point has both values zero. The project uses these
quantities internally to obtain the principal-curvature values.

Sign conventions
^^^^^^^^^^^^^^^^

Curvature signs depend on which normal is chosen and on the definition used
for the second derivative of the surface. Reversing the normal reverses the
reported signed curvatures, even though the geometric bend has not changed.
Under the project’s outward-normal convention, a sphere has positive
principal curvatures. Other references may use the opposite sign. When
comparing values from different tools, first check their normal and curvature
conventions.

Normals also depend on orientation. If the parameterization is reversed,
the computed normal can point inward instead of outward. A flipped normal may
make an otherwise correct shape appear to have the wrong curvature sign or
can reverse a signed volume calculation.

When should I be cautious?
^^^^^^^^^^^^^^^^^^^^^^^^^^

Normals and curvature assume that the surface can be described smoothly near
the point being evaluated. Results can become unstable or meaningless in
several situations:

* The two tangent arrows vanish or point in the same direction, so they no
  longer span a surface patch. This is a collapsed or degenerate
  parameterization.
* The surface has a corner or sharp crease. A single smooth tangent plane and
  normal may not exist at the crease.
* A surface is nearly collapsed or highly stretched. Small numerical errors
  can then have a large effect on the computed directions and curvature.
* Principal curvatures are nearly equal. Their values may be well-defined,
  but identifying a unique direction for each bend becomes sensitive.
* A normal has not been oriented consistently. Curvature signs and
  inside/outside interpretations can then be misleading.

A smooth mathematical surface and its triangle mesh are also slightly
different objects. The normal calculated from the continuous position
function is a smooth-surface normal. A mesh viewer may instead display a
normal for each triangle, which changes from face to face as the mesh
approximates the surface. Differences between these normals can shrink as the
mesh is refined.

Chapter recap
^^^^^^^^^^^^^

A normal is a unit arrow perpendicular to the surface. There are two possible
directions, so the order of the tangent vectors determines whether it points
inward or outward. Curvature describes how the surface bends. The two
principal curvatures give the local bend values in two special perpendicular
directions. In jax-sbgeom, these quantities come from derivatives of the
position map, so they describe the geometry the code actually evaluates.
Degenerate, sharp, or inconsistently oriented geometry needs extra care.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. What is a surface normal, and why are there two possible directions?
2. What happens to the normal if the order of the two tangent vectors is
   swapped?
3. What does curvature describe? How does a cylinder illustrate bending in
   one direction but not another?
4. What are principal curvatures, and what values do they have on a sphere
   relative to one another?
5. Why can curvature signs differ between two software packages?
6. Name one situation where a computed normal or curvature may be unreliable.

**Reader outcome:** Interpret normal and curvature outputs, understand the
project’s orientation convention, and recognize when those values need
validation.

8. Measuring surfaces and enclosed volumes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Chapters 6 and 7 described how a surface moves and bends at each point. We
can use that local information to answer larger questions: how much surface
is there, and how much space is enclosed by it? This chapter builds those
ideas from small patches and explains why a computer must approximate the
answer by sampling.

Area and volume answer different questions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Surface area** measures the size of a boundary. A sheet of paper has area
but no volume of its own. **Volume** measures how much three-dimensional space
lies inside a closed boundary. A solid ball has both an outside surface area
and an enclosed volume.

Their units help keep them distinct. If lengths are measured in meters, area
is measured in square meters and volume in cubic meters. A result with the
wrong units may indicate that a formula, input unit, or interpretation is
wrong.

As a familiar scale check, a sphere with radius 2 meters has area
:math:`4\pi r^2=16\pi` square meters, about 50.3 square meters. Its enclosed
volume is :math:`\frac{4}{3}\pi r^3=\frac{32}{3}\pi` cubic meters, about
33.5 cubic meters. The same radius appears in both calculations, but area
scales with its square while volume scales with its cube. This is why their
units and magnitudes should not be confused.

A curved surface is not one flat piece. We can imagine covering it with many
tiny tiles. Each tile has a small area; adding all their areas gives the
surface area. Similarly, we can divide a solid into many tiny boxes or
tetrahedra and add their volumes to estimate its total volume.

Area from a surface patch
^^^^^^^^^^^^^^^^^^^^^^^^^

At a point on a parameterized surface, the theta and varphi tangent arrows
describe two directions along the surface. If we move a little in each
direction, they span a tiny parallelogram. The cross product of the arrows has
a length equal to the area of that parallelogram when the parameter changes
are each one unit.

For small parameter steps, the area of one patch is approximately:

.. math::

   \Delta A \approx
   \left\lVert\mathbf{x}_{\theta}\times
   \mathbf{x}_{\varphi}\right\rVert
   \Delta\theta\,\Delta\varphi.

The length of the cross product accounts for both tangent lengths and the
angle between them. If the arrows are long, the patch is larger. If they
point nearly in the same direction, the patch is very narrow. This is another
reason a degenerate surface parameterization causes trouble: the two
directions stop defining a proper patch.

To estimate the area of a whole surface, we add the areas of many patches.
For a smooth surface this idea is written as an integral:

.. math::

   A=\int\!\!\int
   \left\lVert\mathbf{x}_{\theta}\times
   \mathbf{x}_{\varphi}\right\rVert
   \,d\theta\,d\varphi.

The integral notation means “add up all the infinitesimal patch areas over
the full parameter range.” No one needs to evaluate it by hand for every
surface; it gives us the mathematical definition that a numerical method
approximates.

A closed surface encloses a volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A surface encloses a volume only when it forms a closed boundary: there must
not be an opening or an unaccounted cut. A complete balloon encloses its
interior. A hemispherical shell without the flat disk at its base is open and
does not enclose a closed region by itself.

For a closed surface, the divergence theorem gives a way to calculate the
volume by adding contributions from the boundary. Informally, each tiny patch
contributes according to how far it faces away from the origin. The formula
is:

.. math::

   V=\frac{1}{3}\int_{\partial\Omega}
      \mathbf{x}\cdot\hat{\mathbf{n}}\,dA.

Here the position vector x points from the coordinate origin to the patch,
the unit normal n-hat points outward, the dot product measures how much x
points in the normal direction, and dA is the patch area. The boundary
symbol means that the integral is over the closed outer surface.

This formula depends on consistent outward orientation. If some patches
point inward while others point outward, their signed contributions can
cancel incorrectly. For a well-formed closed surface, the total is the
enclosed volume. The origin used for x can be chosen for convenience; moving
the origin does not change the final volume of a complete closed surface.

For a flux surface described by theta and varphi, the area vector from
Chapter 7 lets us write the same formula directly in the parameters:

.. math::

   V=\frac{1}{3}\int_0^{2\pi}\int_0^{2\pi}
      \mathbf{x}\cdot
      \left(\mathbf{x}_{\varphi}\times\mathbf{x}_{\theta}\right)
      \,d\varphi\,d\theta.

The cross-product order here follows the project's outward-normal convention.
If that orientation is reversed, the signed volume changes sign.

How a computer approximates the total
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A computer cannot store infinitely many tiny patches. It chooses a finite
grid of theta and varphi values, evaluates the surface and its tangent
vectors at those samples, and combines the resulting patch contributions.
This is **numerical integration**: approximate a continuous total with a
weighted sum of finitely many values.

A simple analogy is estimating the area of an irregular pond by laying a
square grid over a map and counting the squares covered by water. Smaller
squares usually give a closer estimate, but require more work. For a smooth
surface, a numerical integration rule uses the function values at sample
points to estimate the contributions between them.

Several factors affect the result:

* **Sampling density:** a coarse grid may miss rapid shape changes. Increasing
  the number of samples usually improves the estimate until it converges.
* **Shape complexity:** surfaces with stronger small-scale variation need
  more samples than smooth, nearly circular surfaces.
* **Derivative accuracy:** the patch-area and volume formulas use surface
  derivatives, so degenerate or poorly resolved regions affect the integral.
* **Domain and boundary treatment:** the samples must cover the correct
  surface, and any cut edges must be handled as part of a closed boundary
  when the calculation requires one.
* **Floating-point arithmetic:** finite precision introduces small rounding
  errors, especially in sums with many contributions.

A useful convergence check is to repeat a calculation with finer sampling and
compare the answers. If the value changes substantially, the first grid was
not yet adequate for that quantity. Agreement between two resolutions is
evidence of numerical stability, not proof that the input geometry or
physical model is correct.

Using repeated field periods
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Chapter 2 introduced field periods. If a surface repeats exactly nfp times
around the torus, a full surface integral can often be computed on one full
repeating module and multiplied by nfp. For surface area, each repeated
section contributes the same area. The Fourier mode convention used by the
project builds this periodicity into the toroidal modes.

A half module is a smaller sector still. It may be possible to use it when
the geometry and the quantity have the required symmetry, but the boundary
treatment must match the calculation. A partial sector has cut faces at its
toroidal ends. Those faces are not part of the curved plasma surface, yet
they matter if we apply a theorem that assumes a closed boundary.

This is especially important for the volume formula. The curved part of a
half-sector boundary alone does not enclose the sector's volume; the two cut
faces complete the boundary. Therefore, one must not simply integrate an
arbitrary half-sector's curved surface and double the answer. A
symmetry-aware calculation must account for its cut-boundary contributions
or use a full closed surface. The project's internal half-module Fourier
volume helper includes a boundary correction for its particular sampling
scheme.

What the project currently provides
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The project contains a Fourier-based volume integration helper. It samples a
full field-period module, estimates the surface integral with a trapezoidal
sum, and multiplies by the number of field periods. There is also an internal
half-module variant with a specific boundary correction. These helpers use
sampling tied to the Fourier mode limits, so their results are numerical
approximations.

The mesh utilities also contain volume calculations for discrete geometry:
a closed triangle surface can be used for a signed enclosed-volume sum, and a
tetrahedral mesh volume can be found by adding the cell volumes. A tetrahedron
volume is the absolute value of a signed determinant divided by six. The sign
indicates orientation; the absolute value gives the cell's geometric volume.

There is not currently a standalone public surface-area convenience function
in the flux-surface API. The patch-area formula in this chapter describes how
area is defined and how a numerical implementation can calculate it. When
using a mesh or writing an analysis, users should still check sampling
convergence and consistent units.

A practical way to check area and volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When computing or using these quantities:

1. Confirm the length units of the input coordinates.
2. Confirm that the surface is closed if the requested volume assumes a closed
   boundary.
3. Check that all normals use a consistent outward orientation.
4. Use a domain that covers the full surface, or apply the exact symmetry and
   boundary corrections needed for a repeated sector.
5. Increase sampling and compare results to check convergence.
6. For tetrahedral meshes, check cell orientation and degeneracy as well as
   the sum of cell volumes.
7. Keep numerical convergence separate from physical validation of the source
   equilibrium.

Area and volume are global totals, so a small local defect may be hidden in
the final number. A plausible total alone cannot prove that a surface has no
self-intersection, that layers do not cross, or that a volume mesh has no
invalid cells. Inspect the geometry as well as the scalar result.

Chapter recap
^^^^^^^^^^^^^

Surface area is the sum of tiny surface patches; enclosed volume is the
space inside a closed boundary. Tangent vectors determine the area of each
patch. Volume can be recovered from a closed, outward-oriented surface by
summing its signed boundary contributions. Computers approximate these
continuous sums using sampled grids or mesh cells. Repeated field periods can
reduce work when the symmetry is valid, but partial sectors need careful
boundary treatment. Finer sampling and convergence checks help assess
numerical accuracy; neither replaces checking the underlying model.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. What is the difference between surface area and enclosed volume?
2. Why do the two tangent vectors determine the area of a tiny surface patch?
3. What does the length of their cross product tell us?
4. Why does the surface-volume formula require a closed, consistently
   oriented boundary?
5. If nfp is 5 and one field-period module is integrated, what multiplication
   gives the full repeated surface area when the symmetry is valid?
6. Why is it unsafe to simply double the curved-surface integral from an
   arbitrary half module to get volume?
7. What does it mean for a numerical area or volume estimate to converge?
8. Does a converged volume prove that the input equilibrium is physically
   correct? Why not?

**Reader outcome:** Explain the difference between area and volume, describe
how each is approximated, and understand why orientation, closure, symmetry,
sampling density, and model validity affect the result.


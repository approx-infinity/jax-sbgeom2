Part I — Getting comfortable with geometry
------------------------------------------

.. contents:: Foundations: Chapters 1–3
   :local:
   :depth: 2

1. What problem does this project solve?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start with a practical question: *If we have a mathematical description of a
stellarator and want to use its shape in another program, how do we turn that
description into geometry that the program can work with?*

A stellarator is a device whose magnetic field is shaped to confine hot plasma.
The shape of its plasma boundary, the surrounding blanket, and nearby coils all
matter to engineering studies. A drawing can help a person see these parts, but
a drawing does not usually say exactly where every point is. A computer model
needs a repeatable rule for finding those points and a precise description of
how they connect.

That is the kind of problem :code:`jax-sbgeom` helps with. It is a Python
library for describing and manipulating three-dimensional stellarator
geometry. It can represent curved surfaces, extend geometry beyond a plasma
boundary, describe coils, and turn sampled shapes into surface and volume
meshes. Other software can then use those meshes for tasks such as visualization
or particle-transport calculations.

What do we mean by a geometric model?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **geometric model** is a set of instructions for where the parts of a shape
are. Imagine describing a ring-shaped surface. A picture shows what the ring
looks like from one viewpoint. A geometric model can answer questions such as:

* Where is the surface at this location around the ring?
* Which points form the boundary of a particular material layer?
* Which small pieces should be joined to make a computer-readable solid?

The model is more useful than a picture when a computer must calculate
distances, intersections, volumes, or particle paths. The model is still only a
description: its accuracy depends on the source data, the assumptions used to
construct it, and how finely it is represented.

Four objects will appear throughout this guide:

* A **surface** is a thin boundary, such as the edge of the plasma.
* A **layer** is a region between two surfaces, such as a blanket shell.
* A **coil** is a wire path. A finite-size coil also has a cross-section, so it
  occupies space rather than being only a line.
* A **mesh** is a collection of small connected pieces used to represent a
  surface or volume in another computer program.

We will define these terms carefully in later chapters. For now, they are the
main kinds of geometry this project handles.

The journey from input to geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A typical workflow has four stages:

.. code-block:: text

   description of the plasma shape
                  |
                  v
       evaluate the surfaces in 3D
                  |
                  v
     add exterior layers and coils
                  |
                  v
        create a connected mesh
                  |
                  v
     inspect, visualize, or export it

The input is often a file containing coefficients from a separate equilibrium
calculation. Those coefficients are numbers that encode how the plasma shape
varies as one moves around the torus. :code:`jax-sbgeom` reads these values and
uses them to calculate points on the surfaces. The library does not produce
those equilibrium coefficients itself.

The user can then ask for points on a surface, add a chosen kind of geometry
outside the plasma boundary, or define coil curves. To pass this geometry to
many engineering tools, the continuous shapes are sampled: the computer makes
a finite set of points and connects them into small triangles or tetrahedra.
That connected collection is a mesh. It approximates the intended smooth
shape, just as a many-sided polygon approximates a circle.

Finally, a user can visualize the mesh, calculate geometric quantities, or
pass it to another tool. Some export paths attach material names and format
the mesh for a transport application. These are later steps in the workflow;
they do not change where the original surfaces came from.

What this project does—and what it does not
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

It helps to separate three different jobs:

1. **Physics calculation:** determine a plasma equilibrium and the magnetic
   field that supports it.
2. **Geometry construction:** describe the resulting surfaces, coils, and
   surrounding layers in three dimensions.
3. **Engineering or physics analysis:** use the geometry to calculate such
   things as particle transport or material response.

:code:`jax-sbgeom` focuses on the second job. It can read geometry data from a
physics calculation and prepare geometry for later analysis, but it does not
replace either calculation. A correctly formed mesh does not prove that the
input equilibrium is physically correct. Likewise, a physically meaningful
equilibrium does not automatically guarantee that every derived layer or mesh
is well formed.

The library is built on JAX, a Python system that can calculate how many
outputs change when numerical inputs change. This is useful when adjusting a
shape or optimizing a design. It does not mean every operation is smooth or
that every result is valid; later chapters explain where those limits matter.

When to use this project
^^^^^^^^^^^^^^^^^^^^^^^^

:code:`jax-sbgeom` is a good fit when a task needs one or more of these things:

* evaluate VMEC-like stellarator surface data as three-dimensional geometry;
* describe a chosen extension outside the last closed plasma surface;
* construct layered surface or tetrahedral volume meshes;
* describe coils and, for supported models, estimate their magnetic field;
* vary geometry in a workflow that benefits from derivatives.

It is not, by itself, a general CAD editor, an equilibrium solver, or a full
neutronics or particle-transport program. Those tools can be used before or
after it in a larger workflow.

Chapter recap
^^^^^^^^^^^^^

The project turns numerical descriptions of stellarator shapes into usable
three-dimensional geometry. It can represent surfaces, exterior layers, coils,
and meshes. The input physics usually comes from another program, and the
resulting geometry may be passed to another program for analysis. Keeping
those jobs separate helps us ask the right question when something looks
wrong: is the source data wrong, did the geometry construction make an
assumption we did not intend, or is the mesh too coarse or invalid?

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. Why is a picture alone not enough when another computer program needs to
   calculate with a shape?
2. Which kinds of objects can :code:`jax-sbgeom` represent?
3. Does this library calculate the plasma equilibrium that supplies the input
   shape?
4. In the workflow above, what is a mesh, and why is it an approximation?
5. If a generated mesh looks valid, does that prove the original physics data
   is correct? Why or why not?

**Reader outcome:** Explain what information the library needs, what kind of
result it produces, and how geometry construction fits between a physics
calculation and a later engineering analysis.

2. Points, coordinates, and angles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A computer needs a consistent way to name every location in space. This
chapter introduces two coordinate systems and uses them to explain the two
angles that locate a point around a stellarator.

Three directions locate a point
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine standing in a room. One number tells how far a point is to your right
or left, another how far forward or back, and a third how high or low. These
are the three **Cartesian coordinates**, written :math:`(x,y,z)`. In this
project, :math:`x` and :math:`y` span the horizontal plane, and :math:`z` is
vertical. Together, the three values identify one point.

For example, :math:`(1,2,3)` means one unit in the positive :math:`x`
direction, two in positive :math:`y`, and three upward. The units could be
meters, centimeters, or something else; the values alone do not specify units.
The model and its user must agree on them.

Cartesian coordinates are convenient for general 3D calculations. A
stellarator, however, is arranged around a central axis. It is often simpler to
describe a point by its distance from that axis and its angle around it. This
is **cylindrical coordinates**, written :math:`(R,\phi,Z)`:

* :math:`R` is the distance from the central vertical axis. It cannot be
  negative.
* :math:`\phi` tells how far around that axis the point has turned.
* :math:`Z` is height, the same vertical direction called :math:`z` in
  Cartesian coordinates.

The uppercase :math:`R` and :math:`Z` are conventional names in cylindrical
coordinates. :math:`R` is not a new direction; it is a distance in the
horizontal plane. :math:`Z` and :math:`z` both describe height.

Suppose a point has :math:`R=2` meters, :math:`\phi=\pi/2`, and :math:`Z=1`
meter. It is two meters from the axis, a quarter turn from the positive
:math:`x` direction, and one meter high. In Cartesian coordinates it is
:math:`(x,y,z)=(0,2,1)` meters. The conversion is

.. math::

   x=R\cos\phi,\qquad y=R\sin\phi,\qquad z=Z.

These equations convert between two descriptions of the same point. They do
not move the point or change the shape.

Understanding angles and radians
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An angle measures how far something has turned. Degrees are familiar: a
quarter turn is 90 degrees and a full turn is 360 degrees. Scientific code
often uses **radians** instead. One full turn is :math:`2\pi` radians, where
:math:`\pi` is about 3.14. A half turn is :math:`\pi`; a quarter turn is
:math:`\pi/2`.

.. list-table:: Landmarks in one turn
   :header-rows: 1

   * - Turn
     - Degrees
     - Radians
   * - Start / one full turn
     - 0 / 360
     - 0 / :math:`2\pi`
   * - Quarter turn
     - 90
     - :math:`\pi/2`
   * - Half turn
     - 180
     - :math:`\pi`
   * - Three-quarter turn
     - 270
     - :math:`3\pi/2`

At angle zero, the direction is positive :math:`x`. Increasing :math:`\phi`
turns toward positive :math:`y`, as seen from above. After a full turn, we are
back where we started. So :math:`0`, :math:`2\pi`, and :math:`4\pi` describe
the same direction.

Two ways to go around a torus
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A torus is the shape of a ring or doughnut. It has a large central hole and a
thick body looping around that hole. To locate a point on this shape, we need
two kinds of turning:

* **Toroidal angle** :math:`\varphi`: travel around the large central hole,
  following the ring as a whole. Viewed from above, this is around the
  device's central vertical axis.
* **Poloidal angle** :math:`\theta`: travel around the small cross-section of
  the ring. If we cut across the ring and look at its end, this is around the
  small circle.

Imagine placing a marker on a bicycle inner tube. Moving it along the long
loop around the tube changes its toroidal angle. Moving it around the
thickness of the tube changes its poloidal angle. Both are needed to say where
the marker is on the tube's surface. A third value selects which nested
surface the marker lies on; Chapter 4 introduces that surface label.

.. code-block:: text

   Move around the large ring  -> toroidal angle (varphi)
   Move around the tube itself -> poloidal angle (theta)

The sketch is just a reminder of the two directions. On a shaped stellarator
surface, :math:`\theta` is a parameter for moving around the cross-section; it
need not equal the ordinary angle measured from the center of a perfect
circle. Later chapters explain how these parameters describe more complicated
shapes.

How the coordinates appear in this project
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For the main VMEC-like surface classes, a location is requested using three
inputs:

.. code-block:: text

   (s, theta, varphi)

:code:`s` selects or interpolates between nested surfaces. :code:`theta` moves
around the small cross-section, and :code:`varphi` moves around the torus. For
now, focus on the two angles.

The surface calculation returns a cylindrical location :math:`(R,Z,\phi)`.
In the basic VMEC-like representation, physical toroidal angle :math:`\phi`
equals the input parameter :math:`\varphi`. The location can then be
converted to Cartesian :math:`(x,y,z)` for calculations or visualization.
These are two descriptions of the same location.

The symbols :math:`\varphi` and :math:`\phi` look similar because they refer
to the same toroidal direction in this basic representation. Using separate
symbols helps distinguish the input parameter from the physical cylindrical
coordinate. Some exterior extension models impose different conditions, so
they may not remain equal outside the plasma boundary. Chapter 9 explains
those cases.

Field periods: repeated wedges around the device
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Many stellarator shapes repeat after a fraction of a full turn. The number of
identical repeats is the number of **field periods**, written :code:`nfp`.
For example, if :code:`nfp` is 5, the shape pattern repeats five times around
the torus. One repeated wedge spans :math:`360/5=72` degrees, or
:math:`2\pi/5` radians.

The complete device still goes through a full :math:`2\pi` turn. A field
period is one repeated section. Using one repeated section can reduce the
amount of geometry to represent, provided the input and the task respect that
repetition. The package provides toroidal extents for a full device, a full
field-period module, and a half module. A partial sector should not be mistaken
for a closed full device; its cut ends may be boundaries.

The input mode data also uses :code:`nfp` to describe how the shape varies with
:math:`\varphi`. Chapter 5 explains those modes. For now, the key idea is that
:code:`nfp` tells the geometry how many repeated toroidal sections the input
represents. It must agree with the source data; changing it casually changes
how the shape is interpreted.

Common confusions
^^^^^^^^^^^^^^^^^

* :math:`R` is distance from the central axis, not distance from the origin.
  The point's height :math:`Z` also affects its distance from the origin.
* :math:`Z` and :math:`z` both describe height here. Uppercase :math:`Z` is
  customary in cylindrical coordinates.
* :math:`\theta` and :math:`\varphi` are not interchangeable. One goes around
  the small cross-section; the other goes around the central hole.
* A parameter angle tells the program which point to evaluate. It does not
  necessarily measure distance traveled on a distorted surface.
* :code:`nfp` is the number of repeated field periods, not the number of mesh
  points or surfaces.
* Angles are in radians in the mathematical interface unless a specific input
  format says otherwise. :math:`\pi/2` means a quarter turn.

Chapter recap
^^^^^^^^^^^^^

Cartesian coordinates locate a point using three perpendicular directions.
Cylindrical coordinates use distance from the central axis, angle around that
axis, and height. A torus has two useful turning directions: poloidal motion
around its small cross-section and toroidal motion around the large central
hole. In :code:`jax-sbgeom`, these are the :code:`theta` and :code:`varphi`
inputs. Angles use radians, and :code:`nfp` records how many repeated sections
make up a full turn.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. In cylindrical coordinates, which value tells height, and which tells
   distance from the central axis?
2. A point has :math:`R=3`, :math:`Z=0`, and :math:`\phi=0`. Is it on the
   positive :math:`x` side or positive :math:`y` side of the axis?
3. Which angle moves around the small cross-section? Which moves around the
   central hole?
4. How many degrees are in :math:`\pi` radians? How many radians are in a
   quarter turn?
5. If :code:`nfp=4`, how many identical sections make a full turn, and how
   large is one section's angle?
6. Does increasing an angle always move a point a fixed physical distance on
   the surface? Why not?

**Reader outcome:** Read a project coordinate tuple and explain what each
value refers to, how the two toroidal angles differ in role, and what
:code:`nfp` says about repeated geometry.

3. Curves, surfaces, and volumes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We have seen how coordinates name a point in space. Now we can use one or more
inputs as controls: change a control and the point moves. This gives us a
recipe for describing a whole curve or surface. The recipe is called a
**parameterization**. Understanding this idea is useful throughout the
project, because the same physical shape can be described by more than one
recipe.

From a moving point to a curve
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Imagine a pen drawing a line. At each moment the pen has one position. If we
record its position as it moves, those positions make a **curve**. A curve can
be open, like a straight path, or closed, like a loop. The centerline of a
coil is a curve: it describes the path of the wire's center, before we account
for the wire's thickness.

We can describe the pen's progress with a number, often called a parameter.
For a coil in this project, that input is commonly written :math:`u`. Giving
the computer a value of :math:`u` asks: “Where is the point on the coil at
this place in the trip around the path?” In code, this idea appears as a
position function such as :code:`coil.position(u)`.

For many coil representations, :math:`u` runs from 0 up to 1 and wraps back to
0 when the loop closes. Think of :math:`u=0` as the start of the trip,
:math:`u=0.25` as a quarter of the parameter interval later, and so on. This
does **not** necessarily mean that :math:`u=0.25` is exactly one quarter of
the coil's physical length from the start. That is true only if the
parameterization advances at constant physical speed along the curve.

From a moving point to a surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A surface needs two controls because it has two directions to move across it.
For a sheet of paper, one control could move left-to-right while another moves
bottom-to-top. For a toroidal surface, the two controls are the poloidal and
toroidal angles introduced in Chapter 2. Giving both angles selects a point
on the surface.

The flux-surface classes add a third input, :math:`s`, to choose which member
of a family of nested surfaces to use. In broad terms:

* one input moves along a curve;
* two inputs move over a surface;
* the project uses a third input to select a surface within a family.

For the main flux-surface API, a call like
:code:`flux_surface.cartesian_position(s, theta, phi)` returns the 3D point
selected by those inputs. The function is a recipe; the output is the point.
Changing :math:`s`, :math:`\theta`, or :math:`\varphi` changes the selected
location or surface. The precise meaning of :math:`s` depends on the supplied
surface data and model; Chapter 4 describes it further.

From a boundary to a volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **surface** is a boundary with no thickness of its own. A **volume** is a
three-dimensional region that occupies space. The inside of a hollow ball,
for example, is a volume enclosed by a surface. In this project, a blanket
layer is a volume between an inner surface and an outer surface. A coil with a
finite cross-section also occupies a volume, while its centerline alone is
only a curve.

The difference matters in computation. A surface mesh covers a boundary with
small connected triangles. A volume mesh fills a region with small connected
3D cells, often tetrahedra. A boundary mesh can describe the outside of a
solid, but it does not by itself say how the inside is divided into material
regions. The later meshing chapters explain these representations in detail.

Shape versus parameterization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **shape** is the collection of points that make up the curve or surface.
The **parameterization** is the rule for which point corresponds to each input
value. These are related, but they are not the same thing.

Take a simple circle of radius 1 centered at the origin. One way to name its
points is by an angle :math:`\alpha`:

.. math::

   x=\cos\alpha,\qquad y=\sin\alpha.

Another way is to use the fraction :math:`u` of one complete trip, with
:math:`\alpha=2\pi u`. Both recipes draw exactly the same circle. They simply
use different inputs to name the points. Even with the same input range, we
could start from a different point or travel in the opposite direction and
still trace the same circle.

The distinction has practical consequences. A point set can be unchanged
while its parameterization changes how quickly the point travels as the
parameter increases. As a result, equal steps in parameter may not give
equally spaced points in physical space. The point density in a sampled mesh
can change even though the intended shape does not. This is one reason to
distinguish a shape from the rule used to sample it.

In general, a parameter is not automatically a distance. It may be an angle,
a fraction of a loop, an index through supplied surfaces, or another chosen
label. A parameter measures physical distance only when the model deliberately
defines it that way. We will use this reminder for :math:`s` in Chapter 4 and
for coil parameters in Chapter 10.

What these ideas mean for this project
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The project uses several kinds of recipes:

.. list-table::
   :header-rows: 1

   * - Object
     - Inputs select
     - Example in the project
   * - Curve
     - One place along a path
     - A coil centerline, through :code:`coil.position(u)`
   * - Surface
     - A point in two surface directions
     - A flux surface, at :code:`(s, theta, phi)`
   * - Surface family
     - A surface and a point on it
     - Nested flux surfaces indexed by :code:`s`
   * - Volume
     - A region with interior, often bounded by surfaces
     - A blanket layer or a finite-size coil
   * - Mesh
     - A finite set of points plus rules connecting them
     - Triangles on a surface or tetrahedra in a volume

A mesh is a computer-friendly approximation to the intended geometry. It is
not the same object as the continuous curve, surface, or volume from which it
was made. Mesh size and quality are part of the modeling choice, not merely a
display setting.

Chapter recap
^^^^^^^^^^^^^

A curve is a path, a surface is a boundary, and a volume is a region that
occupies space. A parameterization is a recipe that turns one or more inputs
into a point on a shape. One parameter typically moves along a curve; two move
over a surface. The same shape can have different parameterizations, so equal
parameter steps do not necessarily mean equal physical distances. In
:code:`jax-sbgeom`, coils, flux surfaces, layers, and meshes are related parts
of this geometry workflow, but each represents a different kind of object.

Check your understanding
^^^^^^^^^^^^^^^^^^^^^^^^

1. Is a coil centerline a curve, a surface, or a volume?
2. What two inputs move a point around one flux surface? What additional input
   selects among nested surfaces?
3. In your own words, how is a shape different from its parameterization?
4. Can two different parameterizations describe the same circle? What might
   still change when the parameterization changes?
5. Does a surface mesh contain the interior of a solid? What kind of mesh
   represents a volume?
6. If a parameter changes from 0 to 1, does that always mean the point moved
   one unit of physical distance? Explain.

**Reader outcome:** Distinguish a shape from the coordinate recipe used to
describe it, and identify whether a project object is a curve, surface,
volume, or mesh.


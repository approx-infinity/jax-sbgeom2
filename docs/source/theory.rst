Theory and geometry: a beginner's guide
=======================================

This guide explains the geometry behind :code:`jax-sbgeom` for readers who
may be new to mathematics. It begins with familiar pictures and examples,
introduces project terms, then explains the mathematics needed to understand
the ideas. Each chapter connects the concepts to project inputs, code, and
checks a user can make.

For practical instructions, see :doc:`flux_surfaces` and :doc:`coils`.

.. contents:: Chapters
   :local:
   :depth: 2

How to use this guide
---------------------

The chapters build on each other, but readers can follow the route that fits
their goal:

* **New to geometry:** Chapters 1–8, then the glossary.
* **Building a blanket or volume mesh:** Chapters 1–9 and 12–14.
* **Working with coils:** Chapters 1–4 and 10–11.
* **Using gradients or optimization:** Chapters 1–7 and 15.
* **Connecting geometry to a physical simulation:** Chapters 1–8 and 14.

No chapter will require readers to memorize formulas. Symbols and units will
be defined where they first appear and collected in the glossary.

Part I — Getting comfortable with geometry
------------------------------------------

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

Part II — How the project describes stellarator surfaces
--------------------------------------------------------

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

Part III — Extending the geometry and adding coils
-------------------------------------------------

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

Part IV — From continuous shapes to usable meshes
-------------------------------------------------

12. Sampling and surface meshes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A parameterized surface can describe infinitely many points, but a computer
graphics tool, mesh generator, or transport code usually needs a finite set
of points and a description of how those points are connected. A surface
mesh provides both.

This chapter explains how the project samples a flux surface, turns nearby
sample points into triangles, and handles periodic directions and toroidal
sectors. It also explains why a mesh is an approximation, how to refine it,
and how to tell whether more samples materially improve the result.

12.1 From a continuous surface to sample points
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A parameterized flux surface is a rule that takes angular coordinates and
returns a three-dimensional position. For a chosen surface label s, we can
write that position as x(s, theta, phi). The angles theta and phi identify
where we are on the surface; they do not themselves represent distances.

To create a finite mesh, the project chooses a list of poloidal angles theta
and toroidal angles phi, evaluates the surface at every pair, and stores the
result as a vertex. A vertex is simply a point in three-dimensional space.
With n_theta poloidal samples and n_phi toroidal samples, one surface has
n_theta times n_phi vertices.

The public surface-meshing routine samples theta uniformly from 0 up to but
not including 2 pi. A full torus similarly samples phi without duplicating
the 2 pi endpoint. For a partial toroidal extent, the start and end angles
are both included. Avoiding a duplicate point at a periodic endpoint keeps
the point list compact; the mesh connectivity handles the closure.

Uniform angular spacing is convenient, but it does not guarantee equal
physical spacing between vertices. A small angular step may correspond to a
longer distance in one part of a shaped surface than another. This is one
reason to inspect the actual mesh rather than relying only on the sample
counts.

12.2 Vertices, edges, and triangles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A mesh consists of vertices and connectivity. Connectivity is a list of
indices telling which vertices make each element. For a triangular surface
mesh, each triangle refers to three vertex indices. The triangle's edges
approximate a small patch of the smooth surface.

The mesher first considers each small quadrilateral formed by neighboring
samples in theta and phi. It splits that quadrilateral into two triangles.
The point coordinates define where the triangles lie; the connectivity
defines which points belong together. This separation lets the same regular
point grid be connected in different ways when a boundary is open or
periodically closed.

For a full toroidal surface with both angular directions periodic, each
theta-phi cell contributes two triangles. Since the endpoints are omitted
from both periodic sample lists, connectivity wraps from the last sample
back to the first in each direction. The resulting count is
2 n_theta n_phi triangles. For a partial toroidal sector, theta still wraps
around, but phi does not: the two toroidal ends are boundaries. Its count is
2 n_theta (n_phi-1) triangles.

The wrap is an instruction in the connectivity, not an extra copy of the
endpoint vertex. A correctly wrapped mesh has no gap in a periodic direction.
For an open sector, the edge at each end is real and remains open unless
another surface or cap is added.

12.3 Triangle orientation and normals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three non-collinear points define a triangle. Their order also defines which
side of the triangle is considered its front. If the vertices are listed in
one order, the triangle normal points one way; reversing the order points it
the other way. This convention follows the right-hand rule.

Consistent orientation matters for rendering, surface integrals, volume
construction, and mesh-processing tools. If neighboring triangles have
inconsistent orientations, the surface may appear to have mixed inside and
outside directions. For a closed boundary, a consistent outward orientation
is normally needed to distinguish the enclosed region.

The mesh function includes an option to orient triangles so their normals
face outward or inward according to its parameterization convention. This is
about the order of triangle vertices. It does not repair an invalid
parameterization, self-intersection, or a surface whose inside and outside
cannot be identified consistently. Inspect computed face normals or use a
mesh viewer that displays orientation when orientation affects downstream
work.

12.4 Periodicity and toroidal extent
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The poloidal coordinate goes around a cross-section and is periodic: theta=0
and theta=2 pi refer to the same angular location. The mesher omits the
duplicate endpoint and joins the final poloidal strip back to the first.

The toroidal coordinate goes around the machine. A full toroidal extent
covers 0 to 2 pi, so the final toroidal strip connects to the first and the
surface is closed in that direction. The project also provides smaller
extents based on field-period symmetry:

* A **full torus** covers the complete 2 pi range.
* A **full field-period module** covers 2 pi/nfp, where nfp is the number of
  field periods in the input geometry.
* A **half module** covers half of that field-period range.

A field-period module is only a repeating portion of the full torus when the
geometry and the intended calculation have that symmetry. It is not itself a
full toroidal closure. The module mesh includes its start and end toroidal
slices as boundary edges, so it can be joined to rotated copies or used with
appropriate symmetry handling. A half module has the same need for correct
boundary treatment.

A partial toroidal mesh can be useful for reducing work, but its open edges
must not be mistaken for a watertight closed surface. If a downstream tool
expects a closed object, the missing end faces or periodic copies must be
handled explicitly. Likewise, multiplying an area or volume from one module
by the number of periods is valid only when the modeled geometry and quantity
really repeat with that symmetry.

12.5 How angular resolution changes the mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Resolution is the number and spacing of sample points. Increasing n_theta
adds more points around the poloidal direction; increasing n_phi adds more
points toroidally. More points usually let the triangles follow the curved
surface more closely, but they also increase memory and computation.

A coarse mesh replaces a curved patch with larger flat triangles. This can
make a rendered surface look faceted and can affect area, normals, enclosed
volume, intersections, and later mesh conversion. A sharp bend or a rapidly
changing feature needs more samples than a nearly flat region of the same
angular size.

The angular representation also has a natural scale of detail. If the source
surface contains high Fourier modes, the sampling must be fine enough to
represent their variation. Too few samples can miss or misrepresent
small-scale shape changes. A mesh cannot recover detail that was lost during
sampling.

Resolution has two distinct roles:

* **Geometric resolution:** how closely the triangles follow the continuous
  surface.
* **Numerical resolution:** how accurately a later calculation based on the
  mesh estimates an area, volume, intersection, or other quantity.

A surface may look smooth at a particular zoom level while its area or volume
is still changing with refinement. Conversely, a quantity may have stabilized
while small local features remain poorly resolved. Check the aspect that
matters to the downstream use.

12.6 Choosing and checking a mesh resolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There is no single sample count that is sufficient for every surface. A
practical approach is to make a sequence of meshes with progressively more
theta and phi samples, then compare the geometry and quantities relevant to
the task.

For example, if a mesh uses n_theta and n_phi samples, a refinement might
increase both counts, or increase the direction where the surface bends or
varies most strongly. Compare:

* the positions of corresponding vertices or the visible surface shape;
* face normals and triangle sizes;
* surface area or enclosed volume, when those quantities are being used;
* minimum distances between nearby parts of the surface;
* whether intersections or narrow gaps appear at higher resolution;
* the stability of any quantity calculated from the mesh.

A useful convergence check asks whether further refinement changes the
result by less than the tolerance required by the application. “The plot
looks smooth” is not a numerical tolerance, and one stable scalar result
does not guarantee that every local region is resolved.

Mesh quality also depends on the shape and parameterization, not just the
number of points. Nearly degenerate triangles can occur when neighboring
vertices are almost collinear or coincide. Very stretched triangles can
reduce the quality of later computations. Inspect the mesh at the same
scale and in the same region where it will be used.

12.7 A practical workflow
^^^^^^^^^^^^^^^^^^^^^^^^^

#. Decide whether the intended object is a full torus, one field-period
   module, a half module, or another open sector.
#. Choose n_theta and n_phi to resolve the geometry and highest relevant
   shape variations.
#. Generate the mesh and verify the number and location of vertices and the
   expected open or wrapped boundaries.
#. Display triangle edges and, when relevant, face normals to check closure,
   orientation, degeneracy, and local resolution.
#. Refine the sample counts and compare the mesh and downstream quantities.
#. If using a module, verify the symmetry assumption and plan how its boundary
   edges will be joined or interpreted downstream.
#. For volume or transport workflows, check watertightness and orientation
   using the requirements of the receiving tool; a single-surface mesh is
   not automatically a closed solid.

12.8 Chapter summary
^^^^^^^^^^^^^^^^^^^^

A surface mesh samples a continuous surface at finitely many angular
locations and connects neighboring points into triangles. The project
samples without duplicating periodic endpoints and closes periodic directions
through connectivity. Full tori wrap in both poloidal and toroidal angles;
field-period modules and partial sectors keep toroidal boundary edges open.

Sample counts control how closely the mesh follows the geometry and how
accurately later calculations can use it. More points cost more resources,
and no fixed resolution is right for every surface. Inspect orientation,
periodic seams, open boundaries, triangle quality, and changes under
refinement before relying on a mesh.

**Reader outcome:** Explain how the project turns angular samples into
vertices and triangles, distinguish full-torus closure from an open
symmetry-sector mesh, and choose a resolution by checking the geometry and
quantities that matter.

13. Layered volumes and tetrahedra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A surface mesh describes a boundary. A volume mesh describes the space inside
a region by dividing it into small three-dimensional cells. This distinction
matters when we want to represent material regions such as plasma, blanket
layers, shields, or coils.

This chapter explains how the project builds a volume mesh from a family of
surfaces, how tetrahedra represent small pieces of volume, and how to check
their orientation and quality. It also describes how named element blocks
connect the mesh to material labels and geometry-conversion workflows.

13.1 From nested surfaces to a region
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose we have several nested surfaces, each sampled at matching values of
theta and phi. These surfaces form layers. The region between one surface
and the next can be divided into small cells by connecting corresponding
angular sample points.

For example, imagine a stack of nested shells. At one pair of neighboring
angles, the four points from the inner and outer surfaces form the corners of
a small three-dimensional cell. In a structured grid, the cell has eight
corners and is hexahedron-like. Its exact shape may be distorted because the
surfaces are curved.

Adding more radial surfaces divides the region into more, thinner layers.
The surfaces do not have to be equally spaced, but their ordering must make
geometric sense: each layer should be in the intended position relative to
its neighbors, without crossing them. As explained in Chapter 9, specifying
ordered s values alone does not guarantee that the resulting surfaces are
nested or intersection-free.

The volume mesher uses a shared angular grid across layers. Points at the
same theta and phi on adjacent surfaces are connected consistently. Matching
grids make it possible to create a structured set of cells; inconsistent
angular conventions or unrelated point orderings would make those connections
join the wrong locations.

13.2 A tetrahedron is a triangular pyramid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A tetrahedron is the three-dimensional counterpart of a triangle. It has four
vertices and four triangular faces. Four points that do not lie in one plane
enclose a small volume, just as three non-collinear points enclose a
triangle.

A curved hexahedron-like cell can be divided into six tetrahedra. This
replaces one larger cell with simpler elements whose geometry is described
by four mesh vertices each. The project uses a fixed six-tetrahedron split
for its structured cells, with neighboring cells sharing faces consistently.
Where the mesh meets the magnetic axis, it uses a special connection from
the axis points to the first sampled surface rather than treating the
collapsed angular grid at the axis as a normal shell.

The result is represented by two arrays:

* **Vertices:** Cartesian coordinates of all mesh points.
* **Connectivity:** four integer indices per tetrahedron, selecting its four
  vertices from the vertex array.

The connectivity contains no material meaning by itself. It only says which
points form each tetrahedron. A separate mapping assigns element indices to
regions or named blocks.

13.3 Understanding the signed volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The volume of a tetrahedron can be calculated from its four vertices. Let the
vertices be a, b, c, and d. A signed-volume formula is

.. math::

   V_{\mathrm{signed}}
   =
   \frac{1}{6}
   (\mathbf{b}-\mathbf{a})\mathbin{\cdot}
   \bigl((\mathbf{c}-\mathbf{a})\times(\mathbf{d}-\mathbf{a})\bigr).

The dot and cross products combine the three edge directions from a. The
absolute value gives the geometric volume. The sign records the order in
which the vertices were listed.

For a simple example, take a=(0,0,0), b=(1,0,0), c=(0,1,0), and d=(0,0,1).
This is a right tetrahedron with volume 1/6 in the chosen cubic units. If two
vertices are exchanged, the same four points enclose the same physical
tetrahedron, but the signed volume changes sign. The shape did not turn
inside out; its connectivity orientation was reversed.

A negative signed volume therefore signals an orientation convention problem
for that element. A positive value is the expected orientation under the
chosen convention. A value near zero means the vertices are almost in one
plane, so the element encloses almost no volume. If coordinates use metres,
the volume unit is cubic metres; after a coordinate conversion, the volume
scales by the cube of that conversion factor.

13.4 Inverted, flat, and poor-quality elements
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Several different defects are often grouped under “bad tetrahedra,” but they
mean different things:

* **Inverted orientation:** the signed volume is negative because the four
  vertex indices are in the opposite order.
* **Degenerate element:** the vertices are coplanar or repeated, so the
  volume is zero or numerically close to zero.
* **Sliver element:** the volume is nonzero but very small compared with the
  element's edge lengths. Such a tetrahedron can be difficult for numerical
  methods even though it is not exactly flat.
* **Overlapping elements:** two tetrahedra occupy some of the same physical
  space. Each element can have positive volume on its own and the overlap
  may still be invalid.
* **Crossed or folded cells:** the layered geometry has warped enough that
  the local connections no longer describe the intended region.

The project's MOAB/Exodus export path checks tetrahedron connectivity and
signed Jacobian. It swaps two vertex indices to correct negative orientation,
then checks a dimensionless quality measure based on the signed Jacobian
divided by the cube of an edge-length scale. It rejects non-finite or nearly
flat elements. This can repair vertex ordering and detect local degeneracy; it
cannot fix crossed surfaces, overlapping cells, or an invalid layer layout.

This distinction is important. Orientation repair changes how an element's
vertices are ordered, not where the vertices are. It is not a geometry
repair.

13.5 How the project builds layered tetrahedra
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The public mesh_tetrahedra routine takes a parameterized surface family,
ordered s values, a toroidal extent, and angular sample counts. It samples
the surface at each requested s on a shared theta-phi grid and returns
vertices and tetrahedral connectivity. At least two s layers are required
to span a region.

If the first s value is zero, the routine treats that layer as including the
axis. Since all poloidal angles collapse to the same axis location, storing
one axis point for every theta would create repeated vertices. The
implementation instead creates axis points indexed by toroidal angle and
uses special tetrahedral wedges to connect the axis to the first ordinary
surface layer. If the first s value is not zero, the mesh spans only between
the provided surface layers; it does not add the central region automatically.

A full toroidal extent wraps cells across the toroidal periodic seam. A
partial extent leaves boundary faces at its toroidal ends, just as partial
surface meshes have open edges. Poloidal cells wrap around because theta is
periodic. A sector mesh therefore needs suitable end-face treatment if a
downstream application expects a watertight region.

Layer spacing controls the number and shape of cells. Adding a surface adds
another radial interval; increasing angular sample counts subdivides each
interval. A very thin layer can create flat or poorly shaped tetrahedra, while
an abrupt change in spacing can create large quality differences between
neighbors. More cells are not automatically better if the surfaces cross or
the spacing creates elements that are too small or distorted.

13.6 Material regions and element blocks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A geometric mesh does not know what its cells are made of. To describe
materials or components, tetrahedra are grouped into named element blocks.
For example, one block might contain all tetrahedra assigned to a blanket
layer, another might contain a shield region, and another might represent
plasma. The mapping is from a block name to a collection of tetrahedron
indices.

Block assignments must match the intended geometry. In the tetrahedral
export interfaces, blocks are checked so that indices are in range, blocks
do not overlap, and every tetrahedron belongs to exactly one block. A
missing or duplicated assignment makes the material partition ambiguous.

The layered blanket mesher can return block mappings for interior, blanket,
divertor, and optional coil elements. The block names and element ranges are
separate from the vertex coordinates and connectivity: changing a name does
not move the geometry, and changing the mesh does not automatically update a
material assignment.

13.7 From tetrahedra to DAGMC or Exodus
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The project supports related but distinct geometry handoff paths. Tetrahedral
meshes can be written through MOAB or Exodus interfaces, with named element
blocks preserved for downstream mesh and material workflows. In the
tetrahedral-to-DAGMC path, the tetrahedral mesh and its block assignment are
used to identify boundary faces: faces shared by two elements in the same
material block are internal and omitted, faces shared across different
blocks become material interfaces, and faces belonging to only one element
are exterior boundaries. Those triangles define the surfaces and material
volumes in the resulting DAGMC model.

The project also has a DAGMC workflow that constructs closed component
surfaces directly from blanket and other geometry meshes. In either route,
the receiving geometry tool depends on correctly closed and consistently
oriented surfaces and correctly assigned materials. A tetrahedral mesh is
not automatically a valid transport model merely because it contains
four-vertex elements.

13.8 Practical checks before using a volume mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before passing a volume mesh to another tool:

#. Confirm the input surfaces are ordered, closed where required, and nested
   throughout the modeled region.
#. Check that adjacent surfaces use matching angular conventions and that
   the first and last layers have the intended meanings.
#. Inspect the tetrahedron signed volumes. Confirm there are no zero-volume,
   nearly flat, or unexpectedly inverted elements.
#. Check for overlaps and self-intersections across the whole mesh; positive
   local signed volumes alone do not prove that cells do not overlap.
#. Inspect the smallest and largest cell sizes and look for abrupt radial
   changes, extreme aspect ratios, or sliver tetrahedra.
#. Verify periodic closure or explicit sector end faces according to the
   receiving tool's requirements.
#. Confirm that every element belongs to exactly one intended material
   block and that block boundaries coincide with the intended interfaces.
#. Recheck units after export. Converting metres to centimetres multiplies
   lengths by 100 and volumes by 100 cubed.
#. When exporting, verify that any orientation correction or quality
   rejection is understood; the correction only reorders vertices.
#. Inspect the exported geometry with the downstream reader or viewer, since
   file creation alone does not prove that the receiving application sees
   the intended regions.

13.9 Chapter summary
^^^^^^^^^^^^^^^^^^^^

A volume mesh fills a region with three-dimensional cells. The project
samples nested surfaces on matching angular grids, connects cells between
layers, and divides structured hexahedron-like cells into tetrahedra. Each
tetrahedron is represented by four vertex indices, and the order of those
indices determines the sign of its signed volume.

Negative orientation can be corrected by reordering vertices, while
near-zero volume indicates a degenerate or poor-quality cell. Neither check
detects every global problem: surfaces may still cross, and tetrahedra may
overlap. Named element blocks assign tetrahedra to material regions, and
export workflows use those blocks to preserve interfaces when converting to
MOAB, Exodus, or DAGMC geometry.

**Reader outcome:** Explain how layered surfaces become tetrahedra, interpret
signed volume and local cell quality, and check geometric closure, material
blocks, and export requirements before using the mesh downstream.

14. From ideal model to trusted geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A geometry can be produced successfully and still be wrong for its intended
use. A file may contain valid numbers but use the wrong units; a surface may
look smooth while crossing itself; a tetrahedral mesh may contain positive
cells but overlap another region; and a result may stop changing under
refinement while the underlying physical model remains inaccurate.

This chapter brings together the earlier ideas into a practical validation
process. Validation means gathering evidence that the inputs, geometric
construction, numerical mesh, and exported model behave as intended. No
single plot, check, or successful file write proves all of these things.

14.1 Four different questions to validate
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

It helps to separate four questions that are often confused:

#. **Are the inputs interpreted correctly?** Check source file, units,
   coordinate conventions, Fourier modes, periodicity, and the meaning of
   each parameter.
#. **Does the continuous geometry make sense?** Check surface shape, normals,
   layer order, closure, and whether the extension represents the intended
   thickness or outer boundary.
#. **Does the sampled mesh represent that geometry adequately?** Check mesh
   resolution, element quality, orientation, intersections, and convergence
   of the quantities that matter.
#. **Does the exported model mean what the downstream tool expects?** Check
   units, open or closed boundaries, material blocks, surface senses, and
   how the receiving application reads the file.

These questions depend on one another. For example, refining a mesh cannot
fix a unit mismatch in the source data, and correct units cannot make
crossing surfaces into a valid volume. Check them in order so that later
results are built on a sound interpretation.

There is also a separate question: does the geometry represent a physically
valid equilibrium or reactor design? Geometry checks can reveal mistakes and
inconsistencies, but physical validation requires appropriate scientific
models, reference data, and expert review.

14.2 Start with the input and conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before looking at a rendered shape, record where the input data came from
and how it is supposed to be interpreted. A reproducible geometry should
identify at least:

* the source file and the equilibrium or design case it represents;
* the coordinate system and length units;
* the definitions and directions of theta and phi;
* the number of field periods and whether the modeled region uses that
  symmetry;
* Fourier mode arrays and their ordering, phase, and sign convention;
* which surface row represents the magnetic axis, LCFS, or an exterior
  layer;
* the extension method and the meaning of its parameters;
* any unit conversion applied during export.

Do not infer units from the size of a plot alone. A device whose coordinates
are in centimetres can look just like the same device represented in metres
when viewed with automatic plot scaling. Compare dimensions with known
lengths from the source or design, and track conversions explicitly.
Downstream formats may use a different unit convention: for example, some
project export paths convert coordinates from metres to centimetres.

The radial-like label s also needs an explicit interpretation. Inside the
input family it may be a normalized surface coordinate. Beyond the LCFS,
Chapter 9 showed that its meaning depends on the extension: for a normal
offset, s-1 is a travel distance in the coordinate units; for Fourier rows
or sampled thickness, s indexes supplied geometry or layers. Do not use one
interpretation for every surface class.

14.3 Inspect the geometry before meshing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Plot several surfaces together, not only the innermost or outermost one.
Use cross-sections at multiple toroidal angles and views of the full torus
or modeled sector. These views help reveal changes that a single projection
can hide.

Check that:

* the magnetic axis and surfaces lie in the expected region and have
  plausible dimensions;
* the LCFS is the intended final plasma boundary;
* successive surfaces appear in the intended order;
* the surface closes in each periodic direction that should be closed;
* normals point consistently to the intended side;
* exterior paths and thicknesses match the selected extension method;
* no layers intersect, pinch, or fold over themselves;
* the toroidal sector has the intended start and end faces.

A plot is a diagnostic, not a proof. A crossing may be hidden behind another
surface, and fine-scale irregularities may be invisible at the displayed
resolution. When the geometry is important, inspect sections and use
numerical checks for distances, intersections, and local derivatives in
addition to visualization.

14.4 Check the mesh as a separate object
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After creating a surface or volume mesh, inspect the actual sampled geometry.
For a triangle mesh, verify that periodic seams are connected only where
they should be, open sector edges remain open, and triangle orientations are
consistent. Look for duplicated or missing faces, very small or stretched
triangles, and unexpected gaps.

For a tetrahedral mesh, examine the signed volumes and cell quality. Negative
signed volume indicates reversed vertex ordering under the chosen convention;
near-zero volume indicates a flat or degenerate cell. Some project export
paths reorder negatively oriented tetrahedra and reject near-flat cells.
That local check does not establish that surfaces are nested, that distinct
cells do not overlap, or that the material interfaces are in the right
places.

Check the mesh boundary as well. A full torus can be periodic and closed,
whereas a field-period module or open sector has end boundaries that need
appropriate joining, capping, or symmetry treatment downstream. A mesh can
be internally consistent and still be incomplete for an application that
expects a watertight volume.

Compare the mesh against the continuous surface at locations between sample
points when possible. This helps identify whether the triangles or tetrahedra
are too coarse to follow a bend or narrow feature. A coarse rendering may
look acceptable while missing a small gap or intersection.

14.5 Refine sampling and check convergence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A numerical result is more credible when it remains stable as the
discretization is refined. Start with a mesh, increase the angular and radial
sampling, and compare the quantities that matter to the application. These
may include surface area, volume, minimum clearance, a field sampled at
specified points, or an integrated quantity.

For a quantity Q, one simple relative-change measure between coarse and fine
calculations is

.. math::

   \epsilon
   =
   \frac{|Q_{\mathrm{fine}}-Q_{\mathrm{coarse}}|}
        {\max(|Q_{\mathrm{fine}}|,Q_{\mathrm{scale}})}.

Here Q_scale is a meaningful nonzero reference scale used when Q is close to
zero. The acceptable change is determined by the purpose of the calculation;
there is no universal tolerance for every model. Record the sample counts,
the measured changes, and the tolerance used to decide whether the result is
stable enough.

When practical, refine one direction at a time. Increasing theta, phi, and
radial layers all at once may show that a result changed but not which
sampling direction caused the change. Compare successive refinements and
also inspect local geometry, because one global number can hide a local
problem. A stable volume does not prove that every small feature is resolved,
and a smooth-looking plot is not a convergence measurement.

Convergence only answers whether the chosen numerical representation
appears stable for the measured quantity. It does not prove that the input
data, extension assumptions, materials, or physical model are correct.

14.6 Validate exported files and material assignments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Export is another modeling step, not just a file-format change. Verify the
receiving file with the application or viewer that will use it. Check its
bounding box and units, number of volumes and surfaces, orientation,
periodic cut treatment, and whether all expected components are present.

For tetrahedral exports with named element blocks, check that each element
belongs to exactly one intended block and that block boundaries align with
the intended material boundaries. For tetrahedron-based DAGMC construction,
faces shared inside one material are omitted from the boundary, faces shared
between materials become interfaces, and singly owned faces become exterior
surfaces. A wrong block assignment can therefore produce a geometrically
plausible but physically mislabeled model.

For direct closed-surface DAGMC workflows, confirm that each component forms
the intended closed volume and that coincident interfaces are represented
consistently. The requirements differ between triangle-surface and
tetrahedron-based handoffs, so identify which export path was used. Creating
a file without an error only proves that the writer completed; it does not
prove that the downstream application interprets the regions as intended.

14.7 Keep geometric validation separate from physical validation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Geometric validation asks whether the coordinates and mesh form the intended
shapes and regions. Physical validation asks whether those shapes and the
models attached to them represent the real device or physical process with
sufficient accuracy.

For example, a stable blanket volume can be geometrically converged while
the source equilibrium is inaccurate. A correctly exported DAGMC model can
still use incorrect material data or omit a physical source. Conversely, a
trusted physical model can be undermined by a mesh with gaps or inverted
cells.

A useful report should state both what was checked and what was not. Keep
the source-data validation, geometric validation, numerical convergence, and
downstream physics validation as distinct pieces of evidence. This makes
limits visible and helps a later reader reproduce the same interpretation.

14.8 A repeatable validation checklist
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Before using geometry in a downstream calculation, record the answers to
these checks:

#. **Source:** Is the input file the intended case, and are required data
   arrays and mode conventions understood?
#. **Units:** Are all coordinates, offsets, currents, and export conversions
   consistent with the expected units?
#. **Coordinates:** Are axis directions, theta and phi conventions, field
   period, and symmetry extent correct?
#. **Surface labels:** Do s values refer to the intended axis, plasma
   surfaces, LCFS, and exterior layers?
#. **Geometry:** Do the surfaces close and remain in the correct order?
   Have folds, crossings, and self-intersections been checked?
#. **Normals:** Do surface and cell orientations agree with the intended
   inside and outside?
#. **Mesh:** Are triangles and tetrahedra nondegenerate and sufficiently
   resolved? Are periodic seams and open boundaries handled correctly?
#. **Convergence:** Do important quantities remain within the chosen
   tolerance under further refinement?
#. **Export:** Does the target application read the intended geometry,
   units, volumes, interfaces, and material blocks?
#. **Scope:** Which physical assumptions and external data sources have not
   been independently validated?

A short validation record can include the input filename or revision,
software version, geometry and extension settings, unit conversions, mesh
counts, convergence comparisons, export path, and inspection results. This
record explains what “trusted” means for the particular use instead of
implying that one universal test has certified the model.

14.9 Chapter summary
^^^^^^^^^^^^^^^^^^^^

Trustworthy geometry requires more than a successful calculation or a
plausible plot. Check the input conventions first, then inspect the continuous
surfaces, the sampled mesh, numerical convergence, and the exported model.
Each stage can introduce a different kind of error, and checks at one stage
do not replace checks at another.

Signed-volume checks can find or correct local tetrahedron orientation;
they do not prove that layers are nested or that cells do not overlap.
Convergence can show that a numerical quantity is stable under refinement;
it does not validate the source equilibrium or physical assumptions.
Documenting these limits makes geometry easier to reproduce and safer to use.

**Reader outcome:** Follow and document a staged validation process for
inputs, surfaces, meshes, convergence, and exported geometry, while keeping
geometric confidence distinct from physical-model validation.

Part V — Differentiation, limits, and reference material
--------------------------------------------------------

15. What “differentiable geometry” means here
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A geometric model maps inputs to shapes and measurements. Inputs may include
Fourier coefficients, coil positions, surface labels, offsets, or other
design parameters. Outputs may include point coordinates, surface areas,
volumes, or a scalar score used to compare designs.

If a small change in an input causes a small, predictable change in an
output, we can describe that relationship with a derivative. A derivative
can tell us which way to change an input to improve an objective, or how
sensitive an output is to a parameter. JAX can calculate many such
derivatives automatically when the computation is expressed through
differentiable JAX operations.

This does not mean every geometry operation has a useful derivative.
Geometry workflows also make discrete choices: which triangle a ray hits,
which side of a clipping boundary a point falls on, or how mesh connectivity
is assembled. Those choices can change abruptly. This chapter explains what
a derivative means, what kinds of geometry calculations can support one,
and where to treat the result with care.

15.1 A derivative as a local sensitivity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose an input parameter is called c and an output quantity is called
L(c). The derivative dL/dc describes how L changes for a very small change
in c near the current design. If dL/dc is positive, a small increase in c
tends to increase L; if it is negative, a small increase tends to decrease
L. The derivative's magnitude indicates how strongly the output responds
per unit change in the input.

For example, imagine changing one Fourier coefficient that controls the
size of a surface bulge. The derivative of a scalar geometric score with
respect to that coefficient tells us how the score responds to a small
change in that bulge. It does not say that the score will keep changing at
the same rate after a large redesign. The relationship can curve, and its
sensitivity can change as the design changes.

When there are many inputs, the collection of derivatives is called a
gradient. It points in the direction of the greatest local increase in a
scalar output, measured in the coordinates used for the inputs. A gradient
is therefore a local guide, not a guarantee that a proposed design change is
safe or globally best.

The units also carry meaning. If L is measured in cubic metres and c is a
length in metres, then dL/dc has units of square metres. Scaling or
nondimensionalizing inputs can make gradients easier to compare when
parameters have very different units or magnitudes.

15.2 How automatic differentiation follows the calculation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A program is a sequence of operations. For example, a Fourier coefficient
is multiplied by a trigonometric function, the resulting cylindrical
coordinates are converted to Cartesian coordinates, and a distance or
volume-related quantity is calculated. JAX can track how changes in the
input flow through those operations using the chain rule.

This process is called automatic differentiation. It computes derivatives
of the implemented calculation. It is different from estimating a derivative
by evaluating the whole calculation twice at nearby inputs and dividing the
difference in outputs by the input difference. Finite differences can be
useful as an independent check, but their accuracy depends on the chosen
step size and numerical precision.

Chapter 4 introduced how the project uses JAX to differentiate a surface
position with respect to theta and phi to obtain tangent directions.
Differentiable geometry uses the same principle in another way: differentiate
a result with respect to a design input, such as a coefficient or a coil
parameter. The first asks how position changes as we move over a shape; the
second asks how a geometric result changes when the model itself changes.

15.3 A small example: adjusting a surface coefficient
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let c be one Fourier coefficient and let x(c) be the Cartesian position of a
surface point that depends on it. Suppose x_target is a desired point and we
define a simple squared-distance objective

.. math::

   L(c)=\frac{1}{2}\left\|\mathbf{x}(c)-\mathbf{x}_{\mathrm{target}}\right\|^2.

The objective is small when the modeled point is near the target. Its
derivative with respect to c tells how a small change in that coefficient
changes the squared distance. A gradient-based optimizer can use this
information to propose a coefficient update that reduces the objective.

This example is intentionally small. A real objective might combine many
points, target a desired surface or volume, penalize excessive curvature, or
include several coils and components. In every case, the gradient is only as
meaningful as the objective, parameterization, and geometry model used to
define it. If the objective rewards a geometric feature that is physically
undesirable, optimization can faithfully improve the wrong thing.

15.4 What kinds of project calculations can be differentiated?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A calculation can usually be differentiated when its output is built from
JAX operations that provide derivatives and when the relevant inputs are
included as differentiable values. In this project, examples include:

* surface position with respect to angles, as used for tangent vectors;
* positions and other smooth geometric expressions with respect to
  continuous coefficients or parameters;
* derived quantities built from differentiable positions, such as local
  tangent-based expressions or a scalar objective, provided the calculation
  remains in differentiable operations;
* fixed-topology mesh vertex coordinates with respect to continuous geometry
  inputs, when connectivity and array shapes stay unchanged.

This is a capability of the computation, not a promise that every public
function has a ready-made gradient interface. In practice, a user defines a
function that takes the chosen design parameters, builds the geometry and
returns a scalar objective, then asks JAX for its gradient. A vector-valued
output has a Jacobian: a table of how each output component changes with
each input component. The derivative tool must match the question being
asked.

A successful gradient calculation also does not prove the geometry is valid.
For example, coordinates can have a derivative even when the resulting
surface has folded or a tetrahedral mesh has invalid cells. Geometric checks
from Chapter 14 remain necessary during optimization.

15.5 Why discrete choices cause difficulty
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some operations change smoothly; others make a selection. A smooth position
map can be differentiated at ordinary points. But if an operation selects
one of several alternatives, a tiny input change can switch which alternative
is used.

Examples include:

* **Mesh connectivity:** the list of vertex indices defining triangles or
  tetrahedra is discrete. Changing the number of samples or the connectivity
  pattern changes the mesh structure rather than smoothly moving its points.
* **Ray hits and nearest features:** the identity of the triangle or surface
  patch hit by a ray, or selected as the nearest one, can switch abruptly at
  boundaries between patches.
* **Clipping and masks:** a point may move from inside a selected region to
  outside it. The Boolean membership changes abruptly at the boundary.
* **Wrapping and modulo operations:** periodic coordinates are mapped back
  into a chosen interval. The represented position may be periodic and
  continuous while the wrapped numerical coordinate jumps at the seam.
* **Piecewise interpolation and bounds:** the active interpolation interval
  can change at a grid knot, and clamping stops an input from moving beyond a
  limit. Values may stay continuous while derivatives change or become zero
  on the clamped side.
* **Conditional algorithms:** different branches may compute different
  formulas. Automatic differentiation generally follows the branch chosen
  for the current inputs; at the branch boundary, a single smooth derivative
  may not exist.

JAX may still return a numerical derivative through some of these operations.
That does not guarantee the derivative describes what happens across a
switch. It can represent the derivative of the currently selected branch or
interpolation interval, while a tiny perturbation in another direction
changes the selection itself.

Mesh vertex coordinates are often differentiable while mesh topology is not.
For example, moving existing vertices with fixed connectivity can give a
useful sensitivity. Asking a gradient to decide how many vertices to create,
which triangles to add, or which material block a cell should enter is a
different, discrete problem.

15.6 Gradients, finite differences, and checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A useful gradient should be checked near difficult geometry. One simple
diagnostic is to compare an automatic derivative with a finite-difference
estimate using a small parameter change. If c is a scalar input, a centered
finite difference is

.. math::

   \frac{L(c+h)-L(c-h)}{2h}.

Here h is a small step. If h is too large, the estimate averages over
nonlinear changes; if it is too small, roundoff can dominate. Agreement over
a reasonable range of step sizes supports the implementation, but it is not
a proof that the model itself is correct. Disagreement can point to a bug,
a branch change, numerical precision limits, or a poorly chosen step.

Also check that the gradient is finite and has a plausible scale and sign.
Perturb the parameter in both positive and negative directions and confirm
that the objective changes locally in the predicted way. Repeat at more
than one design point if the optimization path passes through regions with
different geometry or active constraints.

15.7 Using gradients responsibly in optimization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Gradient-based optimization uses local sensitivities repeatedly to choose
new parameter values. It is effective when the objective and geometry vary
smoothly enough and the gradient points toward useful changes. It can be
misleading when gradients are dominated by mesh artifacts, an abrupt
selection, a singular frame, or a nearly degenerate surface.

During optimization:

* keep the mesh topology fixed where a smooth vertex sensitivity is needed;
* monitor constraints such as minimum clearance, layer ordering, and element
  quality alongside the objective;
* avoid relying on derivatives at clipping boundaries, frame singularities,
  folds, or geometry intersections;
* check a proposed update by evaluating the actual objective and geometry,
  not just by trusting the local linear prediction;
* recheck convergence and physical assumptions for the final design.

Optimization can find a parameter set that improves the specified objective
while violating an unstated engineering requirement. Constraints and
validation criteria must be made explicit.

15.8 Chapter summary
^^^^^^^^^^^^^^^^^^^^

Differentiable geometry means that a small change in a model input can be
related to a small change in a geometric output. JAX applies the chain rule
through the operations used by the project to calculate such sensitivities.
It can differentiate many smooth position-based calculations and fixed-size
outputs, but a derivative belongs to the implemented computation and its
current branch.

Discrete choices such as connectivity, ray hits, masks, and clipping can
change abruptly. Gradients near such transitions may not describe a smooth
change in the overall modeling process. Check gradients against local
perturbations, monitor geometric validity during optimization, and treat
numerical sensitivity as distinct from physical correctness.

**Reader outcome:** Explain a gradient as a local design sensitivity, identify
smooth geometry calculations that can be differentiated, recognize where
discrete decisions limit that interpretation, and check gradients before
using them for optimization.

16. Project map: concepts to code
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This chapter is a guide to finding the parts of jax-sbgeom that correspond to
the ideas in the theory chapters. It is not necessary to read every source
file from beginning to end. Instead, start with the question you want to
answer, find the public object or function that represents it, and then
follow its implementation only as far as needed.

The project has three useful levels of documentation. The theory guide
explains ideas and assumptions in a learning order. The topic guides and
examples show common workflows. The API reference describes the available
objects, inputs, and outputs. Source code answers questions about the exact
implementation. These levels complement one another: an API signature tells
you what to call, while the theory and examples help explain what the result
means.

16.1 The main geometry path
^^^^^^^^^^^^^^^^^^^^^^^^^^

The following map shows a common path from equilibrium input to geometry
outputs. Some workflows branch: coil geometry can be constructed
independently, and a blanket or DAGMC export may use either surface meshes or
tetrahedral meshes.

.. code-block:: text

   VMEC-like HDF5 input or user-supplied Fourier coefficients
                             |
                             v
          FluxSurfaceData + modes + settings
                             |
                             v
             FluxSurface / FluxSurfaceBase
                    |                |
                    |                +--> position, tangents, normals,
                    |                     curvature, coordinate conversion
                    v
           Optional exterior extension
       normal / projected / constant-phi /
            Fourier / distance matrix
                    |
                    v
      Surface meshes or layered tetrahedra
                    |
           +--------+--------------------+
           |                             |
           v                             v
   Plot/analysis/export             Blanket components,
                                   material blocks, DAGMC
   Independent coil path
   Fourier or discrete centerline
               |
               v
       finite-size frame and section
               |
               v
         coil surface/volume mesh
               |
               +--> Biot-Savart segment field

The arrows show conceptual data flow, not a rule that every user must follow
every stage. For example, a user can construct a Fourier coil without loading
a flux surface, and a surface mesh can be created without making a volume
mesh.

16.2 Where the main concepts live
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use these starting points after identifying the concept:

* **Flux-surface data, modes, settings, and positions:** Start in
  :file:`src/jax_sbgeom/flux_surfaces/flux_surfaces_base.py` and the
  :mod:`jax_sbgeom.flux_surfaces` API. The user-facing overview is the
  :doc:`flux_surfaces` guide.
* **Exterior extensions:** Read
  :file:`src/jax_sbgeom/flux_surfaces/flux_surfaces_extended.py` and its
  :mod:`jax_sbgeom.flux_surfaces.flux_surfaces_extended` API page. Chapter 9
  explains what the extension choices mean.
* **Fourier conversion and equal-arclength conversion:** Start in
  :file:`src/jax_sbgeom/flux_surfaces/convert_to_vmec.py` and
  :mod:`jax_sbgeom.flux_surfaces.convert_to_vmec`.
* **Surface and tetrahedral meshing:** Read
  :file:`src/jax_sbgeom/flux_surfaces/flux_surface_meshing.py` and
  :mod:`jax_sbgeom.flux_surfaces.flux_surface_meshing`. Chapters 12–14
  cover mesh construction, volume elements, and validation.
* **Coil paths and finite-size frames:** Start with
  :file:`src/jax_sbgeom/coils/base_coil.py`,
  :file:`src/jax_sbgeom/coils/fourier_coil.py`, and
  :file:`src/jax_sbgeom/coils/discrete_coil.py`. Their public entry points
  are collected in :mod:`jax_sbgeom.coils`; the topic overview is the
  :doc:`coils` guide.
* **Coil surface and volume meshes:** Read
  :file:`src/jax_sbgeom/coils/coil_meshing.py` and
  :mod:`jax_sbgeom.coils.coil_meshing`.
* **Biot–Savart fields:** Start in
  :file:`src/jax_sbgeom/coils/biot_savart.py` and
  :mod:`jax_sbgeom.coils.biot_savart`. Chapter 11 explains the thin-wire
  segment model.
* **Blanket layers and tetrahedral material blocks:** Start in
  :file:`src/jax_sbgeom/interfaces/blanket_creation.py` and
  :mod:`jax_sbgeom.interfaces.blanket_creation`. Chapters 13 and 14 explain
  the mesh and its checks.
* **DAGMC and MOAB conversion:** Read
  :file:`src/jax_sbgeom/interfaces/dagmc_interface.py` and
  :mod:`jax_sbgeom.interfaces.dagmc_interface`.
* **Supporting numerical tools:** Ray tracing and mesh operations are in
  :file:`src/jax_sbgeom/jax_utils/raytracing.py` and
  :file:`src/jax_sbgeom/jax_utils/mesh.py`; spline and numerical routines
  are in :file:`src/jax_sbgeom/jax_utils/splines.py` and
  :file:`src/jax_sbgeom/jax_utils/numerical.py`. The public package is
  :mod:`jax_sbgeom.jax_utils`.

These pointers are starting points, not an exhaustive list of every helper.
Some behavior is split across a public class and internal numerical
functions. If you are trying to understand an output, first locate the
public method that returns it; then search for the internal function it
calls.

16.3 The public packages and their roles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The top-level :mod:`jax_sbgeom` package exposes four main groups:

* :mod:`jax_sbgeom.flux_surfaces` contains flux-surface representations,
  exterior extensions, conversion helpers, and surface and volume meshers.
* :mod:`jax_sbgeom.coils` contains Fourier and discrete coil paths,
  finite-size frames, coil meshing, winding-surface tools, and the
  Biot–Savart module.
* :mod:`jax_sbgeom.interfaces` connects geometry to blanket construction,
  plasma data, MOAB, and DAGMC workflows.
* :mod:`jax_sbgeom.jax_utils` contains supporting numerical tools such as
  ray tracing, splines, optimization helpers, and mesh utilities.

The package exports many common classes and functions from these modules.
When an object is not available at the package level, inspect its
submodule's API page. The API reference is generated from source
documentation, so its descriptions may be shorter or more implementation-
oriented than the explanations in this theory guide.

16.4 Finding the right level of documentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use the documentation in this order when learning or debugging:

#. **Start with the relevant theory chapter.** It defines the geometric
   object, its symbols, units, and assumptions in plain language.
#. **Read the topic guide.** The :doc:`flux_surfaces` page covers the main
   flux-surface workflow; the :doc:`coils` page covers coil representations
   and finite-size coils.
#. **Follow a worked example.** The :doc:`notebooks/example_1_flux_surfaces`
   notebook shows flux surfaces, extensions, and visualization. The
   :doc:`notebooks/example_2_basic_coils` notebook demonstrates coil
   construction and related geometry operations. Examples may require
   external input data or optional visualization packages.
#. **Check the API reference.** Use :doc:`api_reference` and its package
   pages to confirm names, arguments, defaults, and return shapes.
#. **Read the implementation when needed.** Follow the public method into
   the relevant source file when you need exact interpolation, boundary,
   numerical, or export behavior.

This order keeps the source code from becoming the first explanation of a
mathematical idea while still making it available when precise behavior
matters.

16.5 A guided trace through one workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a flux-surface meshing question, a useful trace is:

#. Find how input data becomes coefficients and mode settings in
   :class:`jax_sbgeom.flux_surfaces.FluxSurfaceBase`.
#. Find how the surface evaluates a position at (s, theta, phi) in
   :class:`jax_sbgeom.flux_surfaces.FluxSurface`.
#. If s is beyond the LCFS, identify the extension class and its meaning
   before interpreting the resulting coordinates; Chapter 9 compares the
   choices.
#. Find how angular samples become vertices and connectivity in
   :mod:`jax_sbgeom.flux_surfaces.flux_surface_meshing`.
#. If the mesh is a volume, follow the returned vertex and tetrahedron
   arrays into :mod:`jax_sbgeom.interfaces.blanket_creation` or the
   relevant export routine.
#. Check the corresponding theory chapters for units, periodic closure,
   orientation, and validation limits.

For a coil-field question, trace the coil path through
:class:`jax_sbgeom.coils.FourierCoil` or
:class:`jax_sbgeom.coils.DiscreteCoil`, add a finite-size frame only if a
conductor cross-section is needed, and then inspect
:mod:`jax_sbgeom.coils.biot_savart` for the thin-wire field calculation.
A finite-size coil mesh and a Biot–Savart line-current model are separate
representations; one does not automatically configure the other.

16.6 Separate implementation from modeling conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Not every important modeling choice is decided by source code. Some are
properties of the input data; others are assumptions chosen by the user or
requirements imposed by an external tool.

A useful way to classify each assumption is by where it comes from:

* **Source data** supplies values such as Fourier coefficients, mode arrays,
  and the field-period count. Check these against the source equilibrium or
  design case.
* **The user's modeling choices** include extension method, units, layer
  locations, material labels, and coil currents. Record the settings and
  compare the resulting geometry with the intended design.
* **The project implementation** determines details such as interpolation,
  coordinate conversion, sampling, connectivity, and export behavior. Check
  the public API and corresponding source functions.
* **External tools and formats** impose requirements such as PyMOAB or
  PyDAGMC availability, accepted topology, and file-unit conventions. Check
  the receiving tool's documentation and inspect the exported model.

A source-code default is not a substitute for a physical specification.
Likewise, an input file's values do not explain how this package interprets
their mode ordering or units. A reliable workflow records which conventions
came from the data, which were selected by the user, and which are enforced
by the implementation or export format.

16.7 A practical way to investigate a question
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When an output surprises you, write down four things before changing code:

* **Input:** Which file, coefficients, positions, or parameters produced it?
* **Operation:** Which public class or function was called?
* **Interpretation:** What units, coordinates, periodicity, and conventions
  were assumed?
* **Evidence:** What plot, calculation, source line, or exported-file check
  confirms the behavior?

Then follow the implementation in small steps. Check how input arrays are
created, how the public function transforms them, where sampling or
interpolation occurs, and how output arrays are ordered. This approach often
reveals whether a surprising result comes from source data, a coordinate
convention, a modeling choice, numerical approximation, or an implementation
detail.

16.8 Chapter summary
^^^^^^^^^^^^^^^^^^^^

The codebase follows the same broad path as the geometry workflow: source
data becomes parameterized surfaces or coil curves; optional extensions and
finite-size frames add modeling choices; meshing converts continuous
geometry into finite arrays; and interface modules prepare geometry for
downstream tools.

Use the theory guide to understand meaning and assumptions, the topic guides
and notebooks to see workflows, the API reference to locate names and
arguments, and the source code to confirm exact behavior. Keep source-data
conventions, user choices, project implementation, and external-tool
requirements distinct when diagnosing or documenting a result.

**Reader outcome:** Trace a geometry concept from its mathematical meaning
to the public API, worked example, implementation, and downstream handoff,
while identifying which assumptions come from data, the user, the code, or
another tool.

Glossary and notation
~~~~~~~~~~~~~~~~~~~~

This glossary collects terms and symbols used throughout the guide. A symbol
can have another meaning in another field or software package, so read these
definitions together with the conventions in Appendix B.

Glossary
^^^^^^^^

* **Axis:** The central line of a toroidal device. Here it is the vertical
  z axis; R measures distance from it.
* **Biot–Savart law:** A rule for calculating the magnetic field produced by
  current in a wire by adding the contributions from small wire elements.
* **Cartesian coordinates:** Three perpendicular coordinates (x, y, z)
  used to identify a point in space.
* **Coefficient:** A number that sets the strength of one part of a
  mathematical representation. A Fourier coefficient controls one repeating
  wave in a surface.
* **Connectivity:** The indices that specify which mesh vertices form each
  triangle or tetrahedron.
* **Curvature:** A measure of how quickly a curve or surface bends. A large
  curvature means a tight bend.
* **Derivative:** A measure of how quickly an output changes when an input
  changes. It describes behavior near the value where it is calculated.
* **Field period:** A repeating toroidal section of a stellarator's geometry
  or magnetic configuration. nfp is the number of field periods in one
  complete turn when that symmetry applies.
* **Fourier mode:** A repeating sine or cosine pattern, identified by mode
  numbers that count variation in the poloidal and toroidal directions.
* **Flux surface:** A surface associated with magnetic confinement. The
  project represents its geometry but does not solve the equilibrium that
  produced it.
* **Frame:** A set of directions attached to a point or curve. A coil frame
  carries its cross-sectional directions along its centerline.
* **Gradient:** The collection of derivatives of one scalar output with
  respect to multiple inputs. It describes local sensitivity.
* **Interpolation:** A rule for estimating values between stored samples.
  It fills in the supplied data; it does not recalculate the physics that
  generated those data.
* **Layer:** A three-dimensional region between two surfaces, such as a
  blanket layer between nested boundaries.
* **Last closed flux surface (LCFS):** The outermost modeled closed surface
  of the confined plasma. It is a useful starting boundary for exterior
  geometry, but is not automatically a physical wall.
* **Mesh:** A finite collection of vertices and connected elements used to
  approximate a continuous surface or volume.
* **Mode number:** An integer counting how many times a Fourier pattern
  varies in a chosen angular direction. m counts poloidal variation; n counts
  toroidal variation in field-period units.
* **Normal:** A direction perpendicular to a surface at a point. A unit
  normal has length one; its sign selects one of the two possible sides.
* **Parameter:** An input number that selects a location or controls a
  model. A parameter is not necessarily a physical distance.
* **Poloidal angle:** The angle theta that travels around the small
  cross-section of a torus.
* **Principal curvature:** One of two special bending rates of a smooth
  surface at a point, measured along principal directions.
* **Query point:** A location where a field, distance, or other quantity is
  evaluated.
* **Signed volume:** A volume-like quantity whose magnitude gives an
  element's size and whose sign records the ordering of its vertices.
* **Surface label s:** The parameter selecting a member of a surface family.
  Inside the input family it may be a normalized label or row coordinate;
  beyond the LCFS its meaning depends on the extension method.
* **Tangent:** The instantaneous direction in which a curve or
  parameterized surface proceeds. Its magnitude can also describe distance
  per parameter step.
* **Tetrahedron:** A solid with four vertices and four triangular faces,
  used as a basic element in volume meshes.
* **Toroidal angle:** The angle around the central device axis. The input
  angle varphi and cylindrical position angle phi have distinct roles in the
  standard surface representation.
* **Vector:** A quantity with both magnitude and direction, such as a
  displacement, tangent, normal, or magnetic field.
* **Vertex:** A point stored in a mesh. Connectivity refers to vertices by
  their integer indices.
* **Watertight mesh:** A mesh with no unintended holes or open boundary
  edges. Whether watertightness is required depends on the modeled extent
  and downstream use.

Notation
^^^^^^^^

These symbols recur across chapters. Units follow the input geometry unless
stated otherwise.

* **x, y, z:** Cartesian coordinates. Length units, often metres.
* **R, Z, phi:** Cylindrical position: distance from the axis, height, and
  physical toroidal angle. R and Z have length units; phi is in radians.
* **theta, varphi:** Poloidal and input toroidal angles, in radians.
* **s:** Surface or extension parameter. Its meaning and units depend on the
  surface family and construction.
* **m, n, nfp:** Poloidal mode number, toroidal mode number, and field-period
  count. These are integers.
* **Rmnc, Zmns:** Radial cosine and vertical sine Fourier coefficients.
  Their units follow the geometry length unit.
* **C(s), t(s):** Coil centerline position and unit tangent. C has length
  units; t is dimensionless.
* **e1, e2:** Unit vectors spanning a coil cross-section.
* **I, B, mu0:** Current, magnetic field, and free-space permeability.
  In SI, their units are amperes, tesla, and tesla metres per ampere.
* **q, p_i, Delta_l_i:** Query point, representative segment position, and
  directed segment displacement. Positions and displacement use length units.
* **V_signed:** Signed tetrahedron volume, in cubic length units.

Appendix A. The small amount of mathematics used
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The theory chapters use a small set of mathematical ideas to describe
shapes. This appendix reviews them in plain language. The goal is to
understand what each operation means in the geometry, not to master formal
proofs.

A.1 Numbers and coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **scalar** is one number, such as a length, current, or Fourier
coefficient. A point in three-dimensional space is usually described by
three coordinates. In Cartesian coordinates these are x, y, and z. In
cylindrical coordinates they are R, phi, and Z. A coordinate is measured
relative to an origin, axis, and unit system.

A coordinate alone does not specify a unit. The number 2 could mean two
metres, two centimetres, or two arbitrary model units. Equations make
physical sense only when their units are consistent.

A.2 Vectors, length, and direction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A vector is a list of components representing a direction and a size. The
displacement from point a to point b is b-a. Its length is called the norm
and is written ||b-a||. Dividing a nonzero vector by its length gives a
unit vector: a direction with length one.

Positions, tangents, normals, and magnetic fields are represented as
three-component vectors in this project. The same three numbers can
represent different things, so their meaning depends on context and units.

A.3 Dot product
^^^^^^^^^^^^^^^

The dot product combines two vectors to give a scalar:

.. math::

   \mathbf{a}\mathbin{\cdot}\mathbf{b}
   =a_xb_x+a_yb_y+a_zb_z.

It measures how much the vectors point in the same direction. If the dot
product is zero, the vectors are perpendicular. If both are unit vectors,
the dot product is the cosine of the angle between them. The dot product
appears in projections and signed-volume formulas.

A.4 Cross product
^^^^^^^^^^^^^^^^^

The cross product of two three-dimensional vectors produces a third vector
perpendicular to both. Its length is the area of the parallelogram formed
by the two inputs. Its direction follows the right-hand rule.

.. math::

   \mathbf{a}\times\mathbf{b}
   =
   (a_yb_z-a_zb_y,\;
    a_zb_x-a_xb_z,\;
    a_xb_y-a_yb_x).

Swapping the inputs reverses the result: a cross b is the negative of b
cross a. This explains why changing triangle vertex order reverses its face
normal, and why reversing current direction reverses a Biot–Savart
contribution.

A.5 Angles and repeating functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Angles in the project are measured in radians. One full turn is 2 pi
radians. Sine and cosine are repeating functions whose pattern repeats every
2 pi radians. Fourier representations combine such waves to describe smooth
repeating shapes.

A mode number counts how many wave cycles fit in an angular turn or field
period. A mode's coefficient determines how strongly that wave changes the
shape. Adding modes builds a more detailed surface.

A.6 Functions and interpolation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A function is a rule that takes an input and returns an output. A
parameterized surface maps labels and angles to a point in space. A curve
maps a path parameter to a point.

When a model stores values only at selected surfaces or sample points,
interpolation estimates values between them. Linear interpolation blends
two endpoint values according to the input's position between them.
Interpolation approximates the supplied data; it does not solve the
equilibrium equations again.

A.7 Derivatives and gradients
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A derivative describes the change in an output caused by a very small
change in one input. For a curve, it points in the direction the curve
moves. For a surface, changing theta or varphi while holding other inputs
fixed gives tangent directions. A **partial derivative** means one input
changes while the others stay fixed.

A gradient collects derivatives of one scalar output with respect to
several inputs. It describes sensitivity and can guide optimization.
Automatic differentiation applies the chain rule to program operations. It
differentiates the calculation that was implemented; it does not validate
the underlying model.

A.8 Integrals as accumulated sums
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An integral adds contributions over a curve, surface, or volume. A numerical
mesh approximates an integral by summing contributions from finite pieces.
For example, surface area can be estimated by adding triangle areas, and
volume can be estimated by adding tetrahedron volumes.

Finer pieces often improve an approximation, but refinement should be
checked for convergence. It cannot correct an incorrect input or an invalid
geometric construction.

A.9 Triangle area and tetrahedron volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For two edge vectors a and b of a triangle, half the length of their cross
product is the triangle's area. For a tetrahedron with vertices a, b, c, d,
one sixth of the scalar triple product of its three edges gives its signed
volume:

.. math::

   V_{\mathrm{signed}}
   =
   \frac{1}{6}(\mathbf{b}-\mathbf{a})\mathbin{\cdot}
   \bigl((\mathbf{c}-\mathbf{a})\times(\mathbf{d}-\mathbf{a})\bigr).

The absolute value is the geometric volume; the sign depends on vertex
ordering. This connects vector operations to the mesh-orientation checks in
Chapters 12–14.

Appendix B. Coordinate and sign conventions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This appendix summarizes the conventions used by the guide and points out
where data or another software package may use a different convention.
When converting data, compare conventions explicitly instead of relying on
names alone.

B.1 Cartesian and cylindrical coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Cartesian axes x and y span the horizontal plane, and z is vertical.
Cylindrical coordinates are (R, phi, Z): R is the nonnegative distance
from the z axis, phi is the physical toroidal angle, and Z is height. Their
conversion is

.. math::

   x=R\cos\phi,\qquad y=R\sin\phi,\qquad z=Z.

The guide uses varphi for the input toroidal parameter to distinguish it
from the physical cylindrical angle phi. In the basic flux-surface
representation, phi=varphi. Some exterior extensions can make those angles
differ, so check the selected construction.

B.2 Angles, periodicity, and field periods
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The poloidal angle theta goes around the small cross-section. The toroidal
parameter varphi goes around the large ring. Both are measured in radians
and repeat every 2 pi, subject to the modeled field-period symmetry.

The input setting nfp is the number of field periods in a complete toroidal
turn. A full torus spans 0 to 2 pi. One full field-period module spans
2 pi/nfp, and a half module spans pi/nfp. A module represents a repeated
part only if the source geometry and intended calculation actually have that
symmetry.

Periodic sample grids normally omit a duplicate endpoint and connect the
last sample back to the first. A partial toroidal sector includes both its
start and end samples and retains open boundary faces.

B.3 Fourier phase and coefficient families
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The guide follows the VMEC-like phase convention

.. math::

   \chi_{mn}=m\theta-n\,n_{\mathrm{fp}}\varphi,

with radial position represented by cosine coefficients and vertical
position by sine coefficients:

.. math::

   R(s,\theta,\varphi)=\sum_{m,n}R_{mn}^{c}(s)\cos(\chi_{mn}),\qquad
   Z(s,\theta,\varphi)=\sum_{m,n}Z_{mn}^{s}(s)\sin(\chi_{mn}).

The stored project variables are Rmnc and Zmns. Each coefficient must stay
paired with its mode numbers in the expected order. Other data may use a
different toroidal phase sign, sine or cosine families, mode normalization,
or ordering. Those differences require a consistent conversion of both
coefficients and modes. Renaming an array is not a conversion.

B.4 Surface labels and length units
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Inside a stored flux-surface family, s selects or interpolates between
surface rows. It is not automatically a physical distance. For a straight
normal extension, s-1 is a length in the same units as the input
coordinates. For Fourier exterior rows and distance-matrix extensions, s
indexes the supplied exterior description. Document which interpretation
applies.

Coordinates and offsets inherit their units from the input or construction.
Length, area, and volume scale by one, two, and three powers of a length
conversion. The Biot–Savart implementation uses the SI permeability
constant, so its inputs must use amperes and metres to produce tesla.

B.5 Orientation, normals, and current
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A surface normal has two possible signs. “Outward” means the side chosen as
outside for the modeled region. Cross-product direction depends on input
order, so reversing a parameter direction or triangle connectivity can
reverse orientation. Some constructors can adjust coefficient orientation
to make normals point outward; inspect the result rather than assuming an
external file uses that convention.

Tetrahedron signed volume depends on vertex order. Export routines may
reorder vertices to make elements positively oriented, but this does not
move points or repair intersections.

For coils, the tangent follows increasing coil parameter. Positive current
uses that traversal direction in the Biot–Savart segment sum. Reversing the
path or changing the current sign reverses the field contribution. State
both current sign and path orientation when comparing results.

Appendix C. Input-data checklist
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This checklist covers the VMEC-like HDF5 input read by
:class:`jax_sbgeom.flux_surfaces.FluxSurfaceBase`. The project guide
recommends NetCDF-4/HDF5 input. A classic NetCDF file may need conversion
before an HDF5 reader can open it. The loader expects the following values:

* :code:`rmnc`: radial cosine Fourier coefficients, with one row per stored
  surface and one column per mode;
* :code:`zmns`: vertical sine Fourier coefficients, with the same shape and
  matching mode order as :code:`rmnc`;
* :code:`mpol`: maximum poloidal mode setting in the VMEC-like file; the
  loader subtracts one when forming its internal setting;
* :code:`ntor`: maximum toroidal mode number;
* :code:`nfp`: number of field periods;
* :code:`xm`: poloidal mode number associated with each coefficient column;
* :code:`xn`: toroidal mode number associated with each coefficient column,
  using the field-period convention expected by the loader.

The loader checks that the generated mode vectors match :code:`xm` and
:code:`xn`. A mismatch usually means the settings, coefficient order,
symmetry, or Fourier conventions do not agree. Do not bypass that check
without first identifying the difference.

Before loading or constructing a surface, confirm:

#. **File and case:** Is this the intended equilibrium or design, and is the
   file complete and readable as HDF5/NetCDF-4?
#. **Array shape:** Do :code:`rmnc` and :code:`zmns` have matching surface
   and mode dimensions? Do those dimensions agree with the mode arrays?
#. **Mode ordering:** Does each coefficient column correspond to the mode at
   the same index in :code:`xm` and :code:`xn`?
#. **Settings:** Are :code:`mpol`, :code:`ntor`, and :code:`nfp`
   consistent with this dataset rather than copied from another case?
#. **Surface rows:** Which row represents the magnetic axis, interior
   surfaces, and LCFS? Is the final row actually the intended LCFS?
#. **Units:** What length unit do the Fourier coefficients use? Are offsets
   and imported mesh coordinates expressed consistently?
#. **Angles and signs:** Do the source toroidal phase, angle directions,
   sine/cosine choices, and normal orientation match the project convention?
#. **Symmetry:** Does the requested full torus, field-period module, or half
   module agree with the geometry and planned calculation?
#. **Provenance:** Record the equilibrium code and settings, file conversion
   steps, and any preprocessing applied.

Successful loading confirms that required variables and internal shape and
mode checks passed. It does not prove that the equilibrium is physically
correct, that the units are what you intended, or that the final input row is
the desired LCFS.

Appendix D. Further reading
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The resources below extend explanations from this guide. Start with the
project guides and API pages for software behavior; use the external
references for the underlying physics, geometry, and numerical methods.

* **VMEC and three-dimensional equilibria:** S. P. Hirshman and J. C.
  Whitson, “Steepest-descent moment method for three-dimensional
  magnetohydrodynamic equilibria,” *Physics of Fluids*, 26, 3553–3568
  (1983), `doi:10.1063/1.864116 <https://doi.org/10.1063/1.864116>`_.
  This foundational paper describes the equilibrium method behind
  VMEC-like data.
* **Automatic differentiation in JAX:** The official
  `JAX automatic differentiation guide <https://docs.jax.dev/en/latest/automatic-differentiation.html>`_
  introduces gradients and Jacobians and demonstrates checking derivatives
  with finite differences. The
  `advanced autodiff guide <https://docs.jax.dev/en/latest/advanced_autodiff.html>`_
  discusses forward and reverse modes and custom derivative rules.
* **Rotation-minimizing frames:** W. Wang, B. Jüttler, D. Zheng, and Y. Liu,
  “Computation of Rotation Minimizing Frames,” *ACM Transactions on
  Graphics*, 27(1), Article 2 (2008),
  `doi:10.1145/1330511.1330513 <https://doi.org/10.1145/1330511.1330513>`_.
  This paper develops frame-transport methods for curves and swept surfaces.
* **Magnetic field from current:** OpenStax, *University Physics, Volume 2*,
  Section 12.1, `The Biot–Savart Law <https://openstax.org/books/university-physics-volume-2/pages/12-1-the-biot-savart-law>`_.
  This free textbook section introduces the current element, field
  direction, and integral form.
* **DAGMC geometry:** The
  `DAGMC documentation <https://svalinn.github.io/DAGMC/>`_ explains the
  toolkit and its role in Monte Carlo particle transport. Its
  `developer theory guide <https://svalinn.github.io/DAGMC/contribute/devtheory.html>`_
  gives a deeper account of the geometry representation.
* **Project-specific behavior:** Continue with :doc:`flux_surfaces`,
  :doc:`coils`, :doc:`examples`, and :doc:`api_reference`. These explain
  how this project uses surface data, coils, meshing, and external tools.
  External references do not replace checking the input conventions and
  implementation behavior described in this guide.
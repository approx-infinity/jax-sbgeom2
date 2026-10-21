Part V — Differentiation, limits, and reference material
--------------------------------------------------------

.. contents:: Differentiation and references: Chapters 15–16
   :local:
   :depth: 2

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
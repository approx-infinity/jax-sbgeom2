16. Mathematical map of the implementation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Implementation map: Chapter 16
   :local:
   :depth: 2

The previous chapters developed mathematical tools and connected them to
stellarator geometry. This final chapter gives a route through the code so
readers can follow an input from its stored representation to a surface,
mesh, coil field, or exported geometry. It is a map rather than a substitute
for API documentation: function signatures and implementation details can
change, while the mathematical questions—what is the input, what map is
computed, and under which assumptions—is the more durable guide.

The main conceptual layers
^^^^^^^^^^^^^^^^^^^^^^^^^^

Most workflows can be understood in four layers:

#. **Representation:** store a surface, curve, coefficient family, or mesh
   using arrays and settings.
#. **Evaluation:** map parameters such as :math:`(s,\theta,\phi)` or :math:`s` to
   physical positions.
#. **Geometric operations:** compute derivatives, normals, curvature,
   interpolation, offsets, integrals, or connectivity.
#. **Application or export:** create a blanket or coil mesh, calculate a
   field, or pass a geometry to another tool.

Each layer answers a different question. A coefficient array describes a
representation, not a mesh. A surface evaluator gives positions, not
necessarily a valid equilibrium. A mesh routine creates discrete
connectivity, not proof that the mesh is accurate or physically appropriate.
Keeping the layers separate makes it easier to locate assumptions and
diagnose errors.

Surface data to a physical point
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The core VMEC-like surface data model is in
:mod:`jax_sbgeom.flux_surfaces.flux_surfaces_base`. It contains settings for
the mode limits and field-period count, explicit mode vectors, and
coefficient arrays such as ``Rmnc`` and ``Zmns``. A constructor can create
objects from arrays or read VMEC-type HDF5 data. The mode vectors are
important: a coefficient is meaningful only together with its paired
:math:`(m,n)` mode and the phase convention.

The direct geometric calculation follows Chapter 6. It sums the radial
cosine and vertical sine series, forms the cylindrical representation
:math:`(R,Z,\phi)`, and converts it to Cartesian coordinates
:math:`(R\cos\phi,R\sin\phi,Z)`. This is the representation-to-position map.
When a family contains multiple supplied surfaces, the interpolated
evaluator interpolates coefficient values in the radial-like argument and
then evaluates the angular series. As Chapters 7 and 8 explain, that
argument may be a normalized coordinate or a surface-row parameter; its
meaning comes from the source data and API use.

For a first code-reading pass, locate the data/settings classes, mode-vector
construction, HDF5 loading, direct cylindrical evaluation, and Cartesian
conversion in the base module. Then compare each line of the evaluator with
the series equation in Chapter 6. Verify the phase sign and field-period
factor before interpreting any coefficient values.

Derivatives, normals, and curvature
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Surface derivatives are built from the Cartesian position map. The base
surface implementation uses JAX differentiation utilities to obtain
:math:`\mathbf{x}_\theta` and :math:`\mathbf{x}_\phi`; it then forms an oriented
cross product for the normal direction. Curvature routines also use second
derivatives and the first and second fundamental forms. Chapter 14 explains
what automatic differentiation provides and why a small cross product or
poorly conditioned metric can still make the result unreliable.

The extended-surface implementations live in
:mod:`jax_sbgeom.flux_surfaces.flux_surfaces_extended`. They include
different constructions beyond the LCFS: full normal extension,
coordinate-constrained or projected variants, distance-matrix extensions,
and Fourier-extended surfaces. These classes may share a common interface,
but they encode different geometric assumptions. Follow the specific class
and its position function before applying the constant-normal formulas from
Chapter 10.

Conversions and interpolation are collected in
:mod:`jax_sbgeom.flux_surfaces.convert_to_vmec`. That module includes changes
of Fourier settings, equal-arclength conversion, and creation of Fourier
representations from sampled geometry. Conversion generally samples or
reorganizes data; it should be understood as an approximation or
representation change, not a claim that the new data are an exact copy of
the continuous source.

From a surface map to a mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Surface and volume meshing are implemented in
:mod:`jax_sbgeom.flux_surfaces.flux_surface_meshing`. A mesh workflow has
two conceptually separate outputs:

* **Points:** sample the parameterized geometry at selected radial and
  angular coordinates.
* **Connectivity:** decide which point indices form triangles, quads, or
  tetrahedra, including periodic wrapping and axis treatment.

The surface point map is continuous in its parameters when the represented
geometry is smooth. The sampling grid is a finite choice. Connectivity is
discrete: changing a resolution or toroidal extent changes which elements
exist, even if nearby vertex coordinates vary smoothly. The tetrahedral
routine uses structured connectivity patterns, splits layer blocks into
tetrahedra, and handles the axis connection separately. The output's
validity therefore depends on both the point positions and the combinatorial
pattern, as described in Chapter 13.

The project also provides surface meshes and watertight layered meshes. To
trace one, identify where the vertex grid is generated, where the
connectivity pattern is selected, and how orientation is set. Then inspect
periodic seam and open-sector behavior. A sector with cut planes is not a
closed surface unless those boundaries are connected or capped as part of
the intended model.

Coil representation to finite-size geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Coil representations live under :mod:`jax_sbgeom.coils`. A
:code:`DiscreteCoil` stores sampled points; a :code:`FourierCoil` evaluates
periodic Cartesian coordinate series. Both expose position and tangent
operations through the coil interface. The Fourier representation gives
smooth derivatives of its finite series; a discrete representation depends
on its interpolation and tangent rules.

Finite-size behavior is organized around frame methods in
:mod:`jax_sbgeom.coils.base_coil`. The centerline position and tangent are
combined with a selected frame rule—centroid, Frenet, rotation-minimizing,
or precomputed radial vectors—to construct the cross-section directions.
Those directions and the supplied widths produce cross-section vertices.
The coil meshing code then connects the sampled sections into a surface
representation. Follow the frame method as well as the centerline: a frame
change can alter a noncircular conductor even when the centerline stays
fixed.

Coil sampling, frame sampling, cross-section resolution, and mesh
connectivity are separate numerical decisions. Increasing one does not
automatically refine the others. Chapters 11 and 13 provide the local
regularity, closure, element orientation, and clearance checks to apply.

Coil geometry to magnetic field
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The line-current field implementation is in
:mod:`jax_sbgeom.coils.biot_savart`. Its public calculation accepts segment
currents, positions, displacement vectors, and query points. It evaluates a
point-element Biot–Savart contribution for each segment and sums the
contributions. The module marks this implementation experimental, so users
should treat it as a numerical line-filament calculation and validate its
resolution and near-wire behavior for their application.

This field path uses coil samples and segment vectors; it does not integrate
the current distribution over a finite-size coil mesh. A finite-size mesh
created by the coil mesher is geometric output and does not automatically
change the physical source model. Before following a field calculation,
check current orientation, segment closure, units, segment source-point
convention, and query distance from the filament.

Application and export layers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Higher-level geometry workflows appear in :mod:`jax_sbgeom.interfaces` and
the flux-surface utility modules. These connect geometry to blanket
construction, plasma boundaries, coil-winding surfaces, or downstream
transport geometry. At this layer, assumptions can include selected LCFS,
clearance or thickness maps, field-period extent, material or region
identifiers, and export requirements. Read these as application rules on
top of the geometric representations, not as consequences of the Fourier
equations alone.

A useful tracing question is: which earlier output is treated as trusted
input here? For example, a blanket workflow may assume the surface
extension and thickness field are already meaningful; a DAGMC export may
assume the mesh is closed and consistently oriented. The application layer
can preserve assumptions from earlier layers, but it cannot silently
validate all of them.

Continuous operations and discrete choices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following classification is a guide, not an exhaustive statement about
every implementation path:

* **Usually smooth for valid inputs:** finite Fourier evaluation, Cartesian
  coordinate conversion, cross products, fixed-topology point motion, and
  many derivatives of these maps.
* **Piecewise smooth:** coefficient interpolation between surface rows,
  piecewise splines, clamping, conditional extension formulas, and some
  frame or nearest-point procedures.
* **Discrete:** selecting a mode limit, sample count, mesh connectivity,
  toroidal extent, triangulation, tetrahedral split, clipping decision, or
  adding/removing mesh elements.
* **Singular or ill-conditioned at special inputs:** normalization of a
  zero vector, surface normals at rank loss, inverse metric calculations at
  degeneracy, curvature near singular charts, and a filament field at its
  source curve.

JAX differentiates supported operations along the executed computational
path. A fixed mesh's vertices can move differentiably while its connectivity
stays fixed; selecting a different connectivity is a separate discrete
event. Similarly, coefficient interpolation can have a derivative inside
an interval but not a unique derivative at a knot. This classification
helps identify which design sensitivities have ordinary mathematical
meaning and which are conditional or piecewise.

End-to-end trace: surface data to tetrahedral mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider building a tetrahedral mesh from a VMEC-like surface family:

#. **Load representation:** read coefficients and settings; verify units,
   mode ordering, field-period count, and which rows are present.
#. **Choose labels:** select the radial-like layer values and establish
   whether they mean row fractions or normalized flux coordinates.
#. **Evaluate positions:** at each selected :math:`(s,\theta,\phi)`, evaluate
   the Fourier series and convert cylindrical coordinates to Cartesian.
#. **Choose extent and grids:** select angular resolution and toroidal
   sector. Endpoint conventions determine whether seams are wrapped or left
   as boundaries.
#. **Construct connectivity:** assign surface and volume element indices;
   split structured cells into tetrahedra and handle axis elements if
   included.
#. **Validate:** check signed cell volumes, interface conformity, seam
   wrapping, element quality, surface separation, and convergence under
   refinement.
#. **Export or consume:** apply the target tool's units, orientation,
   material, and topology requirements, then validate the exported result.

The first three steps primarily evaluate or approximate geometry. Grid and
connectivity selection are discrete. Validation examines the combined
geometric and topological result. Export introduces another representation
boundary where units and conventions must be checked again. This trace
shows why a mesh that visually resembles the source surface is not enough
evidence of correctness.

Worked source trace: coefficient arrays to a tetrahedral layer
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use a single geometry question to connect the chapters and modules: given a
surface-family object, what steps produce a tetrahedral region between two
selected surfaces, and which checks support trusting that region?

#. **Establish the data meaning.** Inspect the settings and coefficient
   arrays in :mod:`jax_sbgeom.flux_surfaces.flux_surfaces_base`. Confirm the
   radial-like labels, mode vectors, phase convention, field periods, units,
   and whether requested values select rows or interpolate between them.
   This is the Chapter 6–8 question of representation and data provenance.
#. **Evaluate the boundary surfaces.** Trace the cylindrical Fourier
   evaluation and Cartesian conversion. At selected angular points, compare
   positions and periodic repeats. This checks the map, not equilibrium
   force balance.
#. **Check geometric regularity.** Obtain or independently compare first
   derivatives, then inspect tangent cross-product norms and signed
   orientation over both boundaries. Near-zero values signal a chart or
   sampling problem before a volume mesh is constructed.
#. **Choose sampling deliberately.** Select angular grids fine enough for
   both the retained mode range and the downstream accuracy target. A
   duplicated periodic endpoint and a wrapped endpoint produce different
   indexing schemes; select one consistently.
#. **Trace the connectivity builder.** In
   :mod:`jax_sbgeom.flux_surfaces.flux_surface_meshing`, follow how surface
   indices become layer cells and how each cell is split into tetrahedra.
   Confirm neighboring layers share the intended interface vertices and
   faces, and determine how the axis and toroidal seam are handled.
#. **Validate independently.** Compute signed tetrahedral volumes, check
   face incidence and interface conformity, inspect quality and minimum
   layer thickness, and compare summed mesh volume with a separate
   parameter-space or boundary-based integration. Refine angular and radial
   sampling separately.
#. **Check the export boundary.** Follow unit conversion, orientation,
   region identifiers, and format-specific requirements through the
   application interface. Re-import or validate with the downstream tool
   when possible.

At every step, distinguish the mathematical object from its representation.
The coefficient family is a finite spectral representation; the evaluated
boundary is a continuous map defined by that representation; angular samples
are point approximations; connectivity is a discrete topological choice;
tetrahedra are a piecewise-linear volume approximation; exported geometry
is another encoded representation. Error can enter at each transition.

This trace also provides a useful debugging strategy. If the boundary
coordinates are already wrong, inspect conventions and evaluation. If
coordinates are right but normals are unstable, inspect derivatives and
regularity. If the boundary is right but the mesh has negative cells,
inspect vertex ordering and tetrahedral splits. If the mesh is sound but the
downstream geometry is wrong, inspect units and export conventions. A
layered diagnosis avoids changing sampling, connectivity, and file settings
all at once.

How to read an implementation alongside the equations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When opening a function, use this sequence:

#. Identify the mathematical input and output objects, including units and
   coordinate spaces.
#. Find the representation equation or algorithm the function is meant to
   implement.
#. Trace shapes and indices: which dimensions correspond to surfaces, modes,
   angular samples, coils, or query points?
#. Check orientation and sign conventions at cross products, determinants,
   current directions, and periodic wraps.
#. Mark interpolation, normalization, clipping, and branch operations that
   affect smoothness or conditioning.
#. Separate point generation from connectivity and separate the physical
   model from numerical approximation.
#. Identify what the function assumes its inputs already satisfy and what it
   actually validates.
#. Compare the result against an analytic case, invariant, independent
   method, or refinement study appropriate to that operation.

An implementation can clarify how a formula is evaluated, but one should
not infer a theorem from the fact that code returns an array. For example,
normalizing a cross product does not prove it is nonzero; producing a closed
cell list does not prove the cells are nondegenerate; and using AD does not
prove that the function is differentiable at every input.

Code navigation by mathematical topic
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following map gives starting points for further reading:

.. list-table:: Mathematical topics and implementation starting points
   :header-rows: 1
   :widths: 28 42 30

   * - Topic
     - Starting point
     - Main questions
   * - Fourier flux surfaces
     - :mod:`jax_sbgeom.flux_surfaces.flux_surfaces_base`
     - What is the phase, mode order, and coordinate conversion?
   * - Surface extensions
     - :mod:`jax_sbgeom.flux_surfaces.flux_surfaces_extended`
     - Which direction or constraint defines the extension?
   * - Fourier conversion and interpolation
     - :mod:`jax_sbgeom.flux_surfaces.convert_to_vmec`
     - Is this interpolation, resampling, truncation, or fitting?
   * - Surface and volume meshes
     - :mod:`jax_sbgeom.flux_surfaces.flux_surface_meshing`
     - How are points and connectivity generated and oriented?
   * - Coil centerlines and frames
     - :mod:`jax_sbgeom.coils.base_coil`, :mod:`jax_sbgeom.coils.fourier_coil`, :mod:`jax_sbgeom.coils.discrete_coil`
     - Which parameter and frame convention define the finite coil?
   * - Coil field
     - :mod:`jax_sbgeom.coils.biot_savart`
     - What segment quadrature and source model are used?
   * - Geometry application workflows
     - :mod:`jax_sbgeom.interfaces`
     - Which physical and export assumptions enter at the application layer?
   * - Numerical helpers
     - :mod:`jax_sbgeom.jax_utils`
     - Which interpolation, quadrature, mesh, or vectorization rule is applied?

The API reference documents exposed functions and classes. This advanced
chapter explains how to interpret their mathematics; the practical topic
pages explain how to use them in workflows. Reading all three together
provides a stronger understanding than relying on any one source alone.

Final perspective
^^^^^^^^^^^^^^^^^

The project turns compact mathematical representations into geometric and
numerical objects through a chain of transformations. Each transformation
has a domain, units, smoothness assumptions, and error sources. Coefficients
define surfaces; derivatives describe local geometry; interpolation and
conversion approximate unsupplied data; meshes encode discrete topology;
and field calculations apply a chosen physical source model. Understanding
that chain makes it possible to ask not only “Which function should I call?”
but also “What mathematical object does this result represent, and what
evidence supports using it?”

That question is the central habit developed across this guide. Equations
explain the intended mathematics, code explains the implemented procedure,
and validation evidence explains how much confidence to place in a result.


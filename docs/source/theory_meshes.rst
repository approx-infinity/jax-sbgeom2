Part IV — From continuous shapes to usable meshes
-------------------------------------------------

.. contents:: Meshes and trusted geometry: Chapters 12–14
   :local:
   :depth: 2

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


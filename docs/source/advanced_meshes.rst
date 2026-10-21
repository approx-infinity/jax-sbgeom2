Part IV — Discretization, differentiation, and trust
----------------------------------------------------

.. contents:: Meshes: Chapter 13
   :local:
   :depth: 2

13. Meshes as geometric and topological objects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A mesh replaces a continuous geometric object with a finite collection of
simple pieces. To understand what a mesh represents, we must track two
different kinds of information: **geometry**, the locations of its points,
and **topology**, the rules that say which points are connected. A visually
plausible point cloud is not yet a mesh; connectivity and orientation decide
which surfaces and volumes those points bound.

This chapter develops the language of simplicial meshes, derives signed area
and volume measures, and explains consistency across cells and interfaces.
It also distinguishes topological validity from element quality and from
fidelity to the source geometry.

Vertices, connectivity, and geometric realization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A mesh begins with a set of **vertices** :math:`\mathbf{p}_i\in\mathbb{R}^3`.
Connectivity arrays identify which vertex indices form each edge, face, or
cell. For example, a triangle may be stored as the ordered index triple
:math:`(i,j,k)`, meaning its vertices are :math:`\mathbf{p}_i,\mathbf{p}_j,\mathbf{p}_k`.
A tetrahedron is stored as an ordered quadruple. The indices are not merely
storage details: they determine which elements share boundaries and how
orientation is assigned.

A **simplicial mesh** is built from simplices: vertices, line segments,
triangles, and tetrahedra. Each higher-dimensional simplex is determined by
its vertices and the straight edges between them. In a triangle mesh, faces
are planar triangles; in a tetrahedral mesh, cells are straight-sided
tetrahedra. Curved source geometry is approximated by these flat pieces.

The connectivity structure is often viewed as a simplicial complex. In
addition to listing elements, it must obey consistency rules: the
intersection of two elements should be empty or a shared lower-dimensional
face, and shared faces should use the same vertex identities. If two cells
use distinct vertex indices at the same coordinates, they may appear to
touch geometrically while remaining disconnected topologically. That
duplicate-node situation can create cracks or nonconforming interfaces.

Geometry and topology can fail independently. A valid connectivity graph can
be paired with bad vertex positions that invert or collapse cells. Good
vertex positions can be paired with invalid connectivity that leaves holes,
creates nonmanifold edges, or connects the wrong regions. Both data sets
must be checked.

The mesh can be described abstractly before coordinates are assigned. The
abstract mesh records which vertex indices make each edge, which edges make
each face, and which faces bound each cell. Assigning physical coordinates
to its vertices is called a **geometric realization**. The same abstract
mesh can be realized as a small object, a large object, or a badly distorted
one; its topology remains unchanged until connectivity changes.

Orientation of triangles and signed area
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An ordered triangle :math:`(\mathbf{p}_0,\mathbf{p}_1,\mathbf{p}_2)` has an
oriented area vector

.. math::

   \mathbf{a}=\frac{1}{2}
      (\mathbf{p}_1-\mathbf{p}_0)\times
      (\mathbf{p}_2-\mathbf{p}_0).

Its magnitude :math:`\|\mathbf{a}\|` is the triangle's area, and its direction
is the unit normal determined by the vertex order. Swapping two vertices
reverses the normal but leaves the unsigned area unchanged. Consistent
triangle orientation allows neighboring faces to form a coherent oriented
surface and supports outward-normal, flux, and signed-volume calculations.

For a curved parameterized surface, a triangle mesh approximates the map by
connecting sampled points with chords. Refining the sampling generally
improves this piecewise-planar approximation, but convergence depends on
surface curvature, parameterization quality, and the placement of points.
A regular parametric grid does not automatically produce uniformly shaped
triangles in physical space; the surface metric from Chapter 4 describes how
parameter spacing is stretched.

Orientation of tetrahedra and signed volume
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For an ordered tetrahedron with vertices :math:`\mathbf{p}_0,\mathbf{p}_1, \mathbf{p}_2,\mathbf{p}_3`, its signed volume is

.. math::

   V_s=\frac{1}{6}\det\begin{bmatrix}
      \mathbf{p}_1-\mathbf{p}_0 &
      \mathbf{p}_2-\mathbf{p}_0 &
      \mathbf{p}_3-\mathbf{p}_0
   \end{bmatrix}.

The absolute value :math:`|V_s|` is the physical volume of a nondegenerate
tetrahedron. The sign records orientation according to the chosen vertex
ordering. A negative sign is not negative physical volume, but in a mesh
where all cells are expected to share an orientation, an unexpected sign
often signals an inverted element or inconsistent connectivity.

If the determinant is zero, the four vertices lie in one plane or otherwise
fail to span a three-dimensional volume. A very small determinant means the
cell is nearly flat and often numerically ill-conditioned. The determinant
has units of length cubed, so absolute degeneracy thresholds should scale
with the model's characteristic size rather than be copied blindly between
unit systems.

Worked determinant check
^^^^^^^^^^^^^^^^^^^^^^^^

Take the unit tetrahedron with vertices
:math:`\mathbf{p}_0=(0,0,0)`, :math:`\mathbf{p}_1=(1,0,0)`,
:math:`\mathbf{p}_2=(0,1,0)`, and :math:`\mathbf{p}_3=(0,0,1)`. The edge matrix is
the identity, so :math:`V_s=1/6`. Swapping :math:`\mathbf{p}_1` and
:math:`\mathbf{p}_2` changes the determinant to :math:`-1`, giving the same
physical volume but reversed orientation. Moving :math:`\mathbf{p}_3` into the
plane :math:`z=0` makes the determinant zero and collapses the tetrahedron.

This simple example underlies signed-Jacobian checks in a volume mesh.
Orientation should be consistent with the intended order of cells and with
the boundary-face normals. Taking absolute values can be useful for summing
unsigned volumes, but it hides the distinction between valid and inverted
cells; preserve signs during validation.

Structured surface grids and tetrahedralization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Flux surfaces are often sampled on a structured grid in :math:`(s,\theta,\phi)`.
Adjacent points form quadrilateral surface patches or hexahedral blocks
between neighboring radial layers. These blocks can be split into
tetrahedra, producing a simplicial volume mesh compatible with many
geometric and transport tools.

The split of each block must be consistent across neighbors. If neighboring
hexahedra choose incompatible diagonals on their shared quadrilateral face,
one side may represent that face with a different triangulation. The mesh
then contains a hanging or mismatched face even if the outer vertices
coincide. A globally consistent tetrahedralization pattern avoids such
cracks.

The project's tetrahedral connectivity code separates creation of vertex
coordinates from creation of tetrahedron index tuples. Its structured layer
cells are divided into six tetrahedra, with separate connectivity logic for
the axis connection and for open or periodic extents. This separation is
useful for reusing topology patterns, but it means that a connectivity bug
and a coordinate-map bug must be diagnosed separately. The actual oriented
volumes still depend on the generated point positions.

At the magnetic axis, angular coordinates can collapse, so the first
structured layer cannot always be treated as an ordinary shell of
hexahedra. A mesh may instead connect an axis representation to the first
surface with wedge-like or tetrahedral cells. Those cells have their own
orientation and quality constraints. Periodic seams also need consistent
index wrapping so the final angular strip connects to the first without
duplicating or omitting a face.

Conformity across interfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two adjacent volume regions are **conforming** when they share the same
interface triangulation: the same geometric faces with the same vertex
identity or an explicitly matched interface map. Conformity ensures that
there are no gaps or overlaps at the interface and that neighboring cells
agree on the boundary representation.

A common failure is a T-junction: one mesh has a vertex partway along an
edge of its neighbor, but the neighboring element does not include that
vertex. The surfaces may look aligned, yet their discretized boundaries do
not match. Another failure is duplicate vertices at the same coordinates,
which create disconnected surfaces unless they are intentionally paired by
the downstream format.

For layered geometry, all adjacent layers should use compatible angular
sampling and shared interface points when watertight conformity is
required. If each layer is independently meshed, small differences in
sampling or interpolation can create gaps. If the layers are generated from
one shared structured grid, interface consistency is easier to enforce, but
the geometry can still fold or generate poor-quality cells.

Watertightness and manifold structure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A closed triangle surface is **watertight** when its faces form a closed
boundary with no cracks or missing patches. In a typical manifold closed
triangle mesh, every undirected edge belongs to exactly two faces, and the
local neighborhood around each vertex resembles a disk. For a surface with
a boundary, boundary edges are expected to belong to one face and form
closed boundary loops. These conditions are topological; they do not depend
on the vertex coordinates being perfectly accurate.

An edge belonging to more than two faces is nonmanifold. A vertex can also
be nonmanifold even when each edge count appears plausible, for example when
several surface sheets meet only at that vertex. Duplicate or disconnected
components, inconsistent orientation, and self-intersections require
additional checks beyond counting edges.

The boundary operator: algebra of connectivity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Connectivity and orientation can be formalized with a **boundary
operator**. It takes an oriented element to the oriented collection of its
faces. For an oriented edge from vertex :math:`v_0` to :math:`v_1`,

.. math::

   \partial[v_0,v_1]=[v_1]-[v_0].

For an oriented triangle,

.. math::

   \partial[v_0,v_1,v_2]
      =[v_1,v_2]-[v_0,v_2]+[v_0,v_1].

The signs encode the induced orientation of each edge. Applying the
boundary operator again gives zero:

.. math::

   \partial(\partial K)=0.

For the triangle, every vertex appears once with a plus sign and once with
a minus sign. Geometrically, the boundary of a boundary is empty. For a
tetrahedron, the oriented faces also cancel along their shared edges, so
their combined boundary has no edge boundary.

This identity has a direct computational consequence. If two oriented
tetrahedra share a face, that face should appear with opposite orientations
in their boundaries. When the cell boundaries are summed, the interior face
cancels, leaving only the external boundary. This is the discrete analogue
of interior boundary cancellation in integration. If a shared face is
missing, duplicated, or oriented identically on both sides, the cancellation
fails and indicates a connectivity or orientation error.

In matrix form, mesh incidence can be stored as boundary matrices
:math:`B_k`, with entries :math:`0,1,-1` describing which :math:`(k-1)`-faces bound
each oriented :math:`k`-element. The identity becomes

.. math::

   B_{k-1}B_k=0.

This is a powerful structural check because it tests connectivity and
orientation without using vertex coordinates. It cannot detect a cell whose
vertices have been moved into a flat configuration; that is a geometric
degeneracy checked by Jacobians and measures.

Worked example: two tetrahedra sharing a face
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let tetrahedron :math:`K_1=[v_0,v_1,v_2,v_3]` and tetrahedron
:math:`K_2=[v_0,v_2,v_1,v_4]` share the face with vertices
:math:`v_0,v_1,v_2`. The shared face occurs in the two oriented boundaries in
opposite orders. When :math:`\partial K_1+\partial K_2` is formed, those two
copies cancel. The remaining faces form the outside boundary of the pair of
tetrahedra.

If the second tetrahedron were instead ordered
:math:`[v_0,v_1,v_2,v_4]`, the shared face would have the same induced
orientation in both boundaries. The geometry might still appear filled, but
the oriented cell complex would be inconsistent. Signed-volume checks and
face-orientation checks together can expose this class of error.

Watertightness is important for operations that need a well-defined inside
and outside, such as volume calculation, ray tracing, and Monte Carlo
geometry transport. But a watertight mesh can enclose the wrong region, have
self-intersections, or approximate the intended surface poorly. “Closed” is
a topological claim; “accurate” is a geometric and modeling claim.

Global counts can provide additional topology checks. For a connected,
closed, orientable triangulated surface, the Euler characteristic is

.. math::

   \chi=V-E+F,

where :math:`V`, :math:`E`, and :math:`F` are the counts of vertices, undirected edges,
and triangular faces. For a surface of genus :math:`g`,
:math:`\chi=2-2g`: a sphere-like surface has :math:`\chi=2`, while a torus has
:math:`\chi=0`. A flux surface with toroidal topology should therefore have
Euler characteristic zero when represented as a correctly connected closed
orientable mesh. This is only a global consistency check: different errors
can cancel in the counts, so it does not replace local incidence and
manifold checks.

Periodic seam handling illustrates why topology matters. A grid samples the
periodic angle at values excluding the duplicated endpoint. The first and
last angular strips must then be connected by wrapping indices. If the seam
vertices are duplicated without identification, the mesh has a cut boundary
instead of a closed torus. If wrapping is applied incorrectly, faces can
connect across the wrong indices. Coordinate proximity at the seam does
not itself establish topological connection.

Element quality and conditioning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two tetrahedra can have the same volume but very different shapes. A regular
tetrahedron is well-proportioned; a long, thin, or nearly flat tetrahedron
can have a small altitude and poorly conditioned calculations. Element
quality metrics describe shape independently of scale, for example:

* aspect ratios comparing longest and shortest characteristic dimensions;
* minimum and maximum dihedral angles between faces;
* scaled Jacobians that normalize a determinant by edge lengths;
* condition numbers of the element mapping or edge matrix.

No single quality metric captures every downstream need. Finite-element
solvers, ray-tracing systems, and geometric queries may be sensitive to
different features. A positive signed volume only confirms nonzero
orientation; it does not mean a cell is well shaped. A cell can have a
positive but tiny volume and still be unusable.

For a tetrahedron with edge matrix :math:`A`, its determinant measures volume
scaling while its singular values measure stretching in independent
directions. If the smallest singular value is tiny compared with the largest,
the tetrahedron is nearly flat or needle-like, and solving geometric or
physical systems on it may amplify error. This connects element quality to
the matrix conditioning from Chapter 2.

For a linear tetrahedron, take reference coordinates
:math:`\boldsymbol{\xi}=(\xi_1,\xi_2,\xi_3)` on the unit reference simplex and
map them to physical coordinates by

.. math::

   \mathbf{x}(\boldsymbol{\xi})
      =\mathbf{p}_0+A\boldsymbol{\xi},
   \qquad
   A=[\mathbf{p}_1-\mathbf{p}_0\;\;\mathbf{p}_2-\mathbf{p}_0\;\;
      \mathbf{p}_3-\mathbf{p}_0].

The mapping Jacobian is the constant matrix :math:`A`, and the physical volume
is :math:`|\det A|/6`. Its singular values describe stretching of the reference
element. Their ratio

.. math::

   \kappa_2(A)=\frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}

is a condition measure for this affine map. If the minimum singular value is
zero, the element is degenerate; if it is merely very small, mapping
reference coordinates to physical coordinates or solving local equations
can amplify perturbations.

One scale-independent tetrahedron quality measure is

.. math::

   q_V=\frac{12(3|V|)^{2/3}}
            {\sum_{i<j}\|\mathbf{p}_i-\mathbf{p}_j\|^2}.

For a regular tetrahedron, :math:`q_V=1`; it approaches zero as the tetrahedron
becomes flat or extremely stretched. This metric is useful for illustrating
shape quality, but other definitions are common and downstream tools may
prefer dihedral-angle, radius-ratio, or scaled-Jacobian metrics. Always
identify the metric and its convention when reporting a threshold.

A signed scaled Jacobian for the edge matrix can be formed as

.. math::

   q_J=\frac{\det A}
       {\|\mathbf{p}_1-\mathbf{p}_0\|
        \|\mathbf{p}_2-\mathbf{p}_0\|
        \|\mathbf{p}_3-\mathbf{p}_0\|}.

It is dimensionless and its sign records orientation. A value near zero
signals that the three edge directions from :math:`\mathbf{p}_0` nearly lie in
a plane. However, it depends on which vertex is selected as the origin of
the edge matrix; robust element quality measures usually evaluate all
relevant corners or use a symmetric construction.

Mesh approximation error
^^^^^^^^^^^^^^^^^^^^^^^^^

A mesh approximates a continuous surface or volume. For a smooth curve or
surface, connecting nearby samples by straight segments or triangles creates
a chordal approximation. Refining element size generally reduces the
geometric deviation, but the rate depends on curvature and element shape.
In regions of high curvature, a fixed physical edge length gives larger
deviation than in nearly flat regions; adaptive refinement can place more
elements where needed.

The mesh can also distort the source parameterization. Uniform spacing in
angles may create highly nonuniform physical edges because the metric varies.
Poorly shaped triangles can result even when the parameter grid is uniform.
Similarly, uniformly spaced flux labels do not imply equal physical spacing
between radial layers. Mesh quality and approximation error should therefore
be evaluated in physical coordinates.

For a volume mesh, interpolation inside each tetrahedron is affine. The
piecewise-linear mesh boundary generally differs from the curved analytic
boundary, and cell volumes approximate the source region. Increasing the
number of elements can improve the approximation only if connectivity,
orientation, and point generation remain correct.

For a circular arc of curvature :math:`\kappa=1/R` approximated by a chord of
length :math:`h`, the maximum sagitta (distance between arc and chord at the
midpoint) is approximately

.. math::

   e\approx\frac{\kappa h^2}{8}

when :math:`h` is small compared with the radius. The quadratic dependence on
edge length explains why halving the edge size can reduce local position
error by roughly a factor of four in a smooth, well-behaved region. Normal
direction error typically decreases more slowly, on the order of curvature
times edge length. These are local asymptotic estimates, not guarantees for
poorly shaped elements or high-curvature regions.

Refining only the angular grid can also have a different effect from
refining radial layers. Angular refinement improves approximation along a
surface; radial refinement improves spacing and approximation through the
volume. If layers nearly touch or their physical spacing varies strongly,
radial cell quality may remain poor even after arbitrarily fine angular
sampling.

Orientation consistency and boundary normals
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For an oriented volume mesh, the orientations of neighboring tetrahedra
should agree with the global convention. Their shared face is encountered
with opposite induced orientations from the two adjacent cells; this
cancellation is the discrete analogue of interior boundary cancellation
in integration. On the external boundary, the remaining face orientations
should point outward for a standard positive-volume convention.

This relationship connects mesh connectivity to the divergence theorem from
Chapter 9. If a boundary triangle is reversed, its normal contribution to a
flux or volume calculation changes sign. If internal faces fail to pair
consistently, their contributions may not cancel as expected. Correct
connectivity and orientation are therefore necessary for reliable discrete
integrals.

Common diagnostics
^^^^^^^^^^^^^^^^^^

A mesh validation workflow should include independent topological and
geometric checks:

* Confirm all indices are in range and every cell has the expected number
  of distinct vertices.
* Compute signed areas or volumes and count zero, negative, and near-zero
  elements before taking absolute values.
* Check shared-face incidence, boundary-edge loops, and nonmanifold edges or
  vertices.
* Verify that neighboring layers share compatible interface faces and do
  not contain T-junctions.
* Check periodic-seam and axis connectivity separately from interior cells.
* Measure element quality and local edge lengths in physical coordinates.
* Test for self-intersections and unintended duplicate or overlapping
  regions.
* Compare total area or volume with independent integration and refine the
  mesh to assess convergence.

These checks answer different questions. Valid indices do not guarantee
positive volume. Positive volume does not guarantee manifold topology.
Watertightness does not guarantee good element quality. A converged total
volume does not guarantee small pointwise boundary error. Report which
properties were checked and at what tolerances.

What mesh checks cannot establish
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A mesh is a discrete representation of its input geometry. It can be
topologically closed and numerically well shaped while faithfully encoding
an incorrect source surface. Conversely, an accurate analytic surface can
be damaged by an unsuitable sampling grid or connectivity pattern.

Mesh validation does not establish that input Fourier coefficients use the
correct physical units, that the selected surface is the intended LCFS, or
that the equilibrium satisfies force balance. It also cannot prove
convergence from one mesh alone. Physical validation, source-data checks,
and mesh convergence studies remain separate tasks.

Project context: surface and volume meshes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The project exposes routines to create a surface mesh at a selected surface,
connect multiple surfaces into closed layers, and generate tetrahedral
volume meshes between selected radial-like layers. Surface vertices are
evaluated from the parameterized geometry, while connectivity determines how
they are joined. Toroidal extent controls whether the mesh is a full device,
a periodic field-period sector, or an open sector with boundary faces.

The structured approach makes connectivity deterministic and supports
watertight interfaces when layers share the same angular grid and vertex
ordering. It also makes choices such as endpoint exclusion, periodic wrap,
normal orientation, and axis handling especially important. A sector mesh
is not closed at its cut planes unless those faces are intentionally
connected or capped; watertightness should be assessed relative to the
intended domain.

When the mesh is exported to another geometry or transport tool, that
program may apply additional requirements for units, facet orientation,
manifoldness, or material assignment. Passing a local mesh check does not
guarantee that every downstream format accepts or interprets the mesh the
same way.

Summary and bridge to Chapter 14
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A mesh consists of geometric vertices plus topological connectivity. The
ordering of vertices gives triangles and tetrahedra orientation; signed
determinants reveal reversed or degenerate elements. Conforming interfaces,
watertightness, manifoldness, element quality, and approximation accuracy
are separate properties and require separate checks. The project's
structured tetrahedralization reuses connectivity patterns across layers,
but actual validity still depends on the sampled geometry and consistent
orientation.

Chapter 14 studies differentiation through geometry calculations. It
explains why smooth vertex motion can be differentiated while connectivity
changes, remeshing, or topology selection create discrete transitions that
ordinary derivatives do not describe.


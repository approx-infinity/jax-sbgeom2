Part I — Mathematical foundations
----------------------------------

.. contents:: Mathematical foundations: Chapters 1–2
   :local:
   :depth: 2

1. Mathematical language for geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Geometry calculations need a precise language for describing quantities and
the relationships between them. This chapter establishes that language. It
reviews the types of mathematical objects that appear in the project, shows
how coordinates encode those objects, and sets conventions used in later
chapters. The goal is not to memorize notation; it is to be able to
look at an equation and identify what kind of thing each symbol represents.

Scalars, vectors, points, and coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **scalar** is a single numerical quantity. Examples include a length, an
angle, a current, or the value of a surface coefficient. A scalar may carry
units: a length measured in meters is not interchangeable with a dimensionless
number even if both happen to be written as ``1.0``. In equations, units must
be consistent on both sides. For instance, adding a distance to an angle is
not meaningful unless a specific conversion relationship has been defined.

A **vector** represents a directed quantity or a displacement. In ordinary
three-dimensional Euclidean space, it can be represented by three components
relative to chosen axes:

.. math::

   \mathbf{v} = (v_x, v_y, v_z).

The bold symbol denotes the vector; the components are numbers that depend on
the axes. A displacement from a point :math:`\mathbf{x}` to a point
:math:`\mathbf{y}` is the vector :math:`\mathbf{y}-\mathbf{x}`. Vectors can be
added and multiplied by scalars. If :math:`a` and :math:`b` are scalars and
:math:`\mathbf{u}`, :math:`\mathbf{v}` are vectors, then

.. math::

   a\mathbf{u} + b\mathbf{v}

is another vector. This operation is the basic language of tangent directions,
normal directions, coil directions, and changes in position.

A **point** says where something is. A coordinate triple such as
:math:`(x,y,z)` can identify a point relative to an origin and a set of axes, but
the point itself is not the same thing as a vector. The distinction matters:
subtracting two points gives a displacement vector, while adding two points
has no coordinate-independent geometric meaning. In computational geometry,
points and vectors are often stored as arrays of three numbers, so the
mathematical role must be inferred from how an operation is used.

The project also uses **coordinate tuples** that are not Cartesian positions.
For example, a pair of angular parameters may identify a location on a
surface. The tuple :math:`(\theta,\zeta)` belongs to the parameter domain; after
applying a surface map, the result :math:`\mathbf{x}(\theta,\zeta)` is a point
in physical space. Keeping these two spaces distinct prevents a common
mistake: treating parameter increments as if they were physical distances.

Products, lengths, and angles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **dot product** of two vectors is

.. math::

   \mathbf{u}\cdot\mathbf{v}
   = u_xv_x + u_yv_y + u_zv_z.

It is a scalar. Geometrically, it measures alignment:

.. math::

   \mathbf{u}\cdot\mathbf{v}
   = \|\mathbf{u}\|\,\|\mathbf{v}\|\cos\alpha,

where :math:`\alpha` is the angle between nonzero vectors. Perpendicular vectors
have zero dot product. The dot product is used to project one direction onto
another, check perpendicularity, compute lengths, and form geometric metrics.

The **norm** or length of a vector is

.. math::

   \|\mathbf{v}\| = \sqrt{\mathbf{v}\cdot\mathbf{v}}.

Normalizing a nonzero vector produces a unit vector:

.. math::

   \widehat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|}.

The result has length one and preserves direction. Normalization is undefined
for the zero vector. In numerical code it is also sensitive when the vector
is very small: small component errors can then produce a large change in the
normalized direction. Surface normals and moving frames therefore depend on
the underlying vectors being sufficiently nonzero and well resolved.

The **cross product** of two three-dimensional vectors is a vector
perpendicular to both:

.. math::

   \mathbf{u}\times\mathbf{v}
   = (u_yv_z-u_zv_y,\;u_zv_x-u_xv_z,\;u_xv_y-u_yv_x).

Its direction follows the right-hand rule, so swapping its operands reverses
the result: :math:`\mathbf{v}\times\mathbf{u}=-\mathbf{u}\times\mathbf{v}`.
Its magnitude is the area of the parallelogram spanned by the two vectors:

.. math::

   \|\mathbf{u}\times\mathbf{v}\|
   = \|\mathbf{u}\|\,\|\mathbf{v}\|\sin\alpha.

Consequently, the cross product of two tangent vectors gives an oriented
normal direction, and its magnitude gives the local area scale. If the
tangent vectors are parallel or one is zero, the cross product vanishes; this
signals a degenerate parameterization at that location.

Functions, parameters, domains, and units
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **function** is a rule that maps each allowed input to an output. We write
:math:`f:X\to Y` to say that :math:`f` takes inputs from a set :math:`X`, called its
**domain**, and returns values in a set :math:`Y`, called its **codomain**. The
actual outputs form the **range** (or image), which may be only part of the
codomain. For example, a surface parameterization is a function from a
two-dimensional parameter domain to three-dimensional physical space:

.. math::

   \mathbf{x}: D\subseteq\mathbb{R}^2 \longrightarrow \mathbb{R}^3,
   \qquad (u,v)\longmapsto\mathbf{x}(u,v).

Here :math:`u` and :math:`v` are **parameters**. They label positions in the input
domain; they are not necessarily lengths. If they are angles, they are
typically dimensionless in the mathematical sense (radians are a ratio),
though they still have an angular interpretation and a periodic convention.
The output :math:`\mathbf{x}` has units of length.

The domain is part of the specification of a function. An angular coordinate
may be periodic, so values at the two ends of an interval can represent the
same physical location. A radial parameter may have a restricted range. An
algorithm that samples a function must respect these boundaries, periodic
identifications, and units. The same formula evaluated on a different domain
can describe a different object or may violate the intended assumptions.

It is useful to annotate dimensions even when units are omitted in code. If
:math:`\mathbf{x}(u,v)` is measured in meters and :math:`u,v` are dimensionless
angles, then :math:`\partial\mathbf{x}/\partial u` and
:math:`\partial\mathbf{x}/\partial v` are measured in meters per unit angle.
Their cross product has units of square meters per squared unit angle. An
integral over angular parameters cancels the parameter units, leaving an area
in square meters. Dimensional analysis is a practical way to catch missing
scale factors or an incorrect interpretation of a parameter.

Derivatives describe local change
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a scalar function :math:`f(t)`, its derivative at :math:`t` measures the change
in output per unit change in input near that point. It is defined by the
limit, when that limit exists:

.. math::

   f'(t) = \lim_{h\to 0}\frac{f(t+h)-f(t)}{h}.

The derivative is a local, first-order description. For a small increment
:math:`h`, the change is approximately :math:`f'(t)h`; the approximation error
becomes smaller than first order as :math:`h` shrinks, provided the function is
smooth enough. A derivative is not simply a finite difference at an arbitrary
step size. Numerical algorithms use finite differences or other methods to
approximate derivatives, and the approximation has its own error.

For a vector-valued curve :math:`\mathbf{x}(t)`, the derivative
:math:`\mathbf{x}'(t)` is a vector pointing in the direction of motion through
space. Its magnitude is the speed with respect to parameter :math:`t`. If the
parameter is not arc length, that magnitude need not equal one. For a surface
map :math:`\mathbf{x}(u,v)`, the partial derivatives
:math:`\mathbf{x}_u` and :math:`\mathbf{x}_v` describe how the physical point moves
when one parameter changes while the other is held fixed. They form the
surface's two coordinate tangent directions when the map is regular.

The derivative of a multivariable function is best understood as a linear
map that approximates the function near an input. For a map
:math:`F:\mathbb{R}^n\to\mathbb{R}^m`, that linear map is represented in chosen
coordinates by the **Jacobian matrix**, whose entries are the partial
derivatives of output components with respect to input components. If the
input changes by a small vector :math:`\delta\mathbf{q}`, then

.. math::

   F(\mathbf{q}+\delta\mathbf{q})
   \approx F(\mathbf{q}) + J_F(\mathbf{q})\,\delta\mathbf{q}.

This approximation is the basis for tangent calculations, local area and
volume scaling, sensitivity analysis, and the chain rule used in automatic
differentiation. Chapter 2 develops the linear algebra behind the matrix,
and Chapter 3 applies it to parameterized curves and surfaces.

Integrals accumulate quantities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An **integral** adds contributions over a domain. A one-dimensional integral
can be viewed as the limit of sums of function values times small interval
widths. For a quantity :math:`f(t)` along an interval, the notation

.. math::

   \int_a^b f(t)\,dt

means to accumulate :math:`f(t)` over all :math:`t` from :math:`a` to :math:`b`. The
differential :math:`dt` indicates the variable and infinitesimal measure used
for accumulation; it is not decorative. If :math:`f` has units of meters and
:math:`t` is dimensionless, the integral has units of meters. If :math:`t` is a
length, the integral has units of square meters.

For a parameterized surface, a physical area integral is not generally just
an integral over the parameter rectangle. Each small parameter patch can
stretch or compress in physical space. The integrand must be multiplied by
the local area scale. In vector notation, that scale is
:math:`\|\mathbf{x}_u\times\mathbf{x}_v\|`, so the area has the form

.. math::

   A = \int_D \|\mathbf{x}_u\times\mathbf{x}_v\|\,du\,dv.

This example illustrates a recurring principle: derivatives translate small
changes in parameter space into physical changes, and integrals accumulate
those physical changes. Later chapters derive area, volume, and field
integrals in more detail.

Objects and their coordinate descriptions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The same geometric object can have many coordinate descriptions. A circle,
for example, can be described by Cartesian coordinates, by an angle around its
center, or by many different parameterizations that move around it at
different speeds. Those descriptions differ, but the underlying set of
points is the same. More generally, changing coordinates changes component
values and formulas, while quantities such as physical length or area should
remain unchanged when the transformation is valid and the calculation is done
correctly.

Some quantities are **coordinate-dependent**: their component arrays depend
on the chosen axes or parameters. A point's coordinate triple and a tangent
vector's components are examples. Other quantities, such as the physical
distance between two points, are **coordinate-independent**: their numerical
description should not depend on which valid coordinates were used to compute
them. Coordinate independence does not mean a quantity has no representation;
it means that changing representation consistently does not change the
geometric answer.

This distinction is central when reading geometry code. An array with two
columns may store parameter values, while an array with three columns may
store physical points; neither shape alone tells us the mathematical type.
Likewise, a derivative with respect to one parameter changes when that
parameter is rescaled, even though the represented curve or surface may be
unchanged. Geometric measures therefore combine coordinate-dependent pieces
in ways that produce coordinate-independent results.

Notation used in the following chapters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following conventions will be used unless a chapter states otherwise:

* Lowercase italic letters such as :math:`u,v,s,t` denote scalar variables or
  parameters.
* Bold lowercase letters such as :math:`\mathbf{x},\mathbf{v},\mathbf{n}`
  denote vectors or vector-valued functions. A bold :math:`\mathbf{x}` used for
  position is a physical point when evaluated, and differences of such
  positions are vectors.
* A subscript on a function can denote a partial derivative:
  :math:`\mathbf{x}_u=\partial\mathbf{x}/\partial u`. The context will make
  clear when a subscript instead labels an object or component.
* The symbol :math:`\partial` denotes a partial derivative; :math:`d` denotes an
  ordinary differential or derivative in a one-variable setting, or the
  differential of a map when explicitly introduced.
* The dot :math:`\cdot` and cross :math:`\times` denote the Euclidean dot and cross
  products. The norm bars :math:`\|\cdot\|` denote vector length unless a
  different norm is specified.
* A hat, as in :math:`\widehat{\mathbf{n}}`, denotes a unit vector. A prime
  denotes differentiation with respect to the displayed or stated parameter.
* An integral's domain, measure, and units matter. Symbols such as :math:`dA` or
  :math:`dV` represent physical area or volume measures; :math:`du\,dv` alone
  represents parameter-domain measure.
* Unless otherwise stated, vectors and distances are Euclidean and physical
  lengths use the project's consistent length unit.

When a symbol has multiple common meanings, its meaning will be stated where
it appears. For example, :math:`R` can denote a major radius in one context and a
rotation matrix in another; local definitions take precedence over memory.

What to carry forward
^^^^^^^^^^^^^^^^^^^^^

When reading a mathematical expression, ask four questions: What type of
object is each symbol? What is its domain and unit? Which coordinate system
does its component representation use? What operation is being performed?
These questions help distinguish physical vectors from parameter tuples,
derivatives from finite differences, and physical integrals from unscaled
parameter sums.

The next chapter develops these ideas through linear algebra: matrices are
maps between spaces, while determinants and rank describe local area, volume,
and degeneracy.

2. Linear algebra used by geometric algorithms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Linear algebra describes how vectors can be combined and transformed. In
geometry software, it is the language behind coordinate changes, local
surface directions, area and volume scaling, and sensitivity to perturbations.
This chapter develops those ideas from the viewpoint of maps between vector
spaces. It also explains a numerical distinction that is easy to miss:
whether a geometric construction is mathematically well-defined is separate
from whether it can be computed stably at finite precision.

Vectors as elements of spaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The notation :math:`\mathbb{R}^n` means the set of ordered lists of :math:`n` real
numbers. For example, :math:`\mathbb{R}^2` contains pairs :math:`(a,b)`, and
:math:`\mathbb{R}^3` contains triples :math:`(x,y,z)`. These lists form vector
spaces: they can be added component by component and multiplied by scalars.
We will use spaces such as :math:`\mathbb{R}^2` for parameter increments and
:math:`\mathbb{R}^3` for physical displacement vectors.

The words “space” and “vector” here have a precise role. A vector space is a
collection of objects for which addition and scalar multiplication obey the
usual rules. Physical displacements in three-dimensional Euclidean space can
be represented by triples, but a pair of parameter changes is also a vector
in :math:`\mathbb{R}^2`. They have different meanings and units even though both
are represented by numerical arrays. A map can take one kind of vector to
another, for example converting a small change in surface parameters into a
physical displacement.

Matrices represent linear maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A map :math:`L: \mathbb{R}^n\to\mathbb{R}^m` is **linear** if it preserves sums
and scalar multiples:

.. math::

   L(\mathbf{u}+\mathbf{v}) = L(\mathbf{u})+L(\mathbf{v}),
   \qquad L(c\mathbf{u}) = cL(\mathbf{u}).

Every such map can be represented using a matrix once coordinates have been
chosen. If :math:`A` has :math:`m` rows and :math:`n` columns, then

.. math::

   A : \mathbb{R}^n\to\mathbb{R}^m,
   \qquad \mathbf{y}=A\mathbf{x}.

The number of columns must match the number of components of :math:`\mathbf{x}`;
the result has one component per row. For instance, a :math:`3\times2` matrix
maps two parameter increments into a three-component physical displacement.
That is exactly the shape of the derivative matrix for a surface map with two
parameters and a three-dimensional output.

For a matrix

.. math::

   A = \begin{bmatrix} a & b \\ c & d \end{bmatrix},
   \qquad
   A\begin{bmatrix}x\\y\end{bmatrix}
   = \begin{bmatrix}ax+by\\cx+dy\end{bmatrix},

the first column is the output produced by the unit input :math:`(1,0)`, and the
second column is the output produced by :math:`(0,1)`. Thus a matrix is not merely
a table of coefficients: its columns show where the input coordinate
directions go. A general input is a weighted combination of those directions,
and linearity ensures its output is the same combination of the columns.

Matrices can rotate, reflect, stretch, compress, or shear vectors. They can
also collapse one or more directions to zero. A translation is not a linear
map because it does not send the zero vector to zero; it is instead an affine
map, which is a linear transformation followed by a shift. Geometry formulas
for positions often include such a shift, while derivatives of those formulas
describe the linear part.

Composition is represented by matrix multiplication. If :math:`A` first maps
:math:`\mathbb{R}^n` to :math:`\mathbb{R}^m`, and :math:`B` then maps :math:`\mathbb{R}^m`
to :math:`\mathbb{R}^k`, the combined map is :math:`BA`. The order is important:
the rightmost matrix acts first. This is the algebraic form of following a
sequence of geometric transformations or applying the chain rule to composed
maps.

Bases, components, and coordinate changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A **basis** is a set of independent directions that can be combined to
represent every vector in a space. The standard basis of :math:`\mathbb{R}^3` is
:math:`\mathbf{e}_1=(1,0,0)`, :math:`\mathbf{e}_2=(0,1,0)`, and
:math:`\mathbf{e}_3=(0,0,1)`. A vector such as
:math:`\mathbf{v}=2\mathbf{e}_1-\mathbf{e}_2+4\mathbf{e}_3` has components
:math:`(2,-1,4)` in that basis.

The vector is the geometric object; its component list depends on the basis.
If we choose different axes, the same vector generally has different
components. This is the linear algebra version of the distinction made in
Chapter 1 between a geometric object and its coordinate description.

Suppose the columns of a square matrix :math:`P` are the new basis vectors
written in the old coordinates. If :math:`\mathbf{c}` is the component vector in
the new basis and :math:`\mathbf{x}` is the component vector in the old basis,
then

.. math::

   \mathbf{x}=P\mathbf{c}.

If :math:`P` is invertible, the reverse conversion is
:math:`\mathbf{c}=P^{-1}\mathbf{x}`. Invertibility means the new basis vectors
are independent and span the whole space. If they are dependent, some
directions cannot be uniquely represented, so no inverse coordinate
conversion exists.

Coordinate changes for linear maps use both the input and output bases. If
the input components change by :math:`\mathbf{x}=P\mathbf{c}` and output
components by :math:`\mathbf{y}=Q\mathbf{d}`, then the matrix in the new
coordinates is

.. math::

   [L]_{\mathrm{new}} = Q^{-1} A P.

Here :math:`A` was the old matrix, and :math:`\mathbf{d}` are new output
components. This formula makes explicit that matrix entries depend on the
chosen coordinates even though the underlying map does not. For a physical
rotation, for example, the coordinate matrix can look different in a rotated
basis while the transformation itself is unchanged.

In surface geometry, the parameter directions :math:`u` and :math:`v` induce
physical tangent vectors :math:`\mathbf{x}_u` and :math:`\mathbf{x}_v`. These
vectors are generally not unit length or perpendicular. They are a basis for
the tangent plane when independent, but not usually an orthonormal basis.
Converting among such directions is a local coordinate calculation; it is
not the same as rotating the physical surface.

Determinants measure signed scaling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The determinant is defined for square matrices. For a two-dimensional linear
map represented by :math:`A`, the determinant :math:`\det A` is the **signed area
scale factor**. If a unit square is transformed by :math:`A`, its image is a
parallelogram whose area is :math:`|\det A|`. The sign records whether the map
preserves or reverses orientation. In three dimensions, :math:`|\det A|` is the
volume scale factor, with the sign again recording orientation.

For the two-by-two matrix above,

.. math::

   \det A = ad-bc.

Its columns are the transformed coordinate directions, so the determinant is
also the signed area of the parallelogram formed by those columns. If the
columns are parallel, that parallelogram has zero area and :math:`\det A=0`.
The map then collapses the plane into a line or a point and has no inverse.

The absolute value in area or volume is important. A negative determinant
does not mean negative physical area; it means the chosen orientation was
reversed. Signed determinants are nevertheless useful because orientation
matters in surface normals, oriented volume, and mesh cell ordering. Taking an
absolute value too early can hide an orientation inconsistency.

For a rectangular matrix, there is no ordinary determinant that gives its
area scale. A surface derivative is a :math:`3\times2` matrix, so it does not
have a determinant. Its two columns are the tangent vectors
:math:`\mathbf{x}_u` and :math:`\mathbf{x}_v`, and the area scale is instead

.. math::

   \|\mathbf{x}_u\times\mathbf{x}_v\|.

Equivalently, it is the square root of the determinant of the two-by-two
Gram matrix of tangent dot products. That connection appears in Chapter 4.
The distinction prevents a common dimensional or implementation error:
determinants apply directly only to square maps, while area scaling for a
lower-dimensional object embedded in a higher-dimensional space requires a
related construction.

Rank, independence, and lost directions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **rank** of a matrix is the number of independent directions it maps to
independent output directions. It can also be described as the dimension of
the image of the map. A square matrix has full rank when its columns are
independent; in that case its determinant is nonzero and the map is
invertible. A matrix with deficient rank collapses at least one input
direction.

The **null space** (or kernel) is the set of inputs mapped to zero:

.. math::

   \ker(A) = \{\mathbf{v}: A\mathbf{v}=\mathbf{0}\}.

If this contains a nonzero vector, moving in that input direction produces
no output change under the map. The dimension relation

.. math::

   \operatorname{rank}(A)+\dim\ker(A)=n

holds for a map whose input space has dimension :math:`n`. It expresses a simple
accounting rule: input directions are either preserved as independent output
directions or lost in the kernel.

For a surface parameterization, the derivative matrix has columns
:math:`\mathbf{x}_u` and :math:`\mathbf{x}_v`. Its rank is two when those tangent
vectors are independent. If the rank drops below two, the map fails to
describe a regular surface locally at that parameter value. The image could
pinch, fold, or have a coordinate singularity; rank alone does not tell us
which explanation applies, but it tells us the usual local surface-area
formula degenerates there. For a three-dimensional coordinate map, rank three
is needed for a locally invertible coordinate transformation.

In computations, exact rank deficiency is not the only concern. Two columns
can be independent yet almost parallel. The matrix then has full mathematical
rank, but small perturbations can strongly affect the inferred inverse or
normal direction. This leads to the concepts of singular values and
conditioning below.

Eigenvectors and singular values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a square matrix :math:`A`, an **eigenvector** is a nonzero vector whose
direction is preserved by the map, and its **eigenvalue** is the factor by
which that vector is scaled:

.. math::

   A\mathbf{v}=\lambda\mathbf{v}.

An eigenvalue can be negative, meaning the direction is reversed, or zero,
meaning the direction is collapsed. A general matrix need not have a full
set of real eigenvectors, so eigenvalues are not always the most useful way
to understand geometric stretching.

For any matrix, including rectangular matrices, **singular values** describe
the maximum and minimum stretching over orthogonal directions. They are the
nonnegative square roots of the eigenvalues of :math:`A^T A`, where :math:`A^T` is
the transpose. For a two-dimensional input, the largest singular value
:math:`\sigma_{\max}` gives the maximum amount by which any unit input can be
stretched. The smallest, :math:`\sigma_{\min}`, gives the minimum stretch; if
it is zero, some direction is lost and the matrix is rank deficient.

The singular values are especially useful for a rectangular derivative
matrix, such as the :math:`3\times2` surface Jacobian. They quantify how the
parameter plane is stretched in two independent directions as it maps into
physical space. If one singular value is much smaller than the other, the
parameterization is locally very compressed in one direction. The two
singular values' product equals the local area scale when the matrix has two
columns:

.. math::

   \|\mathbf{x}_u\times\mathbf{x}_v\|
   = \sigma_1\sigma_2.

This relation ties together tangent-vector independence, area, and numerical
stability. It is not necessary to compute singular values to evaluate every
surface area, but they provide a useful conceptual diagnostic for distortion.

Conditioning and error amplification
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An algorithm is **well-conditioned** when small changes in its input produce
comparably small changes in the answer. It is **ill-conditioned** when a
small input perturbation can cause a much larger output change. Conditioning
belongs to the mathematical problem itself; an unstable algorithm can add
further error, but even a perfectly implemented method cannot remove
sensitivity inherent in an ill-conditioned problem.

For an invertible square matrix, the 2-norm condition number is

.. math::

   \kappa_2(A) = \frac{\sigma_{\max}}{\sigma_{\min}}.

If the smallest singular value is zero, the matrix is singular and this
condition number is infinite. A large finite condition number means that
some directions are stretched far more than others; solving a system or
inverting the map can magnify errors roughly in proportion to that disparity.
The condition number depends on the chosen norms and coordinate scaling, so
its numerical value must be interpreted in context.

Consider two nearly parallel tangent vectors. Their cross product is small
relative to their individual lengths. Their span has little area, so a tiny
perturbation can substantially rotate the computed normal or change the
estimated area. This is a geometric conditioning problem. Similarly, if a
coordinate transformation maps two distinct parameter directions to nearly
the same physical direction, recovering parameter changes from physical
changes is sensitive. Non-dimensionalization and sensible coordinate scaling
can improve numerical behavior, but they do not repair a genuinely singular
geometry.

The same idea occurs in fitting. A representation may contain parameters
whose effects on the shape are almost redundant over the sampled region. The
fit can match the observed points while individual parameter values remain
highly uncertain. A small residual alone therefore does not prove that the
fitted parameters are stable or unique.

How to read matrices in geometry calculations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a matrix appears, first identify its input and output spaces. Its shape
is informative: a :math:`3\times2` derivative maps two parameter changes into a
physical displacement, while a :math:`3\times3` matrix might map physical
vectors to physical vectors. Next, ask what its columns mean. Are they basis
vectors, tangent directions, or derivatives of output components? Then ask
whether the matrix is square, whether it has full rank, and whether an inverse
or determinant is being used under valid conditions.

These checks matter in this project because the same numerical operations
appear in several contexts. A cross product can define an oriented surface
normal; a determinant can detect a signed tetrahedral volume; a matrix-vector
product can transform a coil frame; and a Jacobian can propagate parameter
sensitivities. The algebraic operation may look similar, but the spaces,
units, orientation conventions, and failure modes differ.

Summary and bridge to Chapter 3
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Matrices represent linear maps after bases have been chosen. Their columns
show where basis directions go; their rank counts independent output
directions; and determinants of square matrices measure signed area or
volume scaling. Eigenvectors identify preserved directions for square maps,
while singular values describe stretching for rectangular maps as well.
When directions nearly collapse together, computations become sensitive even
if the map remains invertible in exact mathematics.

Chapter 3 applies these tools to curves and surfaces. There, the derivative
of a parameterized shape will be a matrix whose columns are tangent vectors.
Rank will tell us when the parameterization is locally regular, and the
stretching of those tangent directions will lead to precise formulas for
length and area.


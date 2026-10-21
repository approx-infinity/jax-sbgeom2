6. Fourier surfaces and spectral representation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. contents:: Fourier surfaces: Chapter 6
   :local:
   :depth: 2

Fourier series are central to stellarator geometry because they provide a
compact way to represent smooth, periodic shapes and to calculate their
derivatives. A small table of coefficients can describe an entire surface,
and differentiating the representation is direct. At the same time, a
Fourier representation is not automatically an accurate representation:
accuracy depends on which modes are retained, how coefficients were
obtained, and whether later sampling resolves the resulting geometry.

This chapter develops the Fourier ideas needed to reason about those choices.
It distinguishes the general mathematics of periodic expansions from the
specific coefficient convention used by this project's VMEC-like surface
representation. This distinction matters because different equilibrium
formats may use different signs, mode orderings, symmetry assumptions, or
normalizations.

Why periodic functions have Fourier representations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A function is periodic with period :math:`2\pi` if its value repeats when its
argument increases by :math:`2\pi`: :math:`f(\theta+2\pi)=f(\theta)`. The basic
Fourier modes are the sine and cosine waves
:math:`\cos(m\theta)` and :math:`\sin(m\theta)`, where integer :math:`m` is the mode
number. The mode :math:`m=0` is constant. The mode :math:`m=1` makes one oscillation
over a full period, :math:`m=2` makes two, and higher modes describe progressively
finer variation.

Under suitable regularity conditions, a periodic scalar function can be
represented as a sum

.. math::

   f(\theta)=a_0+\sum_{m=1}^{\infty}
       \left[a_m\cos(m\theta)+b_m\sin(m\theta)\right].

The numbers :math:`a_m` and :math:`b_m` are coefficients: they state how strongly
each wave contributes. A finite representation keeps only a finite set of
terms, for example through mode :math:`M`. The resulting finite sum is a smooth,
periodic function even when it only approximates the intended shape.

Sine and cosine at the same mode can equivalently be combined into an
amplitude and phase, or represented using complex exponentials
:math:`e^{im\theta}`. Real sine/cosine coefficients are often convenient for
geometry because they make the real-valued output explicit. The chosen
coefficient convention determines whether factors such as two appear in
coefficient conversion; normalization must therefore be checked rather than
assumed.

Orthogonality and coefficient extraction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The reason Fourier coefficients can be extracted independently is that the
sinusoids are orthogonal over a full period. For distinct nonnegative
integers :math:`m,k`,

.. math::

   \int_0^{2\pi}\cos(m\theta)\cos(k\theta)\,d\theta=0
   \quad (m\ne k),
   \qquad
   \int_0^{2\pi}\sin(m\theta)\sin(k\theta)\,d\theta=0
   \quad (m\ne k).

Sine and cosine terms are also mutually orthogonal over the full period.
For positive :math:`m`, the squared integral of either basis function is
:math:`\pi`, while the constant basis has squared integral :math:`2\pi`. Thus, for
the one-dimensional convention used above,

.. math::

   a_0=\frac{1}{2\pi}\int_0^{2\pi}f(\theta)\,d\theta,
   \qquad
   a_m=\frac{1}{\pi}\int_0^{2\pi}f(\theta)\cos(m\theta)\,d\theta,
   \qquad
   b_m=\frac{1}{\pi}\int_0^{2\pi}f(\theta)\sin(m\theta)\,d\theta.

These formulas assume the expansion writes the constant as :math:`a_0`, rather
than as :math:`a_0/2`, and that integration covers exactly one full period.
This small normalization choice is a common source of factor-of-two errors.

The same idea applies in two dimensions. Let
:math:`\alpha_{mn}=m\theta-nN_{fp}\phi`, with :math:`\theta` covering
:math:`[0,2\pi)` and :math:`\phi` covering one field period
:math:`[0,2\pi/N_{fp})`. Distinct integer mode pairs are orthogonal on this
rectangular parameter domain. For a complex expansion using these phases,
the coefficient is obtained by integrating against the conjugate phase and
dividing by the domain area:

.. math::

   c_{mn}=\frac{N_{fp}}{4\pi^2}
     \int_0^{2\pi}\int_0^{2\pi/N_{fp}}
       f(\theta,\phi)e^{-i\alpha_{mn}}\,d\phi\,d\theta.

This expression assumes the function has the matching field-periodicity and
that the complex expansion includes the full signed mode set with a
consistent normalization. A real sine/cosine expansion has corresponding
normalization details, especially for zero modes and symmetry-restricted
coefficient families. One should derive the coefficient formula from the
chosen basis and integration domain rather than copy a normalization from a
different convention.

In discrete data, integrals are replaced by weighted sums. On a uniform
periodic grid this becomes a discrete Fourier transform. Orthogonality is
then exact only for the modes distinguishable on that grid; unresolved modes
alias into resolved ones. Thus coefficient extraction and grid resolution
are linked: a transform can faithfully recover only the content that the
sampling grid can distinguish.

Orthogonality also gives Parseval's identity, which relates coefficient
energy to average squared function size. With the one-dimensional
normalization used in this section,

.. math::

   \frac{1}{2\pi}\int_0^{2\pi}|f(\theta)|^2\,d\theta
   = a_0^2 + \frac{1}{2}\sum_{m=1}^{\infty}(a_m^2+b_m^2).

Consequently, for the orthogonal Fourier projection, the mean-square error
after retaining modes through :math:`M` is the energy in the omitted
coefficients:

.. math::

   \frac{1}{2\pi}\int_0^{2\pi}|f-f_M|^2\,d\theta
   = \frac{1}{2}\sum_{m>M}(a_m^2+b_m^2).

This is an average squared error, not a maximum pointwise error. A small
mean-square tail can still hide a localized error, and it says nothing by
itself about the error in derivatives, where each omitted coefficient is
weighted by additional powers of its mode number.

Two angular coordinates and mode pairs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A stellarator surface depends on two periodic angular coordinates: commonly
a poloidal angle :math:`\theta` that runs around a cross-section and a toroidal
angle :math:`\phi` that runs around the long way of the torus. A general
two-variable periodic scalar function can be expanded in paired modes. A
compact complex form is

.. math::

   f(\theta,\phi)=\sum_{m,n} c_{mn}
      e^{i(m\theta-n\phi)},

with coefficients constrained so the sum is real. In this phase convention,
the integer pair :math:`(m,n)` identifies a pattern that oscillates :math:`m` times
in the poloidal direction and :math:`n` times in the toroidal direction over
the angular periods used by the formula. The minus sign is a convention; a
source using :math:`m\theta+n\phi` describes the same possible patterns after
changing the sign assigned to toroidal mode numbers.

The real-valued terms may be written as cosine and sine of the combined
phase :math:`m\theta-n\phi`. A single paired mode generally couples the two
angular directions: its crests follow curves of constant phase, satisfying
:math:`m\theta-n\phi=\mathrm{constant}`. The ratio :math:`n/m`, when both are
nonzero, determines the winding of those crests in parameter space. These
phase curves describe the variation of a Fourier component; they should not
be confused with magnetic field lines unless the equilibrium physics
specifically establishes that relationship.

For a flux-surface family, the coefficients also depend on a radial-like
label :math:`s`. The representation is then a sum over modes at each :math:`s`,
with coefficients such as :math:`R_{mn}(s)`. The angular Fourier expansion
describes each surface; interpolation in :math:`s` between supplied surfaces is
a separate numerical operation, discussed in Chapter 8.

The project's VMEC-like surface convention
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The surface evaluator in this project uses cylindrical coordinates and the
following real-series convention:

.. math::

   R(s,\theta,\phi)
      =\sum_{m,n} R_{mn}^{c}(s)
        \cos(m\theta-n\phi),
   \qquad
   Z(s,\theta,\phi)
      =\sum_{m,n} Z_{mn}^{s}(s)
        \sin(m\theta-n\phi).

The cylindrical point is :math:`(R,Z,\phi)`, which is converted to Cartesian
coordinates by

.. math::

   x=R\cos\phi,\qquad y=R\sin\phi,\qquad z=Z.

The superscripts :math:`c` and :math:`s` on the coefficients indicate cosine and
sine coefficient families; they do not denote the radial label. In the
project's data structures these families are named :math:`Rmnc` and :math:`Zmns`.
The mode vectors are stored explicitly alongside the coefficients, so a
coefficient's meaning is determined by its paired mode numbers, not by its
array index alone.

The mode settings include a maximum poloidal mode :math:`m_{\max}`, a maximum
toroidal mode label :math:`n_{\max}`, and the number of field periods :math:`N_{fp}`.
The implementation's toroidal phase multiplier includes :math:`N_{fp}`: its
phase is of the form

.. math::

   \alpha_{mn}=m\theta-nN_{fp}\phi.

Thus the stored toroidal vector is already scaled by the field-period
count. When interpreting a file or comparing coefficient tables, one must
check whether its toroidal mode number is stored before or after this scale
factor. Applying :math:`N_{fp}` twice changes the geometry; omitting it changes
the toroidal periodicity.

The implementation enumerates mode pairs in a flattened vector. For zero
poloidal mode it stores the nonnegative toroidal labels once; for each
positive poloidal mode it stores toroidal labels from :math:`-n_{\max}` through
:math:`+n_{\max}`. This avoids duplicate representations at :math:`m=0`, where
cosine/sine symmetries can combine positive and negative toroidal modes.
Consequently, raw array position is not a substitute for checking the
associated :math:`(m,n)` vectors.

This cosine-for-:math:`R`, sine-for-:math:`Z` representation encodes a particular
stellarator-symmetry convention. It is not the most general two-variable
Fourier representation: a nonsymmetric surface may require additional sine
terms for :math:`R` and cosine terms for :math:`Z`. Data using a different symmetry
or phase convention must be converted correctly before using this evaluator.
The coefficient names by themselves do not establish that two files follow
the same convention.

Worked example: reading one mode pair as a shape deformation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider a simple axisymmetric circular torus with major radius :math:`R_0`,
minor radius :math:`a`, and poloidal angle :math:`\theta`:

.. math::

   R=R_0+a\cos\theta,\qquad Z=a\sin\theta.

This uses only the :math:`(m,n)=(1,0)` mode, in addition to the constant radius
:math:`(0,0)` mode. Now add a small stellarator-periodic deformation with
coefficient amplitudes :math:`\epsilon_R` and :math:`\epsilon_Z`:

.. math::

   R=R_0+a\cos\theta
      +\epsilon_R\cos(2\theta-N_{fp}\phi),
   \\
   Z=a\sin\theta
      +\epsilon_Z\sin(2\theta-N_{fp}\phi).

The new component is the pair :math:`(m,n)=(2,1)`. At fixed toroidal angle,
its phase completes two oscillations as :math:`\theta` makes one full turn, so
it creates two alternating lobes in the poloidal variation of each
cylindrical coordinate. At fixed :math:`\theta`, increasing :math:`\phi` through
one field period changes the phase by :math:`-2\pi`, so the deformation repeats
after one field period. If :math:`\epsilon_R` and :math:`\epsilon_Z` are small
compared with :math:`a`, this term perturbs the base torus; if they are too
large, the resulting surface may cease to be a small deformation and can
become strongly distorted or self-intersect.

At :math:`\theta=0,\phi=0`, the mode adds :math:`+\epsilon_R` to :math:`R` and zero
to :math:`Z`. Its angular derivatives at that point are

.. math::

   \partial_\theta R=-2\epsilon_R\sin\alpha=0,
   \qquad
   \partial_\theta Z=2\epsilon_Z\cos\alpha=2\epsilon_Z,

and its toroidal derivatives are

.. math::

   \partial_\phi R=N_{fp}\epsilon_R\sin\alpha=0,
   \qquad
   \partial_\phi Z=-N_{fp}\epsilon_Z\cos\alpha
      =-N_{fp}\epsilon_Z,

where :math:`\alpha=2\theta-N_{fp}\phi`. These derivatives show two important
facts: mode number multiplies derivative magnitude, and the field-period
factor appears in toroidal derivatives. To obtain Cartesian derivatives,
one must also differentiate the cylindrical basis transformation; for
example, :math:`\partial_\phi x=R_\phi\cos\phi-R\sin\phi`. The mode's effect
on a 3D tangent is therefore not obtained by looking at :math:`R_\phi` or
:math:`Z_\phi` alone.

This example also illustrates why coefficients should be interpreted with
their modes. A coefficient pair is not simply “a radial bump” or “a vertical
bump” everywhere. Its effect varies with phase around the surface, and the
same mode pair contributes to both shape and derivatives in a structured
way.

Mode numbers and geometric scale
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Mode numbers are integers because periodicity requires whole numbers of
oscillations over a period. Increasing :math:`|m|` or :math:`|n|` creates finer
angular structure. A low-order mode typically changes the broad shape; a
high-order mode can describe sharper features or small ripples. This is a
useful intuition, not an absolute division: coefficient magnitude and
interaction with other modes also matter.

Mode number is not the same thing as physical wave number. If the physical
distance associated with an angular coordinate varies over the surface, the
same angular mode has different local physical wavelength at different
locations. For example, an angular increment :math:`d\theta` corresponds to a
physical length governed by the surface metric, not just by the integer
:math:`m`. The metric from Chapter 4 translates parameter variation into
physical distances.

For a variation :math:`\cos(m\theta)` along a coordinate curve with metric
scale :math:`h_\theta=\|\mathbf{x}_\theta\|`, one angular cycle spans
approximately :math:`2\pi h_\theta/|m|` in physical distance when the scale
factor varies slowly over that cycle. For toroidal variation, the phase
multiplier is :math:`|n|N_{fp}`, while the physical scale is governed by
:math:`\|\mathbf{x}_\phi\|`. This is a local estimate: metric scales vary, and
a coupled mode follows a diagonal phase direction rather than either
coordinate curve alone.

The coefficients :math:`R_{mn}` and :math:`Z_{mn}` have units of length if :math:`R`
and :math:`Z` are lengths. The mode numbers and angles are dimensionless. A
coefficient with a large magnitude does not automatically mean a high
frequency; amplitude and frequency are distinct: coefficient magnitude
measures contribution size, whereas mode number measures oscillation rate.

Differentiating a Fourier representation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fourier series are convenient for differential geometry because each basis
function differentiates into another basis function with a known multiplier.
For a phase :math:`\alpha=m\theta-n\phi`,

.. math::

   \frac{\partial}{\partial\theta}\cos\alpha
       =-m\sin\alpha,\qquad
   \frac{\partial}{\partial\phi}\cos\alpha
       =n\sin\alpha,

and

.. math::

   \frac{\partial}{\partial\theta}\sin\alpha
       =m\cos\alpha,\qquad
   \frac{\partial}{\partial\phi}\sin\alpha
       =-n\cos\alpha.

If the phase uses :math:`nN_{fp}\phi`, the toroidal derivatives acquire the
corresponding :math:`N_{fp}` multiplier. Repeating differentiation introduces
additional powers of the mode numbers. For example, a second poloidal
derivative multiplies a mode's amplitude by :math:`m^2` (with a sign change
appropriate to the sine or cosine). High modes therefore have a larger
effect on derivatives than on positions.

The evaluator's cylindrical output must then be differentiated through the
cylindrical-to-Cartesian conversion if Cartesian tangent vectors are needed.
For example, changing :math:`\phi` changes both the represented :math:`R,Z` values
and the Cartesian basis direction through :math:`x=R\cos\phi` and
:math:`y=R\sin\phi`. Derivatives of :math:`R` and :math:`Z` alone are not the full
Cartesian surface derivatives.

Analytic differentiation of a finite series is exact for that finite
mathematical series, up to floating-point arithmetic. It does not recover
derivatives of a physical shape's omitted modes. Nor does it guarantee that
the finite series accurately describes the intended surface. Representation
error and evaluation error are different sources of uncertainty.

Stellarator symmetry and coefficient restrictions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Symmetry can reduce the number of independent coefficients. In a common
stellarator-symmetric convention, reflection of the poloidal and toroidal
angles is paired with reflection through a physical plane. The parity of
each coordinate component under this operation determines whether its
Fourier expansion uses sine or cosine terms. In the project's convention,
the available surface families use cosine terms for cylindrical radius and
sine terms for vertical position, consistent with that symmetry assumption.

Symmetry is a statement about the geometry and coordinate convention, not
merely a storage optimization. If the physical surface or input data do not
have the assumed symmetry, forcing coefficients into a symmetry-restricted
form removes information and can bias the reconstructed shape. Conversely,
if symmetry truly holds, representing redundant coefficients independently
can introduce inconsistent data or unnecessary degrees of freedom.

Parity rules depend on the exact reflection map, origins of the angles, and
Fourier phase convention. Therefore a reliable conversion workflow should
write down the transformation of :math:`(\theta,\phi)` and of physical
coordinates, then derive which basis functions are even or odd. Memorized
rules from a different file format can lead to sign errors. A useful check
is to evaluate points related by the intended symmetry and verify that their
Cartesian coordinates satisfy the expected reflection relation.

Truncation: what a finite series can represent
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A finite Fourier representation keeps only a limited set of modes. This is
called **spectral truncation**. It is analogous to representing a detailed
image with a limited set of spatial frequencies: broad features may be
captured with few modes, while small-scale details require more.

Truncation has several consequences:

* A smooth target surface may be approximated accurately with a moderate
  number of modes, but the finite representation still omits its remaining
  coefficients.
* A feature sharper than the retained basis can be rounded or spread over a
  region; a discontinuity cannot be represented exactly by a finite smooth
  Fourier sum.
* Errors in position can be small while errors in tangent, normal, or
  curvature are appreciable because differentiation weights high modes by
  their mode numbers.
* A fitted coefficient set can represent the sampled points well while
  behaving poorly between the samples if the basis is too flexible or the
  samples do not constrain all retained modes.

For periodic functions with sufficiently many continuous derivatives,
Fourier coefficients generally decay with mode number. For analytic periodic
functions, decay is often exponential, leading to rapid convergence as
modes are added. If the function has limited smoothness, coefficient decay
is slower; a true jump or corner can produce persistent oscillations near
the feature (the Gibbs phenomenon). These are general Fourier results. The
actual convergence of a stellarator representation depends on the
regularity of the represented geometry and the coefficients supplied.

Adding modes does not always improve a model in a useful way. Higher modes
can fit noise, emphasize data conversion artifacts, or create small-scale
wiggles unsupported by the input. A resolution study should compare
geometric quantities and not rely only on coefficient count or visual
appearance.

Sampling, Nyquist limits, and aliasing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fourier coefficients are continuous-model quantities, but software often
evaluates the surface on a finite grid. If a periodic coordinate is sampled
at :math:`N` equally spaced points, the sample values cannot distinguish all
frequencies. In one dimension, modes above the Nyquist frequency (roughly
:math:`N/2`) are not uniquely recoverable from those samples. For a two-angle
surface, this constraint applies separately in the poloidal and toroidal
directions, accounting for the toroidal field-period scale used by the
phase.

**Aliasing** occurs when an unresolved high-frequency component appears in
sampled data as a different lower-frequency pattern. This can make an
under-resolved shape look smooth or can contaminate a fit with incorrect
low-order coefficients. Merely evaluating a high-mode formula at too few
points does not remove the high modes; it hides or aliases their behavior in
the sampled representation.

For a retained one-dimensional maximum mode :math:`M`, at least :math:`2M+1`
distinct equally spaced samples are needed in exact arithmetic to resolve a
general trigonometric polynomial without the even-grid Nyquist ambiguity.
That is a theoretical minimum, not a prudent geometry resolution. More points
are usually needed to accurately compute nonlinear quantities such as
surface normals, area integrands, curvature, offsets, or mesh intersections.
Products of modes create sums and differences of their frequencies; a
quadratic quantity can therefore contain frequencies up to about twice the
maximum input mode. Quadrature also needs enough samples to integrate those
products accurately.

For periodic sampling, the endpoint should usually be excluded from an
equally spaced grid: the values at :math:`0` and :math:`2\pi` are the same point, so
including both duplicates one sample. Duplicating the endpoint can distort
discrete Fourier transforms and weights unless the method explicitly
accounts for it. For a toroidal fundamental period, the analogous interval
is determined by :math:`N_{fp}`, commonly :math:`2\pi/N_{fp}` in :math:`\phi`, while
the mode phase includes the corresponding field-period factor.

Worked resolution example
^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a representation retains poloidal modes up to :math:`m_{\max}=5` and
toroidal labels up to :math:`n_{\max}=3`, with :math:`N_{fp}=2`. Along a fixed
toroidal angle, the poloidal dependence contains up to five cycles per
:math:`2\pi` turn. Along one toroidal field period, the highest toroidal label
completes three cycles because the phase changes by
:math:`nN_{fp}(2\pi/N_{fp})=2\pi n`. The toroidal field-period multiplier does
not mean there are six cycles in one field period; the period interval is
shorter by the same factor.

For direct coefficient recovery of a general trigonometric polynomial on
uniform grids, the theoretical minimum is 11 distinct poloidal samples and
7 distinct samples over one field period. This count comes from resolving
the positive and negative frequencies through the retained maximum without
the even-grid Nyquist ambiguity. It is a lower bound for that linear
representation, not a recommendation for computing surface geometry.

Now consider the area integrand
:math:`\|\mathbf{x}_\theta\times\mathbf{x}_\phi\|`. The derivatives contain
the retained modes, but their cross product contains products of modes.
Products create sum and difference frequencies, and the norm introduces a
square root of a varying quantity. Therefore, even if 11 by 7 samples can
represent each input coordinate function, the area integrand need not be
represented exactly on that grid. Curvature and normalized normals are also
nonlinear functions of derivatives. Practical area, normal, and curvature
calculations should use a refined grid and demonstrate convergence of the
actual quantity being computed.

For example, one can evaluate the same surface on 11 by 7, 22 by 14, and
44 by 28 grids, keeping periodic endpoints excluded. Compare the integrated
area across these refinements and inspect pointwise normal changes on a
separate common comparison grid. If area stabilizes but normals do not, the
resolution may suffice for an area estimate yet remain inadequate for
normal-dependent extensions. These sample counts illustrate a refinement
study; the required resolution depends on the coefficient amplitudes,
geometry, and downstream operation.

Spectral convergence and derivatives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a smooth periodic function is sampled sufficiently and represented in
its Fourier modes, increasing the retained mode limit can make the
approximation converge rapidly. In ideal settings, spectral accuracy means
the error decreases faster than any fixed power of the number of modes for
very smooth functions; for analytic functions the decay can be exponential.
These rates rely on smooth periodic data and a suitable coefficient
representation. Corners, nonperiodic seams, coordinate degeneracies, or
discontinuous derivatives reduce the rate.

Differentiation changes the convergence picture because each mode is
weighted by its frequency. If coefficient magnitudes decay like
:math:`|c_m|`, the derivative coefficients scale like :math:`|m c_m|`, and the
second derivative like :math:`|m^2c_m|`. A tail that is negligible in position
may not be negligible in curvature. This is especially relevant for offset
geometry, where curvature can determine local folding, and for normals,
which are formed from derivatives then normalized.

Convergence should therefore be assessed for the quantities the application
actually uses. If the task is only to visualize position, compare pointwise
shape errors. If it uses normals, compare normals and check their orientation.
If it uses area or volume, compare the integrals under angular refinement. If
it uses curvature or differentiation for optimization, compare those values
and the resulting gradients. A stable-looking surface plot alone is weak
evidence for derivative convergence.

Evaluating and validating a Fourier surface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A careful workflow for a Fourier-defined stellarator surface is:

#. Confirm the input convention: angular units and periods, signs in the
   phase, field-period scaling, coefficient normalization, mode ordering,
   and symmetry assumptions.
#. Pair every coefficient with its explicit :math:`(m,n)` mode. Do not infer
   mode identity from a flattened index unless the ordering is verified.
#. Evaluate the cylindrical series and convert to Cartesian coordinates
   using the documented coordinate convention.
#. Differentiate with respect to each angle, including both derivatives of
   the Fourier terms and derivatives of the cylindrical basis when forming
   Cartesian derivatives.
#. Check periodicity and the intended stellarator symmetry numerically at
   representative points.
#. Increase evaluation resolution and compare positions, tangent vectors,
   normals, areas, and any downstream quantities needed by the application.
#. Inspect coefficient magnitudes and high-mode contributions, but treat
   coefficient decay as diagnostic evidence rather than proof of accuracy.

Some practical diagnostic plots are useful. Plot each coefficient family
against mode number to identify unexpectedly large high-frequency terms.
Plot the surface from multiple angular resolutions to reveal aliasing or
undersampling. Compare normal directions and local area scale between
resolutions; abrupt flips or collapses can indicate orientation mistakes,
parameter degeneracy, or numerical instability. These checks should include
the seam of periodic coordinates, where indexing and endpoint errors often
appear.

For a family of surfaces, inspect how each coefficient varies with the
radial-like label as well as across mode number. Rapid radial oscillation
may reflect real structure, noisy input, or an interpolation problem. It is
not resolved simply by increasing the angular sample count. Angular
resolution, radial interpolation, and geometric fitting are distinct error
sources and should be varied separately where possible.

Limits of the representation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Fourier expansion describes geometry in a chosen parameterization. It
does not by itself guarantee that the represented surface is embedded,
non-self-intersecting, star-shaped, or physically consistent with an
equilibrium. A finite series can fold through itself, have a negative
cylindrical radius in an unintended region, or develop a nearly degenerate
parameterization. Those properties must be checked from the evaluated
geometry and, where relevant, from physical modeling assumptions.

Nor does a good Fourier fit prove the underlying data are correct. The
series may faithfully reproduce an incorrect input, or a fit may match
sample points while behaving badly between them. Representation error,
sampling error, conversion error, and physical-model error should be kept
conceptually separate. Chapter 7 discusses flux labels and equilibrium
context; Chapter 8 discusses interpolation and fitting.

Summary and bridge to Chapter 7
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fourier modes turn periodic angular variation into a sum of basis waves.
For this project's VMEC-like surfaces, cylindrical radius is expanded in
cosine terms and vertical position in sine terms, with explicit mode vectors
and a toroidal phase that includes the field-period count. The exact
convention must be confirmed when exchanging data. Differentiation is
analytic for the finite series, but high modes amplify derivative sensitivity.
Truncation omits shape detail, and inadequate sampling causes aliasing;
therefore resolution should be checked for positions and every downstream
quantity of interest.

Chapter 7 places these representations in their equilibrium context. It
explains what the radial-like surface label means, how nested surfaces and
the magnetic axis enter, and which physical interpretations do—and do
not—follow from a geometric Fourier representation.


.. jax-sbgeom documentation master file, created by
   sphinx-quickstart on Thu Jan  8 13:19:34 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to jax-sbgeom's documentation!
======================================

.. raw:: html

   <section class="home-hero">
     <div class="home-hero-copy">
       <p class="home-eyebrow">Differentiable geometry for fusion engineering</p>
       <p class="home-lede">From equilibrium surfaces to simulation-ready meshes.</p>
       <p class="home-intro">jax-sbgeom is a JAX-based toolkit for representing, extending, analyzing, and meshing stellarator geometry.</p>
       <div class="home-actions">
         <a class="home-button home-button-primary" href="theory.html">Start with the theory</a>
         <a class="home-button home-button-secondary" href="flux_surfaces.html">Explore the workflows</a>
       </div>
     </div>
     <div class="home-orbit" aria-hidden="true">
       <span class="orbit orbit-one"></span>
       <span class="orbit orbit-two"></span>
       <span class="orbit orbit-three"></span>
       <span class="orbit-core"></span>
     </div>
   </section>

Explore the documentation
-------------------------

Choose a path into the project. The theory guides build understanding from
the ground up; the topic pages and API reference help you get work done.

.. raw:: html

   <div class="home-grid">
     <a class="home-card" href="theory.html">
       <span class="home-card-kicker">Beginner guide</span>
       <strong>Understand the geometry</strong>
       <span>Build intuition for surfaces, coils, fields, meshes, and the mathematics behind them.</span>
       <span class="home-card-link">Read the guide <span aria-hidden="true">→</span></span>
     </a>
     <a class="home-card" href="advanced_mathematics.html">
       <span class="home-card-kicker">Advanced reference</span>
       <strong>Study the mathematics</strong>
       <span>Explore derivations, assumptions, numerical limits, and links from theory to implementation.</span>
       <span class="home-card-link">Open the reference <span aria-hidden="true">→</span></span>
     </a>
     <a class="home-card" href="flux_surfaces.html">
       <span class="home-card-kicker">Topic guide</span>
       <strong>Work with flux surfaces</strong>
       <span>Learn the surface representations, extensions, conversions, and meshing workflows.</span>
       <span class="home-card-link">Explore surfaces <span aria-hidden="true">→</span></span>
     </a>
     <a class="home-card" href="coils.html">
       <span class="home-card-kicker">Topic guide</span>
       <strong>Build coil geometry</strong>
       <span>Work with coil curves, finite-size cross-sections, frames, and magnetic fields.</span>
       <span class="home-card-link">Explore coils <span aria-hidden="true">→</span></span>
     </a>
     <a class="home-card" href="examples.html">
       <span class="home-card-kicker">Hands-on</span>
       <strong>Follow an example</strong>
       <span>Explore notebooks that demonstrate common surface and coil workflows.</span>
       <span class="home-card-link">Open examples <span aria-hidden="true">→</span></span>
     </a>
     <a class="home-card" href="api_reference.html">
       <span class="home-card-kicker">Reference</span>
       <strong>Find an API</strong>
       <span>Look up modules, classes, functions, arguments, and return values.</span>
       <span class="home-card-link">Browse the API <span aria-hidden="true">→</span></span>
     </a>
   </div>

What the library helps you do
-----------------------------

* Evaluate and differentiate VMEC-style Fourier surfaces.
* Extend geometry beyond the last closed flux surface using normal or
  custom extension methods.
* Fit and convert surfaces, including equal-arclength parameterizations.
* Construct layered surface and tetrahedral volume meshes.
* Represent discrete and Fourier coils, build finite-size coil geometry,
  and evaluate filament magnetic fields.
* Support coil-winding optimization, mesh-distance queries, BVH traversal,
  and spline interpolation.

Why jax-sbgeom?
---------------

Stellarator workflows need geometry that can move between physical models and
engineering tools. jax-sbgeom focuses on geometry beyond the plasma boundary,
differentiable representations for sensitivity workflows, and structured
volume meshes for layered regions. It complements equilibrium solvers and
downstream simulation software; it does not replace them.

Installation
------------

Install the package from the repository:

.. code-block:: console

   pip install .

Install `JAX <https://docs.jax.dev/en/latest/installation.html>`_ with the
backend appropriate for your hardware. Some examples use
`PyVista <https://pyvista.org/>`_ for visualization:

.. code-block:: console

   pip install 'pyvista[all]'

The examples require VMEC data, which is not included in this repository.

.. toctree::
   :hidden:
   :maxdepth: 2

   flux_surfaces
   coils
   theory
   advanced_mathematics
   examples
   api_reference



Advanced mathematics for stellarator geometry
=============================================

This guide is a detailed mathematical companion to :doc:`theory`, the
beginner's guide. It develops the mathematical structures, assumptions, and
numerical limits behind the geometry algorithms used in :code:`jax-sbgeom`.
The chapters move from foundations through stellarator surfaces, coils,
fields, meshes, differentiation, numerical validation, and the implementation.
The material is divided into focused pages so readers can study one topic
without loading the entire reference at once.

Audience and prerequisites
--------------------------

The beginner's guide is the recommended starting point for readers with no
mathematics background. The early advanced chapters introduce the required
linear algebra and calculus. Readers do not need prior differential geometry,
though the later chapters use equations more often and build on functions,
vectors, derivatives, and integrals.

Suggested reading routes
~~~~~~~~~~~~~~~~~~~~~~~~

* **Surface representation, equilibrium data, and fitting:**
  :doc:`advanced_fourier`, :doc:`advanced_equilibrium`, and
  :doc:`advanced_numerics`.
* **Surface metrics, area, volume, and layers:**
  :doc:`advanced_calculus`, :doc:`advanced_curvature`,
  :doc:`advanced_integrals`, and :doc:`advanced_meshes`.
* **Coil geometry, frames, and magnetic fields:** :doc:`advanced_coils`,
  with sensitivity and numerical checks in
  :doc:`advanced_differentiation` and :doc:`advanced_numerics`.
* **Meshes and geometry export:** :doc:`advanced_meshes` and
  :doc:`advanced_implementation`.
* **Differentiation and optimization:** :doc:`advanced_foundations`,
  :doc:`advanced_differentiation`, and :doc:`advanced_numerics`.

The chapters retain their original numbering. Each page includes a local
contents list, and the navigation below provides the complete sequence.

.. toctree::
   :maxdepth: 1
   :caption: Advanced mathematics

   advanced_foundations
   advanced_calculus
   advanced_curvature
   advanced_fourier
   advanced_equilibrium
   advanced_integrals
   advanced_coils
   advanced_meshes
   advanced_differentiation
   advanced_numerics
   advanced_implementation
   advanced_appendices

How the advanced page complements the beginner guide
-----------------------------------------------------

The beginner guide explains what the project's geometric ideas mean and
builds intuition without assuming mathematical preparation. The advanced
guide explains why the formulas work, what conditions make them valid, how
coordinate choices affect calculations, and how numerical approximations
change the result. Both guides use the same project terminology so readers can
move between intuitive explanations and formal derivations.

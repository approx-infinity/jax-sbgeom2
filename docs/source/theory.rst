Theory and geometry: a beginner's guide
=======================================

This guide explains the geometry behind :code:`jax-sbgeom` for readers who
may be new to mathematics. It begins with familiar pictures and examples,
introduces project terms, then explains the mathematics needed to understand
the ideas. Chapters connect the concepts to project inputs, code, and checks
that users can make. The guide is divided into five shorter pages so you can
read one topic group at a time.

For practical instructions, see :doc:`flux_surfaces` and :doc:`coils`. The
advanced mathematical treatment is in :doc:`advanced_mathematics`.

How to use this guide
---------------------

The chapters build on each other, but readers can follow the route that fits
their goal:

* **New to geometry:** Start with :doc:`theory_foundations` and
  :doc:`theory_surfaces`, then use the glossary in
  :doc:`theory_differentiation`.
* **Building a blanket or volume mesh:** Read :doc:`theory_foundations`,
  :doc:`theory_surfaces`, :doc:`theory_coils`, and :doc:`theory_meshes`.
* **Working with coils:** Read :doc:`theory_foundations` and
  :doc:`theory_coils`.
* **Using gradients or optimization:** Read :doc:`theory_foundations` and
  :doc:`theory_differentiation`.
* **Connecting geometry to a physical simulation:** Read
  :doc:`theory_surfaces`, :doc:`theory_coils`, and :doc:`theory_meshes`.

No chapter requires memorizing formulas. Symbols and units are defined where
they first appear and collected in the glossary.

.. toctree::
   :maxdepth: 1
   :caption: Beginner guide

   theory_foundations
   theory_surfaces
   theory_coils
   theory_meshes
   theory_differentiation

import numpy as np
import jax.numpy as jnp

from jax_sbgeom.flux_surfaces import ToroidalExtent
from jax_sbgeom.interfaces.blanket_creation import (
    Divertor,
    LayeredDiscreteBlanketPlasmaTransformed,
    _get_expanded_divertors,
    _divertor_angular_grids,
    _tetrahedral_angular_cell_mask,
    _mesh_tetrahedral_divertors,
    _columnwise_theta_boundaries,
    _mesh_tetrahedra_columnwise_with_gaps,
    mesh_tetrahedral_blanket_transformed_axis,
)


class _PlanarSurface:
    """Small parametrised surface adequate for topology tests."""

    def cartesian_position(self, s, theta, phi):
        return jnp.stack((theta, phi, jnp.zeros_like(theta) + s), axis=-1)

    def normal(self, s, theta, phi):
        return jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), theta.shape + (3,))


class _UnequalSpacingSurface(_PlanarSurface):
    """Planar surface whose blanket interfaces have unequal radial spacing."""

    def cartesian_position(self, s, theta, phi):
        interface_s = jnp.arange(2.0, 9.0)
        interface_z = jnp.array([0.0, 0.025, 0.525, 0.725, 0.785, 0.985, 1.045])
        z = jnp.interp(s, interface_s, interface_z)
        return jnp.stack((theta, phi, z + jnp.zeros_like(theta)), axis=-1)


class _PeriodicSurface:
    """Simple periodic surface for checking shared mesh vertex indices."""

    def cartesian_position(self, s, theta, phi):
        radius = jnp.where(s == 0.0, 0.0, s)
        return jnp.stack(
            (radius * jnp.cos(theta), radius * jnp.sin(theta), phi), axis=-1
        )


def _assert_watertight(faces):
    edges = np.sort(
        np.concatenate((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (0, 2)]), axis=0), axis=1
    )
    _, occurrences = np.unique(edges, axis=0, return_counts=True)
    assert np.all(occurrences == 2)


def test_replicated_divertor_is_clipped_to_model_and_meshes_closed_volumes():
    divertor = Divertor(0.0, 0.5, 0.0, 0.4, ("Armor", "HeatSink"), (0.003, 0.02), replicate=4)
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=10,
        n_phi=10,
        resolution_layers=(2, 2, 2),
        toroidal_extent=ToroidalExtent(0.0, jnp.pi / 5),
        divertors=(divertor,),
    )

    # Replication is defined in global 360-degree coordinates: only the copy at
    # zero intersects this 36-degree model.
    assert len(_get_expanded_divertors(blanket.divertors, blanket.toroidal_extent)) == 1
    meshes = blanket.volume_surface_meshes(_PlanarSurface())
    assert [material for _, _, material in meshes] == [None, None, "Armor", "HeatSink"]
    for _, faces, _ in meshes:
        _assert_watertight(np.asarray(faces))


def test_full_toroidal_extent_is_accepted_for_a_full_divertor():
    divertor = Divertor(0.0, 0.5, 0.0, ToroidalExtent.full(), ("Armor",), (0.003,))
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=8,
        n_phi=8,
        resolution_layers=(2, 2),
        toroidal_extent=ToroidalExtent.full(),
        divertors=(divertor,),
    )
    meshes = blanket.volume_surface_meshes(_PlanarSurface())
    assert [material for _, _, material in meshes] == [None, "Armor"]


def test_divertor_uses_blanket_boundaries_at_its_poloidal_and_toroidal_cuts():
    """The divertor stack must span the same radial range as the removed blanket."""
    divertor = Divertor(0.2, 0.5, 0.1, 0.4, ("Armor", "HeatSink"), (0.003, 0.02))
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=10,
        n_phi=10,
        resolution_layers=(2, 2, 2),
        toroidal_extent=ToroidalExtent(0.0, 1.0),
        divertors=(divertor,),
    )

    meshes = blanket.volume_surface_meshes(_PlanarSurface())
    armor_points = np.asarray(next(points for points, _, material in meshes if material == "Armor"))
    heat_sink_points = np.asarray(next(points for points, _, material in meshes if material == "HeatSink"))

    # _PlanarSurface has z=s, so the two external blanket layers run from
    # s=2 to s=4.  The old normal extrusion stopped at s=2.023 instead.
    assert np.isclose(armor_points[:, 2].min(), 2.0)
    assert np.isclose(heat_sink_points[:, 2].max(), 4.0)
    assert np.isclose(armor_points[:, 2].max(), heat_sink_points[:, 2].min())


def test_replica_intersection_handles_a_model_that_crosses_two_pi():
    divertor = Divertor(0.0, 0.5, 0.1, 0.4, ("Armor",), (0.003,))
    copies = _get_expanded_divertors((divertor,), ToroidalExtent(6.1, 6.5))
    assert len(copies) == 1
    assert np.isclose(copies[0].toroidal_start, 0.1 + 2 * np.pi)


def test_full_torus_does_not_duplicate_a_replica_at_the_periodic_seam():
    common = dict(
        poloidal_extent=0.5,
        toroidal_start=-0.1,
        toroidal_extent=0.2,
        layer_names=("Armor",),
        thicknesses=(0.003,),
        replicate=5,
    )
    divertors = (
        Divertor(poloidal_start=1.0, poloidal_end=1.5, **common),
        Divertor(poloidal_start=3.0, poloidal_end=3.5, **common),
    )
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=10,
        n_phi=10,
        resolution_layers=(2, 2),
        toroidal_extent=ToroidalExtent.full(),
        divertors=divertors,
    )

    # Each source divertor has five physical replicas; the seam copy must not
    # be emitted a second time with an equivalent start angle.
    assert len(_get_expanded_divertors(blanket.divertors, blanket.toroidal_extent)) == 10
    meshes = blanket.volume_surface_meshes(_PlanarSurface())
    assert meshes


def test_divertor_thicknesses_follow_physical_spacing_not_layer_index():
    divertor = Divertor(
        0.0, 0.5, 0.0, 0.4,
        ("Shield", "Breeding"),
        (0.25, 0.246),
    )
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=10,
        n_phi=10,
        resolution_layers=(2, 2, 2, 2, 2, 2, 2),
        toroidal_extent=ToroidalExtent(0.0, 1.0),
        divertors=(divertor,),
    )

    meshes = blanket.volume_surface_meshes(_UnequalSpacingSurface())
    shield = np.asarray(next(points for points, _, material in meshes if material == "Shield"))
    breeding = np.asarray(next(points for points, _, material in meshes if material == "Breeding"))

    # The first and last point blocks are the inner and outer boundaries.
    # Compare corresponding vertices, not the total point count (which also
    # includes preserved blanket interfaces used as side faces).
    n_surface_points = 10 * 10
    shield_width = shield[-n_surface_points:, 2] - shield[:n_surface_points, 2]
    breeding_width = breeding[-n_surface_points:, 2] - breeding[:n_surface_points, 2]
    ratio = np.median(shield_width / breeding_width)
    assert np.isclose(ratio, 0.25 / 0.246, rtol=1e-6)


def test_slanted_tetrahedral_footprint_keeps_angular_cells_conformal():
    divertor = Divertor(
        poloidal_start=0.5,
        poloidal_extent=0.4,
        toroidal_start=0.0,
        toroidal_extent=1.0,
        layer_names=("Armor",),
        thicknesses=(0.003,),
        poloidal_end=1.5,
    )
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=12,
        n_phi=11,
        resolution_layers=(2, 2),
        toroidal_extent=ToroidalExtent(0.0, 1.0),
        divertors=(divertor,),
    )

    mask = _tetrahedral_angular_cell_mask(blanket, (divertor,))
    theta, phi = _divertor_angular_grids(blanket, (divertor,))
    n_phi_cells = len(phi) - 1
    assert len(mask) == len(theta) * n_phi_cells * 6
    reshaped = mask.reshape(n_phi_cells, len(theta), 6)
    assert np.all(reshaped == reshaped[..., :1])


def test_columnwise_theta_boundaries_follow_slanted_divertor_edges():
    divertor = Divertor(
        poloidal_start=0.4,
        poloidal_extent=0.6,
        toroidal_start=0.0,
        toroidal_extent=1.0,
        layer_names=("Armor",),
        thicknesses=(0.1,),
        poloidal_end=1.2,
    )
    phi = np.array([0.0, 0.5, 1.0, 1.5])

    boundaries = _columnwise_theta_boundaries(phi, 16, (divertor,), 2)

    assert boundaries.shape == (len(phi), 17)
    # The moving lower edge is represented independently in active columns.
    assert not np.allclose(boundaries[0], boundaries[1])
    assert not np.allclose(boundaries[1], boundaries[2])
    # The poloidal sector cut remains present in every column.
    np.testing.assert_allclose(boundaries[:, 8], np.pi)
    # Once outside the divertor toroidal range, the base grid is restored.
    np.testing.assert_allclose(boundaries[3], np.linspace(0.0, 2 * np.pi, 17))


def test_gap_mesh_reuses_vertices_where_adjacent_cells_touch():
    theta = np.linspace(0.0, 2 * np.pi, 5)
    phi = np.array([0.0, 0.5, 1.0])
    theta_boundaries = np.broadcast_to(theta, (len(phi), len(theta))).copy()
    # Exercise the gap-mesh code path while selecting no cells for physical
    # gaps. Coincident coordinates must be represented by the same node index.
    gap_intervals = np.zeros((2, len(phi) - 1, len(theta) - 1), dtype=bool)

    points, tetrahedra = _mesh_tetrahedra_columnwise_with_gaps(
        _PeriodicSurface(),
        s_layers=np.array([1.0, 2.0, 3.0]),
        full_angle=False,
        theta_boundaries=theta_boundaries,
        phi=phi,
        theta_gap=0.02,
        phi_gap=0.02,
        gap_intervals=gap_intervals,
    )

    points = np.asarray(points)
    tetrahedra = np.asarray(tetrahedra)
    assert tetrahedra.size
    # Duplicate coordinates with different node IDs create unpaired DAGMC
    # faces; the coordinate-key cache should leave no duplicate vertices.
    assert len(np.unique(np.round(points, decimals=12), axis=0)) == len(points)


def test_tetrahedral_divertor_interface_shares_faces_with_blanket():
    divertor = Divertor(
        poloidal_start=0.2,
        poloidal_extent=0.5,
        toroidal_start=0.1,
        toroidal_extent=0.4,
        layer_names=("Armor", "HeatSink"),
        thicknesses=(0.5, 0.5),
    )
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=10,
        n_phi=10,
        resolution_layers=(2, 2, 2),
        toroidal_extent=ToroidalExtent(0.0, 1.0),
        divertors=(divertor,),
    )
    (points, connectivity), blocks = _mesh_tetrahedral_divertors(
        _PlanarSurface(),
        blanket,
        s_power_sampling=2,
        layer_names=("BlanketInner", "BlanketOuter"),
        divertor_layer_names=divertor.layer_names,
        include_plasma=False,
        return_blocks=True,
    )

    connectivity = np.asarray(connectivity)
    blanket_blocks = {"BlanketInner", "BlanketOuter"}
    divertor_blocks = {"Armor", "HeatSink"}
    face_blocks = {}
    for block, element_indices in blocks.items():
        for element in connectivity[np.asarray(element_indices, dtype=int)]:
            for local_face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                face = tuple(sorted(element[list(local_face)].tolist()))
                face_blocks.setdefault(face, set()).add(block)

    assert any(
        owners & blanket_blocks and owners & divertor_blocks
        for owners in face_blocks.values()
    )


def test_individual_segment_blocks_partition_regular_blanket_mesh():
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=8,
        n_phi=8,
        resolution_layers=(2, 2, 2),
        toroidal_extent=ToroidalExtent(0.0, 1.0),
        divertors=(),
    )
    common = dict(
        flux_surface=_PlanarSurface(),
        blanket=blanket,
        s_power_sampling=2,
        include_plasma=False,
        layer_names=("Inner", "Outer"),
        poloidal_segments=2,
        toroidal_segments=2,
        segmentation_layers=("Inner", "Outer"),
        return_blocks=True,
    )

    (default_points, default_tets), default_blocks = (
        mesh_tetrahedral_blanket_transformed_axis(**common)
    )
    (segment_points, segment_tets), segment_blocks = (
        mesh_tetrahedral_blanket_transformed_axis(
            **common, enable_individual_segment=True
        )
    )

    assert set(default_blocks) == {"Inner", "Outer"}
    assert set(segment_blocks) == {
        f"{layer}_p{p}_t{t}"
        for layer in ("Inner", "Outer")
        for p in (1, 2)
        for t in (1, 2)
    }
    np.testing.assert_array_equal(default_points, segment_points)
    np.testing.assert_array_equal(default_tets, segment_tets)
    block_indices = np.concatenate([np.asarray(v) for v in segment_blocks.values()])
    np.testing.assert_array_equal(np.sort(block_indices), np.arange(len(segment_tets)))
    assert all(segment_blocks[name] for name in segment_blocks)


def test_individual_segment_blocks_work_with_divertor_mesh():
    divertor = Divertor(
        poloidal_start=0.2,
        poloidal_extent=0.5,
        toroidal_start=0.1,
        toroidal_extent=0.4,
        layer_names=("Armor",),
        thicknesses=(0.2,),
    )
    blanket = LayeredDiscreteBlanketPlasmaTransformed(
        n_theta=8,
        n_phi=8,
        resolution_layers=(2, 2, 2),
        toroidal_extent=ToroidalExtent(0.0, 1.0),
        divertors=(divertor,),
    )

    (points, tets), blocks = mesh_tetrahedral_blanket_transformed_axis(
        _PlanarSurface(),
        blanket,
        s_power_sampling=2,
        include_divertors=True,
        include_plasma=False,
        layer_names=("Inner", "Outer"),
        divertor_layer_names=("Armor",),
        poloidal_segments=2,
        toroidal_segments=2,
        segmentation_layers=("Inner", "Outer"),
        enable_individual_segment=True,
        return_blocks=True,
    )

    assert all(f"{layer}_p{p}_t{t}" in blocks
               for layer in ("Inner", "Outer")
               for p in (1, 2) for t in (1, 2))
    assert "Armor" in blocks
    block_indices = np.concatenate([np.asarray(v) for v in blocks.values()])
    np.testing.assert_array_equal(np.sort(block_indices), np.arange(len(tets)))
    assert np.asarray(points).ndim == 2

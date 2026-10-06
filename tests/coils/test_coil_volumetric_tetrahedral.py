import numpy as np
import pytest
import jax.numpy as jnp

from jax_sbgeom.coils.coil_meshing import _hexahedra_to_tetrahedra


def _tetrahedral_volumes(points, connectivity):
    tetra = np.asarray(connectivity)
    points = np.asarray(points)
    a = points[tetra[:, 0]]
    b = points[tetra[:, 1]]
    c = points[tetra[:, 2]]
    d = points[tetra[:, 3]]
    return np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0


def test_hexahedron_to_tetrahedra_fills_the_cell_without_degenerate_tets():
    # This is the vertex ordering emitted by the structured coil hexahedral
    # mesher, represented here by a unit cube.
    points = jnp.asarray([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
    ])
    hexahedra = jnp.arange(8, dtype=jnp.int32)[None, :]

    tetrahedra = _hexahedra_to_tetrahedra(points, hexahedra)
    volumes = _tetrahedral_volumes(points, tetrahedra)

    assert tetrahedra.shape == (6, 4)
    np.testing.assert_allclose(volumes.sum(), 1.0)
    assert np.all(volumes > 0.0)


def test_direct_exodus_writer_preserves_named_blocks(tmp_path):
    netcdf4 = pytest.importorskip("netCDF4")
    from jax_sbgeom.interfaces.dagmc_interface import tetrahedral_mesh_to_exodus

    points = jnp.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    connectivity = jnp.asarray([
        [0, 1, 2, 3],
        [1, 2, 3, 4],
    ], dtype=jnp.int32)
    output = tmp_path / "named_mesh.e"

    tetrahedral_mesh_to_exodus(
        points,
        connectivity,
        blocks={"Blanket": [0], "Coil": [1]},
        exodus_filename=str(output),
    )

    with netcdf4.Dataset(output) as exodus:
        names = [
            b"".join(row).decode().rstrip("\x00")
            for row in exodus.variables["eb_names"][:]
        ]
        assert names == ["Blanket", "Coil"]
        assert exodus.variables["connect1"].shape == (1, 4)
        assert exodus.variables["connect2"].shape == (1, 4)

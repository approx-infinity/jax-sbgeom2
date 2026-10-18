import numpy as np
import pytest

from jax_sbgeom.interfaces.dagmc_interface import (
    _orient_and_validate_tetrahedra,
)


def _signed_jacobians(points, cells):
    a, b, c, d = (points[cells[:, index]] for index in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))


def test_inverted_tetrahedra_are_reoriented_positive():
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    inverted = np.array([[0, 1, 3, 2]], dtype=np.int32)

    repaired_points, repaired_cells = _orient_and_validate_tetrahedra(
        points, inverted
    )

    assert _signed_jacobians(repaired_points, repaired_cells).min() > 0.0


def test_nearly_flat_tetrahedra_are_rejected():
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0e-14],
    ])
    cells = np.array([[0, 1, 2, 3]], dtype=np.int32)

    with pytest.raises(ValueError, match="degenerate/poor-quality"):
        _orient_and_validate_tetrahedra(points, cells)

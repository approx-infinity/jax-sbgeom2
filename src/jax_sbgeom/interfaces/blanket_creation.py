import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass
from jax_sbgeom.flux_surfaces import ToroidalExtent, mesh_tetrahedra, FluxSurface, FluxSurfaceFourierExtended, ParametrisedSurface
from jax_sbgeom.flux_surfaces.flux_surface_meshing import (
    _mesh_tetrahedra,
    _mesh_tetrahedra_connectivity,
    mesh_watertight_layers,
)

from functools import cached_property

import equinox as eqx
from abc import abstractmethod

# This provides a interface for creating blanket geometries around flux surfaces

class BlanketMeshStructure(eqx.Module):
    '''
    Class representing the structure of a volume blanket mesh.

    Has several convenience functions to slice the blanket and functions
    defined on the blanket.

    These should all be static fields to be able to use it under JIT. Specifically, use a ToroidalExtentStatic if JIT is required.
    '''

    n_theta : int
    '''
    Number of poloidal points in the blanket mesh.
    '''
    n_phi   : int
    '''
    Number of toroidal points in the blanket mesh.
    '''
    n_s     : int
    '''
    Number of radial points in the blanket mesh.
    '''
    include_axis : bool
    '''
    Whether the axis is included in the blanket mesh.
    '''
    full_angle   : bool
    '''
    Whether the blanket mesh covers a full torus.
    '''

    @property
    def n_phi_blocks(self):
        if self.full_angle:
            return self.n_phi
        else:
            return self.n_phi - 1
    @property
    def n_theta_blocks(self):
        return self.n_theta

    @property
    def n_layered_blocks(self):
        return self.n_s - 1

    def _norm_negative(self, layer_i : int):
        return jnp.where(layer_i < 0, self.n_layered_blocks + layer_i , layer_i)

    def _n_tet_per_block(self, layer_i : int):
        layer_i_mod = self._norm_negative(layer_i)
        return jnp.where(jnp.logical_and(layer_i_mod == 0, self.include_axis), 3, 6 )

    def n_blocks_in_layer(self, layer_i : int):
        layer_i_mod = self._norm_negative(layer_i)
        return jnp.where(jnp.logical_and(layer_i_mod == 0, self.include_axis), 3 * self.n_theta_blocks * self.n_phi_blocks, 6 * self.n_theta_blocks * self.n_phi_blocks)

    def layer_start(self, layer_i : int):
        layer_i_mod = self._norm_negative(layer_i)
        if self.include_axis:
            return 3 * self.n_theta_blocks * self.n_phi_blocks * (layer_i_mod > 0) + 6 * self.n_theta_blocks * self.n_phi_blocks * (layer_i_mod - 1) * (layer_i_mod > 0)
        else:
            return  6 * self.n_theta_blocks * self.n_phi_blocks * layer_i_mod

    def layer_slice(self, layer_i : int):
        return slice(self.layer_start(layer_i), self.layer_start(layer_i) + self.n_blocks_in_layer(layer_i))

    def reshape_to_layer(self, layer_i : int, arr : jnp.ndarray):
        '''
        Reshapes a flat array of shape (n_elements,) to the shape of the blocks in the given layer, which is (n_phi_blocks, n_theta_blocks, n_tet_per_block).
        This n_tet_per_block is 3 for the first layer if the axis is included, and 6 otherwise. For all other layers, it is 6.
        '''
        return arr[self.layer_slice(layer_i)].reshape(self.n_phi_blocks, self.n_theta_blocks, self._n_tet_per_block(layer_i))

    def reshape_without_axis(self, arr : jnp.ndarray):
        '''
        Reshapes a flat array of shape (n_elements,) to the shape of the blocks in the blanket, which is (n_layered_blocks, n_phi_blocks, n_theta_blocks, n_tet_per_block).

        Discards the first layer if an axis is present and then reshapes the last.
        '''
        if self.include_axis:
            return jax.lax.dynamic_slice(arr, start_indices = (self.layer_start(1),),slice_sizes = (self.n_elements - 3 * self.n_theta_blocks * self.n_phi_blocks)).reshape(self.n_layered_blocks - 1, self.n_phi_blocks, self.n_theta_blocks, 6)
        else:
            return arr.reshape(self.n_layered_blocks, self.n_phi_blocks, self.n_theta_blocks, 6)

    def map_radial_array_to_layers(self, arr : jnp.ndarray):
        '''
        Maps a flat array of shape (..., n_layered_blocks) to the shape of the layers in the blanket, which is (..., n_elements).
        This is useful for mapping a radial function defined on the layers to the blocks in the blanket (e.g. materials)

        Parameters
        ----------
        arr : jnp.ndarray
            The input array to map. Must have shape (..., n_layered_blocks), where n_layered_blocks is the number of layers in the blanket mesh. The last axis is the one that is mapped to the layers in the blanket.
        Returns
        -------
        jnp.ndarray
            The output array with shape (..., n_elements), where n_elements is the total number of elements in the blanket mesh. The last axis is the one that is mapped to the layers in the blanket.
        '''
        assert arr.shape[-1] == self.n_layered_blocks, f"Input array has last axis shape {arr.shape[-1]}, but expected shape is {self.n_layered_blocks}"

        return jnp.repeat(arr, self.n_blocks_in_layer(jnp.arange(self.n_layered_blocks)), axis=-1, total_repeat_length=self.n_elements)

    @property
    def n_elements(self):
        if self.include_axis:
            return 6 * self.n_theta_blocks * self.n_phi_blocks * (self.n_s - 2) + 3 * self.n_theta_blocks * self.n_phi_blocks
        else:
            return 6 * self.n_theta_blocks * self.n_phi_blocks * (self.n_s - 1)
        #return jnp.where(self.include_axis, 6 * self.n_theta_blocks * self.n_phi_blocks * (self.n_s - 2) + 3 * self.n_theta_blocks * self.n_phi_blocks, 6 * self.n_theta_blocks * self.n_phi_blocks * (self.n_s - 1))

    @property
    def n_points(self):
        return jnp.where(self.include_axis, self.n_theta * self.n_phi * (self.n_s - 1) + self.n_phi, self.n_theta * self.n_phi * self.n_s)

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Divertor:
    '''
    Class representing a parametric divertor.

    Attributes
    ----------
    poloidal_start : float
        The poloidal start angle of the divertor in radians.
    poloidal_extent : float
        The poloidal extent (width) of the divertor in radians.
    poloidal_end : float or None
        Optional poloidal start angle at the toroidal end.  When supplied,
        the divertor footprint follows a linearly varying poloidal angle in
        the positive angular direction.  This allows complementary paths,
        e.g. 85 -> 245 and 245 -> 85 through the opposite side.
    toroidal_start : float
        The toroidal start angle of the divertor in radians.
    toroidal_extent : float or ToroidalExtent
        The toroidal extent (width) of the divertor in radians, or a ToroidalExtent object.
    layer_names : tuple
        The names of the layers in the divertor.
    thicknesses : tuple
        The thicknesses of the layers in the divertor.
    replicate : int
        The number of times to replicate the divertor toroidally.
    '''
    poloidal_start: float
    poloidal_extent: float
    toroidal_start: float
    toroidal_extent: float | ToroidalExtent
    layer_names: tuple
    thicknesses: tuple
    replicate: int = 1
    poloidal_end: float | None = None

    def __post_init__(self):
        """Validate the geometric, rather than meshing, part of a divertor."""
        if self.replicate < 1:
            raise ValueError("replicate must be a positive integer")
        if self.poloidal_extent <= 0 or self.poloidal_extent > 2 * np.pi:
            raise ValueError("poloidal_extent must be in (0, 2*pi]")
        if self.poloidal_end is not None and not np.isfinite(float(self.poloidal_end)):
            raise ValueError("poloidal_end must be finite when provided")
        width = _divertor_toroidal_width(self)
        if width <= 0 or width > 2 * np.pi:
            raise ValueError("toroidal_extent must be in (0, 2*pi]")
        if width > 2 * np.pi / self.replicate + 1e-12:
            raise ValueError("toroidal_extent overlaps its toroidal replicas")
        if len(self.layer_names) == 0 or len(self.layer_names) != len(self.thicknesses):
            raise ValueError("layer_names and thicknesses must be non-empty and have equal length")
        if any(thickness <= 0 for thickness in self.thicknesses):
            raise ValueError("all divertor thicknesses must be positive")

class LayeredDiscreteBlanket(eqx.Module):
    '''
    Class representing a layered, structured, discrete blanket structure around a flux surface.
    '''

    n_theta            : int
    '''
    Number of poloidal points in the blanket mesh.
    '''

    n_phi              : int
    '''
    Number of toroidal points in the blanket mesh.
    '''

    resolution_layers  : tuple
    '''
    Tuple of number of discrete layers in each layer of the blanket. The total number of discrete layers is given by the sum of the entries in this tuple. The length of this tuple should be equal to n_layers.
    '''

    toroidal_extent    : ToroidalExtent
    '''
    Toroidal extent of the blanket. This can be a full torus, a half module, etc. depending on the application.
    '''

    divertors          : tuple = ()
    '''
    Tuple of divertors to include in the blanket.
    '''

    def __check_init__(self) :
        pass

    @property
    def n_discrete_layers(self):
        return sum(self.resolution_layers)

    @property
    def n_physical_layers(self):
        return len(self.resolution_layers)

    @abstractmethod
    def volume_mesh(parametrised_surface : ParametrisedSurface):
        ...

    @abstractmethod
    def surface_mesh(parametrised_surface : ParametrisedSurface):
        ...

    @property
    @abstractmethod
    def volume_mesh_structure(self) -> BlanketMeshStructure:
        ...

    @property
    def layer_array(self):
        '''
        Maps a flat array of shape (n_elements,) to the shape of the layers in the blanket, which is (n_layered_blocks,).
        This is useful for mapping a radial function defined on the layers to the blocks in the blanket (e.g. materials)
        '''
        return self.volume_mesh_structure.map_radial_array_to_layers(jnp.repeat(jnp.arange(self.n_physical_layers), jnp.array(self.resolution_layers), total_repeat_length=self.n_discrete_layers))

    @property
    @abstractmethod
    def s_spacing(self):
        '''
        The s spacing for the layered discrete blanket used for meshing the discrete layers. This is a radial array.
        '''
        ...


    @property
    @abstractmethod
    def flux_surface_coordinates_volume_mesh(self):
        '''
        Returns the flux surface coordinates of the vertices of the volume mesh. This is useful for mapping functions defined on the flux surface to the volume mesh (e.g. plasma profiles).
        '''
        ...


    def map_to_physical_spacing(self, d_layers : jnp.ndarray):
        '''
        Maps the s_spacing property to physical spacing, given an 1D array of the same size as the number of physical layers.
        The result has the meaning of a normal radial coordinate until s = 1.0, beyond is the distance from the lcfs. In other words,
        1.2 means a distance of 0.2 from the LCFS.

        Parameters
        ----------
        d_layers : jnp.ndarray
            Array of cumulative physical layer boundary positions. Must have length equal to the number of physical layers.
        Returns
        -------
        jnp.ndarray
            The physical spacing for the layered discrete blanket.
        '''
        assert d_layers.shape == (self.n_physical_layers,), f"Input array has shape {d_layers.shape}, but expected shape is {(self.n_physical_layers,)}"
        return self._map_to_physical_spacing(d_layers)

    @abstractmethod
    def _map_to_physical_spacing(self, d_layers : jnp.ndarray):
        ...


class LayeredDiscreteBlanketTransformed(LayeredDiscreteBlanket):
    '''
    Class representing a layered discrete blanket structure around a flux surface, where the flux surface is transformed such that s = 1.0 corresponds to the innermost layer of the blanket, s = 2.0 to the first external layer, etc.

    No volume mesh is assumed; a choice has to be made whether to include the plasma or not, which gives rise to different implementations.
    '''

    def surface_mesh(self, parametrised_surface : ParametrisedSurface):
        # The historical API returns the shared-boundary blanket mesh.  Divertor
        # geometries need per-volume closed meshes; use ``volume_surface_meshes``
        # (and, normally, create_dagmc_surface_mesh) for those.
        if self.divertors:
            meshes = self.volume_surface_meshes(parametrised_surface)
            points = jnp.concatenate([mesh[0] for mesh in meshes], axis=0)
            connectivity = []
            offset = 0
            for mesh_points, mesh_faces, _ in meshes:
                connectivity.append(mesh_faces + offset)
                offset += len(mesh_points)
            return points, connectivity
        return mesh_watertight_layers(parametrised_surface, 2.0 + jnp.arange(self.n_physical_layers), self.toroidal_extent, self.n_theta, self.n_phi)

    def volume_surface_meshes(self, parametrised_surface: ParametrisedSurface):
        """Return closed surface meshes as ``(points, triangles, material)``.

        The blanket is partitioned on a theta/phi grid that contains every
        divertor boundary.  Consequently, a divertor replaces—not overlaps—the
        blanket in its footprint, including when the model is only a toroidal
        segment of a replicated 360-degree arrangement.
        """
        return _build_divertor_volume_surface_meshes(self, parametrised_surface)


class LayeredDiscreteBlanketPlasmaTransformed(LayeredDiscreteBlanketTransformed):
    '''
    Class representing a layered discrete blanket structure around a flux surface, where the flux surface is transformed such that s = 1.0 corresponds to the innermost layer of the blanket, s = 2.0 to the first external layer, etc.

    Until s=1, it is meshed with a power-law spacing. This is done with the number of points specified in the first entry of resolution_layers (i.e., resolution_layers[0] - 1 layers).
    Then, the first external layer is placed immediately afterwards. Therefore, the total number of element layers until the first external layer is resolution_layers[0].
    The number of elements in the first external layer is resolution_layers[1], and so on.

    '''
    s_power_sampling : float = 2.0

    def volume_mesh(self, parametrised_surface : ParametrisedSurface):
        return mesh_tetrahedral_blanket_transformed_axis(parametrised_surface, self, self.s_power_sampling)

    @property
    def volume_mesh_structure(self) -> BlanketMeshStructure:
        n_s = self.n_discrete_layers + 1
        return BlanketMeshStructure(n_theta=self.n_theta, n_phi=self.n_phi, n_s = n_s, include_axis=True, full_angle=self.toroidal_extent.full_angle())

    @property
    def s_spacing(self):
        return _compute_s_spacing_transformed_axis(self, self.s_power_sampling)

    def _map_to_physical_spacing(self, d_layers : jnp.ndarray):
        assert d_layers.shape == (self.n_physical_layers,), f"Input array has shape {d_layers.shape}, but expected shape is {(self.n_physical_layers,)}"
        return compute_d_spacing_transformed_axis(self, d_layers, self.s_power_sampling)

    @property
    def flux_surface_coordinates_volume_mesh(self):
        '''
        Returns the flux surface coordinates of the vertices of the volume mesh. This is useful for mapping functions defined on the flux surface to the volume mesh (e.g. plasma profiles).
        '''
        from jax_sbgeom.flux_surfaces.flux_surface_meshing import _mesh_tetrahedra_points_coordinates
        return _mesh_tetrahedra_points_coordinates(self.s_spacing, True, self.toroidal_extent.start, self.toroidal_extent.end, self.toroidal_extent.full_angle(), self.n_theta, self.n_phi)





@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DiscreteFiniteSizeCoilSet:
    '''
    Class representing a set of discrete finite size coils forming a coilset for blanket creation.

    Attributes
    -------
    n_points_per_coil : int
        Number of discrete points per coil
    toroidal_extent : ToroidalExtent
        Toroidal extent of the coilset
    width_R : float
        Radial width of the finite sized coils
    width_phi : float
        Toroidal width of the finite sized coils
    '''
    n_points_per_coil : int
    toroidal_extent   : ToroidalExtent
    width_R : float
    width_phi : float

def _compute_layer_slice(n_discrete_layers : int, n_theta : int, n_phi : int, layer_i : int):
    if layer_i < 0:
        layer_i = n_discrete_layers + layer_i
    if layer_i >= n_discrete_layers:
        raise ValueError(f"Layer {layer_i} is out of bounds for {n_discrete_layers} layers.")
    layer_wedge = 3 * n_theta * ( n_phi - 1)
    layer_else = 6 *  n_theta  * (n_phi - 1)
    dedge = 0
    if layer_i == 0:
        layer_blocks = slice(0, layer_wedge)
    else:
        layer_blocks = slice(layer_wedge + (layer_i - 1) * layer_else + dedge, layer_wedge +  layer_i * layer_else - dedge)
    return layer_blocks

def _divertor_toroidal_width(divertor: Divertor) -> float:
    """Return a divertor width, accepting ``ToroidalExtent.full()`` as shorthand."""
    extent = divertor.toroidal_extent
    if isinstance(extent, ToroidalExtent):
        return float(extent.end - extent.start)
    return float(extent)


def _angular_interval_contains(values, start, extent):
    """Membership in a positive angular interval, including a wrapping interval."""
    values = np.asarray(values)
    start = np.mod(np.asarray(start), 2 * np.pi)
    if extent >= 2 * np.pi - 1e-12:
        return np.ones_like(values, dtype=bool)
    return np.mod(values - start, 2 * np.pi) <= extent + 1e-12


def _divertor_poloidal_start(divertor, phi):
    """Poloidal lower edge, optionally following a toroidal trajectory."""
    if divertor.poloidal_end is None:
        return jnp.asarray(divertor.poloidal_start)
    width = _divertor_toroidal_width(divertor)
    fraction = jnp.clip(
        ((phi - divertor.toroidal_start) % (2 * jnp.pi)) / width,
        0.0, 1.0,
    )
    # Always take the positive angular branch.  In particular, 245 -> 85 is
    # the 200-degree path (245 -> 445), not the -160-degree path, otherwise
    # the two complementary divertors cross halfway through the period.
    poloidal_delta = (divertor.poloidal_end - divertor.poloidal_start) % (2 * jnp.pi)
    return divertor.poloidal_start + fraction * poloidal_delta


def _get_divertor_mask(theta, phi, divertors):
    '''
    Computes a mask indicating if a point (theta, phi) is within any divertor.

    Parameters
    ----------
    theta : jnp.ndarray
        Poloidal angles in radians.
    phi : jnp.ndarray
        Toroidal angles in radians.
    divertors : tuple of Divertor
        The divertors to check.
    Returns
    -------
    jnp.ndarray
        Boolean mask of the same shape as theta/phi.
    '''
    mask = jnp.zeros_like(theta, dtype=bool)
    for div in divertors:
        # Poloidal check with wrapping
        theta_norm = theta % (2 * jnp.pi)
        div_p_start = _divertor_poloidal_start(div, phi) % (2 * jnp.pi)
        p_end = div_p_start + div.poloidal_extent

        p_mask = jnp.where(p_end > 2 * jnp.pi,
                           (theta_norm >= div_p_start) | (theta_norm <= p_end % (2 * jnp.pi)),
                           (theta_norm >= div_p_start) & (theta_norm <= p_end))

        # Toroidal check with replication
        delta = 2 * jnp.pi / div.replicate
        phi_rel = (phi - div.toroidal_start) % delta
        t_mask = phi_rel <= _divertor_toroidal_width(div)

        mask = mask | (p_mask & t_mask)
    return mask

def _get_expanded_divertors(divertors, blanket_toroidal_extent):
    '''
    Expand global-360-degree replicas and retain only copies intersecting the
    (possibly unwrapped) blanket toroidal interval.
    '''
    expanded = []
    period = 2 * np.pi
    b_start = float(blanket_toroidal_extent.start)
    b_end = float(blanket_toroidal_extent.end)
    for div in divertors:
        delta = period / div.replicate
        width = _divertor_toroidal_width(div)
        # A copy that crosses the 0/2*pi seam can be found twice below: once
        # with a negative start and once with its equivalent start in the
        # next turn.  The angular mesh uses periodic membership, so retaining
        # both copies would make them occupy the same cells and look like an
        # overlap.
        seen_periodic_starts = set()
        for k in range(div.replicate):
            start_0 = (float(div.toroidal_start) + k * delta) % period
            # A partial blanket may straddle 0/2pi.  Translate the global copy
            # by whole turns before testing overlap in the model's coordinates.
            first_turn = int(np.floor((b_start - (start_0 + width)) / period))
            last_turn = int(np.ceil((b_end - start_0) / period))
            for turn in range(first_turn, last_turn + 1):
                start = start_0 + turn * period
                if start < b_end - 1e-12 and start + width > b_start + 1e-12:
                    periodic_key = round(start % period, 12)
                    if periodic_key in seen_periodic_starts:
                        continue
                    seen_periodic_starts.add(periodic_key)
                    expanded.append(Divertor(
                        poloidal_start=div.poloidal_start,
                        poloidal_extent=div.poloidal_extent,
                        poloidal_end=div.poloidal_end,
                        toroidal_start=start,
                        toroidal_extent=width,
                        layer_names=div.layer_names,
                        thicknesses=div.thicknesses,
                        replicate=1,
                    ))
    return expanded


def _angular_grid(start, end, count, boundaries, closed):
    """Create a monotonically increasing mesh grid containing relevant edges."""
    period = 2 * np.pi
    if closed:
        base = np.linspace(0.0, period, count, endpoint=False)
        values = list(base)
        for value in boundaries:
            value = float(value) % period
            values.append(value)
        return np.array(sorted(set(np.round(values, 14))), dtype=float)

    # A non-full model is represented on its unwrapped [start, end] interval.
    base = np.linspace(start, end, count, endpoint=True)
    values = list(base) + [start, end]
    for value in boundaries:
        for candidate in (float(value) % period, float(value) % period + period):
            if start + 1e-12 < candidate < end - 1e-12:
                values.append(candidate)
    return np.array(sorted(set(np.round(values, 14))), dtype=float)


def _component_shell(inner, outer, selected, theta_closed, phi_closed, side_surfaces=()):
    """Triangulate the boundary of a selected structured shell.

    ``selected`` is indexed [theta cell, phi cell].  Radial faces are emitted
    wherever the neighbouring cell is not selected, giving a watertight surface
    for arbitrary unions of angular cells.
    """
    n_theta, n_phi = inner.shape[:2]
    theta_cells = n_theta if theta_closed else n_theta - 1
    phi_cells = n_phi if phi_closed else n_phi - 1
    assert selected.shape == (theta_cells, phi_cells)
    radial_surfaces = (inner, *side_surfaces, outer)
    points = np.concatenate([surface.reshape(-1, 3) for surface in radial_surfaces])
    faces = []

    def index(radial, i, j):
        return radial * n_theta * n_phi + (i % n_theta) * n_phi + (j % n_phi)

    def add_quad(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    def chosen(i, j):
        if i < 0 or i >= theta_cells or j < 0 or j >= phi_cells:
            return False
        return bool(selected[i, j])

    for i in range(theta_cells):
        ip = (i + 1) % n_theta
        for j in range(phi_cells):
            if not selected[i, j]:
                continue
            jp = (j + 1) % n_phi
            # inner and outer radial faces
            add_quad(index(0, i, j), index(0, ip, j), index(0, ip, jp), index(0, i, jp))
            outer_radial = len(radial_surfaces) - 1
            add_quad(index(outer_radial, i, j), index(outer_radial, i, jp),
                     index(outer_radial, ip, jp), index(outer_radial, ip, j))
            # Theta and phi cut faces.  Split them at each supplied radial
            # interface so they can share the blanket's tessellation exactly.
            if not chosen((i - 1) % theta_cells if theta_closed else i - 1, j):
                for radial in range(len(radial_surfaces) - 1):
                    add_quad(index(radial, i, j), index(radial, i, jp),
                             index(radial + 1, i, jp), index(radial + 1, i, j))
            if not chosen((i + 1) % theta_cells if theta_closed else i + 1, j):
                for radial in range(len(radial_surfaces) - 1):
                    add_quad(index(radial, ip, j), index(radial + 1, ip, j),
                             index(radial + 1, ip, jp), index(radial, ip, jp))
            # phi- and phi+ sides
            if not chosen(i, (j - 1) % phi_cells if phi_closed else j - 1):
                for radial in range(len(radial_surfaces) - 1):
                    add_quad(index(radial, i, j), index(radial + 1, i, j),
                             index(radial + 1, ip, j), index(radial, ip, j))
            if not chosen(i, (j + 1) % phi_cells if phi_closed else j + 1):
                for radial in range(len(radial_surfaces) - 1):
                    add_quad(index(radial, i, jp), index(radial, ip, jp),
                             index(radial + 1, ip, jp), index(radial + 1, i, jp))
    return jnp.asarray(points), jnp.asarray(np.asarray(faces, dtype=np.int32))


def _build_divertor_volume_surface_meshes(blanket, surface):
    """Build closed blanket and divertor volume surfaces for DAGMC export."""
    expanded = _get_expanded_divertors(blanket.divertors, blanket.toroidal_extent)
    theta_edges = [d.poloidal_start for d in expanded] + [d.poloidal_start + d.poloidal_extent for d in expanded]
    phi_edges = [d.toroidal_start for d in expanded] + [d.toroidal_start + _divertor_toroidal_width(d) for d in expanded]
    theta = _angular_grid(0.0, 2 * np.pi, blanket.n_theta, theta_edges, closed=True)
    phi_start, phi_end = float(blanket.toroidal_extent.start), float(blanket.toroidal_extent.end)
    phi_closed = blanket.toroidal_extent.full_angle()
    phi = _angular_grid(phi_start, phi_end, blanket.n_phi, phi_edges, closed=phi_closed)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    theta_centres = (theta + np.roll(theta, -1)) / 2
    theta_centres[-1] = (theta[-1] + theta[0] + 2 * np.pi) / 2
    if phi_closed:
        phi_centres = (phi + np.roll(phi, -1)) / 2
        phi_centres[-1] = (phi[-1] + phi[0] + 2 * np.pi) / 2
    else:
        phi_centres = (phi[:-1] + phi[1:]) / 2
    tc, pc = np.meshgrid(theta_centres, phi_centres, indexing="ij")

    masks = []
    for divertor in expanded:
        poloidal_start = _divertor_poloidal_start(divertor, pc)
        masks.append(_angular_interval_contains(tc, poloidal_start, divertor.poloidal_extent) &
                     _angular_interval_contains(pc, divertor.toroidal_start, _divertor_toroidal_width(divertor)))
    occupied = np.any(masks, axis=0) if masks else np.zeros_like(tc, dtype=bool)
    if len(masks) > 1:
        count = np.sum(np.stack(masks), axis=0)
        if np.any(count > 1):
            raise ValueError("overlapping divertor footprints are not supported")

    # Flux-surface values 2, 3, ... are the existing blanket interfaces.
    blanket_interfaces = [
        np.asarray(surface.cartesian_position(2.0 + layer, jnp.asarray(tt), jnp.asarray(pp)))
        for layer in range(blanket.n_physical_layers)
    ]
    # A divertor replaces the complete radial stack in its footprint.  Its
    # first and last boundaries must therefore be the *same sampled surfaces*
    # as the blanket's first and last boundaries.  Extruding from the inner
    # surface by the nominal divertor thicknesses creates gaps at the theta and
    # phi cut faces whenever the blanket's transformed surfaces do not have
    # exactly that radial spacing.
    #
    # Thicknesses specify the allocation of the replaced stack among divertor
    # materials.  Interpolate by the *physical* distance between the sampled
    # blanket interfaces, rather than by interface index.  The latter makes a
    # layer that happens to overlap the large blanket breeding layer appear
    # much thicker than its requested thickness.
    n_blanket_layers = len(blanket_interfaces) - 1
    interface_stack = np.asarray(blanket_interfaces)
    # Use one representative spacing for each blanket interval.  Selecting a
    # different interval independently at every angular point can introduce
    # folded radial blocks when the surface spacing varies slightly over the
    # torus, producing valid edge counts but invalid DAGMC ray intersections.
    interface_distances = np.median(
        np.linalg.norm(np.diff(interface_stack, axis=0), axis=-1),
        axis=(1, 2),
    )
    cumulative_distances = np.concatenate(
        (np.array([0.0]), np.cumsum(interface_distances)),
    )
    total_distances = cumulative_distances[-1]

    def divertor_interface(fraction):
        """Return a point at ``fraction`` of the local physical stack path."""
        if fraction >= 1.0 - 1e-12:
            return blanket_interfaces[-1]

        target = fraction * total_distances
        result = np.array(blanket_interfaces[0], copy=True)
        for index in range(n_blanket_layers):
            lower_distance = cumulative_distances[index]
            upper_distance = cumulative_distances[index + 1]
            denominator = max(upper_distance - lower_distance, 1e-15)
            weight = np.clip((target - lower_distance) / denominator, 0.0, 1.0)
            candidate = (blanket_interfaces[index]
                         + weight
                         * (blanket_interfaces[index + 1] - blanket_interfaces[index]))
            if lower_distance <= target <= upper_distance:
                result = candidate
        return result

    # Keep the radial locations of every divertor material boundary.  These
    # boundaries must also subdivide the blanket cut faces: otherwise a
    # divertor face can terminate in the middle of a blanket face, creating a
    # non-conformal T-junction that different DAGMC ray tracers may resolve
    # differently.
    divertor_interfaces = []
    divertor_specs = []
    for divertor, mask in zip(expanded, masks):
        total_thickness = float(sum(divertor.thicknesses))
        fraction = 0.0
        for name, thickness in zip(divertor.layer_names, divertor.thicknesses):
            start_fraction = fraction
            inner = divertor_interface(start_fraction)
            fraction += float(thickness) / total_thickness
            outer = divertor_interface(fraction)
            divertor_specs.append((name, mask, start_fraction, fraction, inner, outer))
            if start_fraction > 1e-12:
                divertor_interfaces.append((start_fraction, inner))
            if fraction < 1.0 - 1e-12:
                divertor_interfaces.append((fraction, outer))

    # Remove repeated copies of the same radial boundary (all toroidal
    # divertor replicas use the same radial interpolation) while preserving
    # increasing radial order.
    unique_divertor_interfaces = []
    for fraction, interface in sorted(divertor_interfaces, key=lambda item: item[0]):
        if not any(abs(fraction - previous_fraction) <= 1e-12
                   for previous_fraction, _ in unique_divertor_interfaces):
            unique_divertor_interfaces.append((fraction, interface))

    meshes = []
    for layer in range(blanket.n_physical_layers - 1):
        lower = cumulative_distances[layer] / total_distances
        upper = cumulative_distances[layer + 1] / total_distances
        side_surfaces = tuple(
            interface
            for fraction, interface in unique_divertor_interfaces
            if lower + 1e-12 < fraction < upper - 1e-12
        )
        meshes.append((*_component_shell(
            blanket_interfaces[layer], blanket_interfaces[layer + 1],
            ~occupied, True, phi_closed, side_surfaces,
        ), None))

    for name, mask, start_fraction, fraction, inner, outer in divertor_specs:
        # Preserve every blanket interface crossed by this material layer
        # in its side faces.  These coordinates are reused verbatim by the
        # adjacent blanket cut faces, in both angular directions.
        start_distance = start_fraction * total_distances
        end_distance = fraction * total_distances
        side_surfaces = tuple(
            blanket_interfaces[i]
            for i in range(1, n_blanket_layers)
            if start_distance < cumulative_distances[i] < end_distance
        )
        meshes.append((*_component_shell(inner, outer, mask, True, phi_closed, side_surfaces), name))
    return [mesh for mesh in meshes if len(mesh[1])]

def _compute_s_spacing_transformed_axis(blanket : LayeredDiscreteBlanket, s_power_sampling : int):
    '''
    Computes the s spacing for the layered discrete blanket in s for in [0, 1 + n_layers].

    Parameters
    ----------
    blanket : LayeredDiscreteBlanket
        The layered discrete blanket to compute the spacing for.
    s_power_sampling : int
        The power to which the radial coordinate s is raised when sampling.
        Higher values lead to more points near the inner layers.
    Returns
    -------
    jnp.ndarray
        The s spacing for the layered discrete blanket.

    '''
    inner_blanket_spacing = jnp.linspace(0.0, 1.0, blanket.resolution_layers[0]) ** s_power_sampling
    s_layers              = jnp.concatenate([inner_blanket_spacing, jnp.concatenate([jnp.linspace(2.0 + i, 3.0 + i, blanket.resolution_layers[i  + 1], endpoint=False) for i in range(blanket.n_physical_layers - 1)], axis=0), jnp.array([1.0 + blanket.n_physical_layers])])
    return s_layers



def compute_d_spacing_transformed_axis(blanket : LayeredDiscreteBlanket, d_layers : jnp.ndarray, s_power_sampling : int):
    '''
    Computes the d spacing for the layered discrete blanket in physical coordinates.


    Parameters
    ----------
    blanket : LayeredDiscreteBlanket
        The layered discrete blanket to compute the spacing for.
    d_layers : jnp.ndarray
        Array of cumulative physical layer boundary positions. Must have length equal to blanket.n_physical_layers.
    s_power_sampling : int
        The power to which the radial coordinate s is raised when sampling.
        Higher values lead to more points near the inner layers.
    Returns
    -------
    jnp.ndarray
        The d spacing for the layered discrete blanket.
    '''
    inner_blanket_spacing = jnp.linspace(0.0, 1.0, blanket.resolution_layers[0]) ** s_power_sampling

    d_spacing             = jnp.concatenate([inner_blanket_spacing, jnp.concatenate([jnp.linspace(d_layers[i], d_layers[i+1], blanket.resolution_layers[i  + 1], endpoint=False) for i in range(blanket.n_physical_layers - 1)], axis=0), jnp.array([d_layers[-1]])])
    return d_spacing

def _tetrahedral_parameter_coordinates(s_layers, blanket, include_axis=True):
    """Return parameter coordinates matching the structured tetrahedral mesh."""
    from jax_sbgeom.flux_surfaces.flux_surface_meshing import _mesh_tetrahedra_points_coordinates

    return _mesh_tetrahedra_points_coordinates(
        jnp.asarray(s_layers),
        include_axis,
        blanket.toroidal_extent.start,
        blanket.toroidal_extent.end,
        bool(blanket.toroidal_extent.full_angle()),
        blanket.n_theta,
        blanket.n_phi,
    )


def _periodic_angle_mean(values):
    """Return the circular mean of angles in radians in ``[0, 2*pi)``."""
    values = np.asarray(values)
    return float(np.mod(
        np.arctan2(np.mean(np.sin(values)), np.mean(np.cos(values))),
        2 * np.pi,
    ))


def _divertor_angular_grids(blanket, divertors):
    """Return the angular grids shared by DAGMC and tetrahedral meshes."""
    theta_edges = [d.poloidal_start for d in divertors]
    theta_edges += [d.poloidal_start + d.poloidal_extent for d in divertors]
    theta = _angular_grid(0.0, 2 * np.pi, blanket.n_theta, theta_edges, closed=True)
    phi_edges = [d.toroidal_start for d in divertors]
    phi_edges += [d.toroidal_start + _divertor_toroidal_width(d) for d in divertors]
    phi = _angular_grid(
        float(blanket.toroidal_extent.start),
        float(blanket.toroidal_extent.end),
        blanket.n_phi,
        phi_edges,
        closed=bool(blanket.toroidal_extent.full_angle()),
    )
    return theta, phi


def _mesh_tetrahedra_angular_grid(flux_surface, s_layers, include_axis,
                                  full_angle, theta, phi):
    """Create structured tetrahedra on explicit, possibly nonuniform grids."""
    theta = jnp.asarray(theta)
    phi = jnp.asarray(phi)
    connectivity = _mesh_tetrahedra_connectivity(
        len(s_layers), include_axis, full_angle, len(theta), len(phi)
    )
    if include_axis:
        s_mesh, theta_mesh, phi_mesh = jnp.meshgrid(
            jnp.asarray(s_layers)[1:], theta, phi, indexing="ij"
        )
        axis = jnp.zeros(len(phi))
        coordinates = (
            jnp.concatenate((axis, s_mesh.ravel())),
            jnp.concatenate((axis, theta_mesh.ravel())),
            jnp.concatenate((phi, phi_mesh.ravel())),
        )
    else:
        s_mesh, theta_mesh, phi_mesh = jnp.meshgrid(
            jnp.asarray(s_layers), theta, phi, indexing="ij"
        )
        coordinates = (s_mesh.ravel(), theta_mesh.ravel(), phi_mesh.ravel())
    return flux_surface.cartesian_position(*coordinates), connectivity


def _tetrahedral_angular_cell_mask(blanket, divertors, theta=None, phi=None):
    """Return the divertor mask on structured angular cells.

    The tetrahedral connectivity splits every angular/radial hexahedron into
    six tetrahedra.  Masking those tetrahedra independently makes a slanted
    footprint cut through a single hexahedron, leaving a non-conformal mix of
    blanket and divertor tetrahedra.  Classify the parent angular cell once so
    all six tetrahedra receive the same material.
    """
    if theta is None or phi is None:
        theta, phi = _divertor_angular_grids(blanket, divertors)
    theta = np.asarray(theta)
    phi = np.asarray(phi)
    theta_centres = 0.5 * (theta + np.roll(theta, -1))
    theta_centres[-1] = 0.5 * (theta[-1] + theta[0] + 2 * np.pi)
    if blanket.toroidal_extent.full_angle():
        phi_centres = 0.5 * (phi + np.roll(phi, -1))
        phi_centres[-1] = 0.5 * (phi[-1] + phi[0] + 2 * np.pi)
        n_phi_cells = len(phi)
    else:
        phi_centres = 0.5 * (phi[:-1] + phi[1:])
        n_phi_cells = len(phi) - 1
    n_theta_cells = len(theta)

    theta_grid, phi_grid = np.meshgrid(theta_centres, phi_centres, indexing="ij")
    cell_mask = np.asarray(_get_divertor_mask(
        jnp.asarray(theta_grid.ravel()),
        jnp.asarray(phi_grid.ravel()),
        divertors,
    )).reshape(n_theta_cells, n_phi_cells)

    # Connectivity is ordered [radial layer, phi cell, theta cell, tetra].
    # Transpose to [phi cell, theta cell] before flattening to match it.
    cell_mask = cell_mask.T
    return np.broadcast_to(
        cell_mask[..., None], (n_phi_cells, n_theta_cells, 6)
    ).reshape(-1)


def _mesh_tetrahedral_divertors(
    flux_surface,
    blanket,
    s_power_sampling,
    layer_names=None,
    divertor_layer_names=None,
    interior_layer_name="Plasma",
    include_plasma=True,
    return_blocks=False,
):
    """Replace blanket cells in divertor footprints with tetrahedral cells.

    The transformed-axis surface parameter is used for the radial locations of
    divertor interfaces.  The DAGMC surface mesher uses the corresponding
    physical-distance interpolation; using the transformed parameter here
    gives the same interface ordering while retaining the fast structured
    tetrahedral mesher.
    """
    expanded = _get_expanded_divertors(blanket.divertors, blanket.toroidal_extent)
    if not expanded:
        mesh = mesh_tetrahedral_blanket_transformed_axis(
            flux_surface, blanket, s_power_sampling, include_divertors=False
        )
        return (mesh, {}) if return_blocks else mesh

    # Keep the tetrahedral angular cells identical to the angular cells used
    # by _build_divertor_volume_surface_meshes.  In particular, this inserts
    # every divertor cut into the FE mesh instead of classifying a cell that
    # straddles a DAGMC material boundary by its centre.
    theta_grid, phi_grid = _divertor_angular_grids(blanket, expanded)

    if layer_names is None:
        layer_names = tuple(
            f"blanket_layer_{i}" for i in range(blanket.n_physical_layers - 1)
        )
    if len(layer_names) != blanket.n_physical_layers - 1:
        raise ValueError(
            "layer_names must contain one name per blanket material layer "
            "(n_physical_layers - 1)"
        )
    if divertor_layer_names is None:
        divertor_layer_names = tuple(
            f"divertor_layer_{i}" for i in range(len(expanded[0].layer_names))
        )
    if len(divertor_layer_names) != len(expanded[0].layer_names):
        raise ValueError("divertor_layer_names must contain one name per divertor layer")

    blanket_s_layers = np.asarray(
        _compute_s_spacing_transformed_axis(blanket, s_power_sampling),
        dtype=float,
    )

    # Map divertor material boundaries onto the blanket's physical radial
    # extent, then insert them into one shared grid used by both components.
    interface_distances = np.asarray([
        float(np.linalg.norm(
            np.asarray(flux_surface.cartesian_position(
                2.0 + index, jnp.asarray([0.0]), jnp.asarray([0.0])
            ))
            - np.asarray(flux_surface.cartesian_position(
                3.0 + index, jnp.asarray([0.0]), jnp.asarray([0.0])
            ))
        ).mean())
        for index in range(blanket.n_physical_layers - 1)
    ])
    cumulative_distances = np.concatenate(([0.0], np.cumsum(interface_distances)))
    total_distance = cumulative_distances[-1]

    def fraction_to_s(fraction):
        target_distance = float(fraction) * total_distance
        if fraction >= 1.0 - 1e-12:
            return 2.0 + len(interface_distances)
        interval = min(
            np.searchsorted(cumulative_distances, target_distance, side="right") - 1,
            len(interface_distances) - 1,
        )
        interval_width = max(interface_distances[interval], 1e-15)
        return 2.0 + interval + (
            target_distance - cumulative_distances[interval]
        ) / interval_width

    divertor_s_layers = []
    for divertor in expanded:
        if tuple(divertor.layer_names) != tuple(expanded[0].layer_names):
            raise ValueError("all divertors must use the same material layer names")
        total_thickness = float(sum(divertor.thicknesses))
        fractions = np.concatenate((
            [0.0],
            np.cumsum(np.asarray(divertor.thicknesses, dtype=float)) / total_thickness,
        ))
        divertor_s_layers.append(np.asarray([fraction_to_s(f) for f in fractions]))

    radial_values = np.sort(np.concatenate((blanket_s_layers, *divertor_s_layers)))
    radial_grid = []
    for value in radial_values:
        if not radial_grid or value - radial_grid[-1] > 1e-10:
            radial_grid.append(float(value))
    radial_grid = np.asarray(radial_grid)

    points, connectivity = _mesh_tetrahedra_angular_grid(
        flux_surface,
        jnp.asarray(radial_grid),
        True,
        bool(blanket.toroidal_extent.full_angle()),
        theta_grid,
        phi_grid,
    )
    points = np.asarray(points)
    connectivity = np.asarray(connectivity)

    n_phi_cells = len(phi_grid) if blanket.toroidal_extent.full_angle() else len(phi_grid) - 1
    n_angular_cells = len(theta_grid) * n_phi_cells
    n_axis_tets = 3 * n_angular_cells
    regular_group_size = 6 * n_angular_cells
    n_regular_groups = len(radial_grid) - 2
    expected_tets = n_axis_tets + n_regular_groups * regular_group_size
    if len(connectivity) != expected_tets:
        raise RuntimeError("shared radial grid produced inconsistent tetrahedron ordering")

    # Each divertor mask classifies whole angular cells; all six tetrahedra
    # from a cell therefore share the same material and interface triangulation.
    divertor_cell_masks = [
        _tetrahedral_angular_cell_mask(
            blanket, (divertor,), theta_grid, phi_grid
        ).reshape(n_angular_cells, 6)[:, 0]
        for divertor in expanded
    ]
    overlap_count = np.sum(np.stack(divertor_cell_masks), axis=0)
    if np.any(overlap_count > 1):
        raise ValueError("overlapping divertor footprints are not supported")
    occupied_cells = overlap_count > 0

    # The original radial IDs label the axis fan first, then each interval in
    # the unrefined blanket grid. Added divertor knots inherit their parent ID.
    original_radial_ids = np.repeat(
        np.arange(blanket.n_physical_layers),
        np.asarray(blanket.resolution_layers),
    )
    if len(original_radial_ids) != len(blanket_s_layers) - 1:
        raise RuntimeError("blanket radial grid and material labels are inconsistent")
    group_material_ids = [0]
    for lower, upper in zip(radial_grid[1:-1], radial_grid[2:]):
        midpoint = 0.5 * (lower + upper)
        original_interval = np.searchsorted(
            blanket_s_layers, midpoint, side="right"
        ) - 1
        original_interval = int(np.clip(
            original_interval, 0, len(original_radial_ids) - 1
        ))
        group_material_ids.append(int(original_radial_ids[original_interval]))

    blocks = {name: [] for name in tuple(layer_names) + tuple(divertor_layer_names)}
    if include_plasma:
        blocks[interior_layer_name] = []
    selected_elements = []

    def append_block(name, element_indices):
        element_indices = np.asarray(element_indices, dtype=np.int64)
        if not len(element_indices):
            return
        first_index = len(selected_elements)
        selected_elements.extend(element_indices.tolist())
        blocks[name].extend(range(first_index, first_index + len(element_indices)))

    group_offsets = [0, n_axis_tets]
    for _ in range(n_regular_groups):
        group_offsets.append(group_offsets[-1] + regular_group_size)

    for group_index, material_id in enumerate(group_material_ids):
        element_indices = np.arange(
            group_offsets[group_index], group_offsets[group_index + 1]
        )
        if group_index == 0:
            if include_plasma:
                append_block(interior_layer_name, element_indices)
            continue

        lower = radial_grid[group_index]
        upper = radial_grid[group_index + 1]
        midpoint = 0.5 * (lower + upper)
        blanket_tet_mask = np.repeat(~occupied_cells, 6)
        if material_id == 0:
            if include_plasma:
                append_block(interior_layer_name, element_indices[blanket_tet_mask])
        else:
            append_block(
                layer_names[material_id - 1],
                element_indices[blanket_tet_mask],
            )

        for divertor, mask, interfaces in zip(
            expanded, divertor_cell_masks, divertor_s_layers
        ):
            divertor_layer = np.searchsorted(interfaces, midpoint, side="right") - 1
            if divertor_layer < 0 or divertor_layer >= len(divertor_layer_names):
                continue
            append_block(
                divertor_layer_names[divertor_layer],
                element_indices[np.repeat(mask, 6)],
            )

    mesh = (
        jnp.asarray(points),
        jnp.asarray(connectivity[np.asarray(selected_elements)], dtype=jnp.int32),
    )
    return (mesh, blocks) if return_blocks else mesh


def mesh_tetrahedral_blanket_transformed_axis(
    flux_surface : FluxSurface,
    blanket : LayeredDiscreteBlanket,
    s_power_sampling : int,
    include_divertors: bool = False,
    layer_names=None,
    divertor_layer_names=None,
    interior_layer_name="Plasma",
    include_plasma: bool = True,
    include_coils: bool = False,
    coilset=None,
    discrete_coilset=None,
    coil_n_longitudinal: int = None,
    coil_n_grid: int = 4,
    coil_block_name: str = "Coil",
    return_blocks: bool = False,
):
    '''
    Create a blanket mesh using structured tetrahedral meshing. It assumes that the flux surface is already transformed such that s = 1.0 corresponds to the innermost layer of the blanket, s = 2.0 to the first external layer, etc.
    The axis is included.

    Until s=1, it is meshed with a power-law spacing. This is done with the number of points specified in the first entry of resolution_layers (i.e., resolution_layers[0] - 1 layers).
    Then, the first external layer is placed immediately afterwards. Therefore, the total number of element layers until the first external layer is resolution_layers[0].
    The number of elements in the first external layer is resolution_layers[1], and so on.

    Parameters
    ----------
    blanket : LayeredDiscreteBlanket
        The layered discrete blanket to mesh.
    s_power_sampling : int
        The power to which the radial coordinate s is raised when sampling.
        Higher values lead to more points near the inner layers.
    include_divertors : bool, optional
        If true and ``blanket.divertors`` is non-empty, replace tetrahedra in
        the divertor footprints with tetrahedra spanning the divertor layers.
        The default preserves the historical blanket-only mesh.
    layer_names : sequence of str, optional
        Names for the blanket physical layers when ``return_blocks`` is true.
    divertor_layer_names : sequence of str, optional
        Names for the divertor layers when ``return_blocks`` is true.
    interior_layer_name : str, optional
        Name for the axis/interior region represented by the first radial
        resolution entry.  Defaults to ``"Plasma"``.
    include_plasma : bool, optional
        Include the axis/interior plasma tetrahedra.  Defaults to ``True``.
    include_coils : bool, optional
        Include volumetric tetrahedral coil meshes.  Defaults to ``False``.
    coilset : FiniteSizeCoilSet, optional
        Finite-size coilset used when ``include_coils=True``.
    discrete_coilset : DiscreteFiniteSizeCoilSet, optional
        Coil mesh parameters, including coil widths.
    coil_n_longitudinal : int, optional
        Number of samples along each coil. Defaults to
        ``discrete_coilset.n_points_per_coil``.
    coil_n_grid : int, optional
        Number of grid points across each coil cross-section. Defaults to 4.
    coil_block_name : str, optional
        Exodus/MOAB block name for coil tetrahedra. Defaults to ``"Coil"``.
    return_blocks : bool, optional
        Return ``(mesh, blocks)`` instead of ``mesh``.
    Returns
    -------
    nodes : jax.numpy.ndarray
        The nodes of the tetrahedral mesh.
    connectivity : jax.numpy.ndarray
        The connectivity of the tetrahedral mesh.
    '''

    if include_coils and (coilset is None or discrete_coilset is None):
        raise ValueError(
            "coilset and discrete_coilset are required when include_coils=True"
        )
    if include_coils and not return_blocks:
        raise ValueError("return_blocks=True is required when include_coils=True")

    if include_divertors and blanket.divertors:
        result = _mesh_tetrahedral_divertors(
            flux_surface,
            blanket,
            s_power_sampling,
            layer_names,
            divertor_layer_names,
            interior_layer_name,
            include_plasma,
            True if include_coils else return_blocks,
        )
    else:
        s_layers = _compute_s_spacing_transformed_axis(blanket, s_power_sampling)
        mesh = _mesh_tetrahedra(
            flux_surface,
            s_layers,
            True,
            blanket.toroidal_extent.start,
            blanket.toroidal_extent.end,
            bool(blanket.toroidal_extent.full_angle()),
            blanket.n_theta,
            blanket.n_phi,
        )
        if include_plasma:
            if return_blocks:
                layer_ids = np.asarray(blanket.layer_array)
                blocks = {}
                if np.any(layer_ids == 0):
                    blocks[interior_layer_name] = np.flatnonzero(
                        layer_ids == 0
                    ).tolist()
                for layer_index, name in enumerate(layer_names or ()):
                    blocks[name] = np.flatnonzero(
                        layer_ids == layer_index + 1
                    ).tolist()
                result = (mesh, blocks)
            else:
                result = mesh
        else:
            layer_ids = np.asarray(blanket.layer_array)
            keep = layer_ids > 0
            filtered_mesh = (mesh[0], mesh[1][keep])
            if return_blocks:
                filtered_ids = layer_ids[keep]
                blocks = {
                    name: np.flatnonzero(filtered_ids == layer_index + 1).tolist()
                    for layer_index, name in enumerate(layer_names or ())
                }
                result = (filtered_mesh, blocks)
            else:
                result = filtered_mesh

    if include_coils:
        from jax_sbgeom.coils import mesh_coilset_volumetric_tetrahedral
        from jax_sbgeom.coils.coilset import filter_coilset_phi

        mesh_coilset = coilset
        if not blanket.toroidal_extent.full_angle():
            mesh_coilset = filter_coilset_phi(
                coilset,
                blanket.toroidal_extent.start,
                blanket.toroidal_extent.end,
            )
        if mesh_coilset.n_coils == 0:
            raise ValueError(
                "No coil centres lie inside blanket.toroidal_extent; "
                "check the coilset and toroidal extent."
            )

        coil_n_longitudinal = (
            discrete_coilset.n_points_per_coil
            if coil_n_longitudinal is None
            else coil_n_longitudinal
        )
        coil_vertices, coil_connectivity = mesh_coilset_volumetric_tetrahedral(
            mesh_coilset,
            coil_n_longitudinal,
            coil_n_grid,
            discrete_coilset.width_R,
            discrete_coilset.width_phi,
        )
        blanket_mesh, blocks = result
        vertex_offset = len(blanket_mesh[0])
        element_offset = len(blanket_mesh[1])
        combined_mesh = (
            jnp.concatenate((blanket_mesh[0], coil_vertices), axis=0),
            jnp.concatenate(
                (blanket_mesh[1], coil_connectivity + vertex_offset), axis=0
            ),
        )
        blocks = dict(blocks)
        blocks[coil_block_name] = list(
            range(element_offset, element_offset + len(coil_connectivity))
        )
        return combined_mesh, blocks

    return result

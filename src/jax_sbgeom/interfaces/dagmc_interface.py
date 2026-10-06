import jax
import jax_sbgeom
import jax.numpy as jnp 
from jax_sbgeom.flux_surfaces import FluxSurface
from jax_sbgeom.coils import FiniteSizeCoilSet
from .blanket_creation import LayeredDiscreteBlanket, DiscreteFiniteSizeCoilSet
import numpy as onp
from typing import List


def _moab_coordinates(vertices, conversion_factor=1.0):
    """Return coordinates in the double-precision format required by PyMOAB."""
    # JAX uses float32 by default unless x64 is explicitly enabled.  PyMOAB's
    # ``create_vertices`` accepts only C-contiguous float64 coordinate arrays,
    # so convert at this interface boundary rather than requiring callers to
    # configure JAX globally.
    return onp.ascontiguousarray(onp.asarray(vertices, dtype=onp.float64) * conversion_factor)


def _canonical_vertex(vertex):
    """Return a stable key for a MOAB vertex coordinate."""
    # Coordinates entering this function have already been converted to the
    # double precision representation used by MOAB.  The small rounding is
    # only to make independently-created copies of the same interface robust
    # to harmless last-bit differences; it is far below the geometry scale.
    return tuple(onp.round(onp.asarray(vertex, dtype=onp.float64), 12))


def _create_component_dagmc_model(components, pydagmc, core, types):
    """Create DAGMC volumes while sharing coincident component interfaces.

    ``volume_surface_meshes`` returns one closed mesh per material region.
    Those meshes intentionally contain duplicate copies of interfaces between
    neighboring regions.  Registering each closed mesh as one DAGMC surface
    leaves coincident, unpaired surfaces in the model.  Different ray
    tracers can then choose different copies at an interface.

    This routine deduplicates vertices and triangles across all components.
    A triangle occurring once is an exterior boundary; a triangle occurring
    twice is an interface and receives both volume senses.
    """
    moab_core = core.Core()
    dagmc_model = pydagmc.dagnav.Model(moab_core)

    # Create all volumes first so their handles are available while surfaces
    # are assembled.
    volumes = []
    materials = []
    for _, _, material in components:
        dagmc_model.create_volume()
        volumes.append(dagmc_model.volumes[-1])
        materials.append(material)

    vertex_ids = {}
    vertex_coordinates = []
    triangle_occurrences = {}

    for component_id, (points, connectivity, _) in enumerate(components):
        points_cm = _moab_coordinates(points, 100.0)
        local_to_global = []
        for point in points_cm:
            key = _canonical_vertex(point)
            if key not in vertex_ids:
                vertex_ids[key] = len(vertex_coordinates)
                vertex_coordinates.append(point)
            local_to_global.append(vertex_ids[key])

        for triangle in onp.asarray(connectivity, dtype=onp.int64):
            global_triangle = tuple(local_to_global[int(index)] for index in triangle)
            key = tuple(sorted(global_triangle))
            triangle_occurrences.setdefault(key, []).append(
                (component_id, global_triangle)
            )

    if not vertex_coordinates:
        raise ValueError("Cannot create a DAGMC model from empty component meshes")

    moab_vertices = moab_core.create_vertices(
        onp.ascontiguousarray(vertex_coordinates, dtype=onp.float64)
    ).to_array()

    # Group triangles by their pair of adjacent volumes.  A surface may have
    # disconnected patches (for example the ten repeated divertors), and
    # keeping one surface per volume pair is still valid DAGMC topology while
    # avoiding duplicate coincident surfaces.
    surfaces_by_sense = {}
    for occurrences in triangle_occurrences.values():
        if len(occurrences) > 2:
            raise ValueError(
                "A DAGMC triangle is shared by more than two component volumes"
            )

        first_component, first_triangle = occurrences[0]
        if len(occurrences) == 1:
            sense = (first_component, None)
        else:
            second_component, _ = occurrences[1]
            if first_component == second_component:
                raise ValueError("A component mesh contains a duplicate triangle")
            sense = (first_component, second_component)

        surfaces_by_sense.setdefault(sense, []).append(first_triangle)

    for (first_component, second_component), triangles in surfaces_by_sense.items():
        connectivity = onp.asarray(triangles, dtype=onp.int32)
        moab_surface = moab_core.create_elements(
            types.MBTRI, moab_vertices[connectivity]
        )
        dagmc_surface = dagmc_model.create_surface()
        dagmc_model.mb.add_entities(dagmc_surface.handle, moab_surface)
        first_volume = volumes[first_component]
        second_volume = (
            None if second_component is None else volumes[second_component]
        )
        dagmc_surface.senses = [first_volume, second_volume]

    # Material tags remain one group per material name, matching the existing
    # public behavior.  Repeated divertor copies therefore share a material
    # group without sharing volume entities.
    for volume, material in zip(volumes, materials):
        material_group = pydagmc.Group.create(dagmc_model, name="mat:" + material)
        material_group.add_set(volume)

    return dagmc_model


def create_dagmc_surface_mesh(discrete_blanket : LayeredDiscreteBlanket, flux_surface : FluxSurface, material_names  : List[str], finitesize_coilset : FiniteSizeCoilSet = None, discrete_coilset : DiscreteFiniteSizeCoilSet = None, coil_material_name : str = None):
    
    '''
    Create a DAGMC blanket geometry from a layered discrete blanket and a flux surface.

    Requires PyDAGMC and PyMOAB to be installed. These are not required dependencies for jax-sbgeom, so this function is only available when those packages are installed.    

    Note for writing the result to a .h5m file MOAB should have been compiled with HDF5 support.

    Uses a conversion factor from meter to centimeter (all positions multiplied by 100)

    Parameters
    ----------
    discrete_blanket : LayeredDiscreteBlanketet
        The layered discrete blanket to create the DAGMC geometry for.
    flux_surface : FluxSurface
        The flux surface from which to create the blanket. Expected to be a FluxSurfaceFourierExtended instance (where d = 2.0 is the first external surce, and then etc.)
    material_names : List[str]
        The names of the materials for each blanket layer.
    finitesize_coilset : FiniteSizeCoilSet, optional
        The finite size coilset to include in the DAGMC geometry. If None, no coils are included. Default is None.
    discrete_coilset : DiscreteFiniteSizeCoilSet, optional
        The discrete coilset parameters for the finite size coilset. Required if finitesize_coilset is provided. Default is None.
    coil_material_name : str or List[str], optional
        The name of the material for the coils. If a list is provided, it must have the same length as the number of coils in the finitesize_coilset after truncating to the phi range in discrete_coilset. Required if finitesize_coilset is provided. Default is None.        

    Returns
    -------
    dagmc_blanket : DAGMCModel
        The created DAGMC blanket geometry.
    '''
    try:
        import pymoab
        from pymoab import core, types        
    except ImportError as e:                
        raise ImportError(str(e) + "\n\nPyMOAB is required to create a DAGMC blanket geometry. Please install PyMOAB to use this function.")
    try:
        import pydagmc
    except ImportError as e:        
        raise ImportError(str(e) + "\n\nPyDAGMC is required to create a DAGMC blanket geometry. Please install PyDAGMC to use this function.")
    
    
    def create_surface(moab_core, moab_vertices, surface_connectivity):
        moab_connectivity = moab_vertices[surface_connectivity]
        return moab_core.create_elements(types.MBTRI, moab_connectivity)
    
    assert len(material_names) == discrete_blanket.n_physical_layers - 1, "Number of material names must be equal to number of blanket layers but got {} names for {} layers".format(len(material_names), discrete_blanket.n_physical_layers - 1)

    # Divertors are not a radial extension of the existing blanket surfaces:
    # each footprint cuts the blanket and is itself a closed multilayer volume.
    # Build those components directly so every DAGMC volume has a watertight
    # boundary and its own material name.
    if discrete_blanket.divertors:
        components = discrete_blanket.volume_surface_meshes(flux_surface)
        blanket_materials = iter(material_names)
        named_components = []
        for points, connectivity, divertor_material in components:
            material = (
                divertor_material
                if divertor_material is not None
                else next(blanket_materials)
            )
            named_components.append((points, connectivity, material))

        dagmc_model = _create_component_dagmc_model(
            named_components, pydagmc, core, types
        )
        # The component helper owns construction of the MOAB core, while the
        # legacy coil-extension code below still needs to add entities to it.
        moab_core = dagmc_model.mb
        if finitesize_coilset is not None:
            if coil_material_name is None or discrete_coilset is None:
                raise ValueError("coil_material_name and discrete_coilset are required when finitesize_coilset is provided")
            # ``atan2``-based phi filtering uses the interval [-pi, pi].  A
            # full-torus extent such as [0, 2*pi] must therefore bypass that
            # filter, otherwise all coils with negative atan2 phi are lost.
            if discrete_coilset.toroidal_extent.full_angle():
                coilset_trunc = finitesize_coilset
            else:
                coilset_trunc = jax_sbgeom.coils.coilset.filter_coilset_phi(
                    finitesize_coilset,
                    discrete_coilset.toroidal_extent.start,
                    discrete_coilset.toroidal_extent.end,
                )
            coil_vertices, coil_connectivity = jax_sbgeom.coils.mesh_coilset_surface(
                coilset_trunc, discrete_coilset.n_points_per_coil, discrete_coilset.width_R, discrete_coilset.width_phi
            )
            coil_vertices = moab_core.create_vertices(_moab_coordinates(coil_vertices, 100.0)).to_array()
            coil_connectivity = onp.asarray(coil_connectivity, dtype=onp.int32).reshape(
                coilset_trunc.n_coils, discrete_coilset.n_points_per_coil, 4, 2, 3
            )
            coil_connectivity = onp.moveaxis(coil_connectivity, 2, 1).reshape(coilset_trunc.n_coils, 4, -1, 3)
            materials = ([coil_material_name] * coilset_trunc.n_coils if isinstance(coil_material_name, str)
                         else coil_material_name)
            if len(materials) != coilset_trunc.n_coils:
                raise ValueError("coil_material_name must have one entry per coil")
            for coil_faces, material in zip(coil_connectivity, materials):
                dagmc_model.create_volume()
                volume = dagmc_model.volumes[-1]
                for faces in coil_faces:
                    moab_surface = create_surface(moab_core, coil_vertices, faces)
                    dagmc_surface = dagmc_model.create_surface()
                    dagmc_model.mb.add_entities(dagmc_surface.handle, moab_surface)
                    dagmc_surface.senses = [volume, None]
                group = pydagmc.Group.create(dagmc_model, name="mat:" + material)
                group.add_set(volume)
        return dagmc_model
    
    surfaces = discrete_blanket.surface_mesh(flux_surface)
    # surfaces = [array[n_points, 3] , [[surf_0, 3], [surf_1, 3], ... ] ]
    
    moab_core   = core.Core()
    dagmc_model = pydagmc.dagnav.Model(moab_core)

    m_to_cm = 100
        
    moab_vertices = moab_core.create_vertices(_moab_coordinates(surfaces[0], m_to_cm)).to_array()

    surface_ids = []
    for surface in surfaces[1]:        
        
        moab_surface = create_surface(moab_core, moab_vertices, onp.array(surface, dtype=onp.int32))
        dagmc_surface = dagmc_model.create_surface()

        dagmc_model.mb.add_entities(dagmc_surface.handle, moab_surface)
        surface_ids.append(dagmc_surface.id)
    
    no_volumes = len(material_names)

    for volume in range(no_volumes):
        dagmc_model.create_volume()
    
    is_full_angle = discrete_blanket.toroidal_extent.full_angle()
    for surface_i, surface in enumerate(dagmc_model.surfaces):
        if is_full_angle:
            # Full-torus shells are closed surfaces. The first and last shell face the
            # implicit complement, while all interior shell surfaces bound two adjacent
            # material volumes.
            if surface_i == 0:
                surface.senses = [dagmc_model.volumes[0], None]
            elif surface_i == len(dagmc_model.surfaces) - 1:
                surface.senses = [dagmc_model.volumes[-1], None]
            else:
                surface.senses = [dagmc_model.volumes[surface_i - 1], dagmc_model.volumes[surface_i]]
        else:
            # Half-module / open-torus geometry adds constant-phi caps between the curved
            # radial surfaces, so the original layering logic remains appropriate there.
            if surface_i == 0:                                # first curved surface
                surface.senses  = [dagmc_model.volumes[-0]        ,  None, ]
            elif surface_i == len(dagmc_model.surfaces) - 1:  # last curved surface
                surface.senses  = [dagmc_model.volumes[-1]        ,  None, ]
            elif surface_i % 2 == 1:                          # constant phi surfaces
                volume_id =  surface_i // 2
                surface.senses  = [dagmc_model.volumes[ volume_id] , None, ]
            else:                                             # intermediate curved surfaces
                volume_id_start = surface_i // 2 - 1
                volume_id_end   = surface_i // 2 
                surface.senses  = [dagmc_model.volumes[volume_id_start], dagmc_model.volumes[volume_id_end]]
    
    # Tag volumes with appropriate materials
    for volume, material in zip(dagmc_model.volumes, material_names):
        material_group = pydagmc.Group.create(dagmc_model, name = "mat:" + material)
        material_group.add_set(volume)    

    # Optionally add finite size coils to the DAGMC model
    if finitesize_coilset is not None:
        assert coil_material_name is not None, "coil_material_name must be provided when finitesize_coil is provided"
        assert discrete_coilset is not None, "discrete_coilset must be provided when finitesize_coil is provided"
        # See the divertor branch above: do not apply the [-pi, pi] phi
        # filter to a full-torus coilset.
        if discrete_coilset.toroidal_extent.full_angle():
            coilset_trunc = finitesize_coilset
        else:
            coilset_trunc = jax_sbgeom.coils.coilset.filter_coilset_phi(
                finitesize_coilset,
                discrete_coilset.toroidal_extent.start,
                discrete_coilset.toroidal_extent.end,
            )
        coil_vertices, coil_connectivity = jax_sbgeom.coils.mesh_coilset_surface(coilset_trunc, discrete_coilset.n_points_per_coil, discrete_coilset.width_R, discrete_coilset.width_phi)        
        
        moab_coil_vertices = moab_core.create_vertices(_moab_coordinates(coil_vertices, m_to_cm)).to_array()
        coil_connectivity_rs = onp.array(coil_connectivity, dtype=onp.int32).reshape(coilset_trunc.n_coils, discrete_coilset.n_points_per_coil, 4, 2, 3)
        coil_connectivity_rs = onp.moveaxis(coil_connectivity_rs, 2, 1)
        coil_connectivity_rs = coil_connectivity_rs.reshape(coilset_trunc.n_coils, 4, -1, 3)        

        no_coil_volumes = coilset_trunc.n_coils

        offset_fs_volumes = len(dagmc_model.volumes)

        for coil_i in range(no_coil_volumes):
            dagmc_model.create_volume()

            for surface_i  in range(4): # finite lines are 4 lines around the coils
                moab_surface = create_surface(moab_core, moab_coil_vertices, coil_connectivity_rs[coil_i, surface_i])
                dagmc_surface = dagmc_model.create_surface()
                dagmc_model.mb.add_entities(dagmc_surface.handle, moab_surface)

                dagmc_surface.senses = [dagmc_model.volumes[offset_fs_volumes + coil_i], None]
        if isinstance(coil_material_name, str):
            coil_material_names = [coil_material_name] * no_coil_volumes
        elif len(coil_material_name) != no_coil_volumes:
            raise ValueError(f"Length of coil_material_name {len(coil_material_name)} does not match number of coil volumes {no_coil_volumes}.")
        else:
            coil_material_names = coil_material_name
    
        for volume, material in zip(dagmc_model.volumes[-no_coil_volumes:], coil_material_names):            
            coil_material_group = pydagmc.Group.create(dagmc_model, name = "mat:" + material)
            coil_material_group.add_set(volume)

    return dagmc_model


def tetrahedral_mesh_to_moab_mesh(
    vertices: jnp.ndarray,
    connectivity: jnp.ndarray,
    conversion_factor: float = 100.0,
    meshset_name: str = "tetrahedral_mesh",
    blocks: dict = None,
):
    '''
    Convert a tetrahedral mesh to a MOAB mesh.

    PyMOAB is required to use this function. 
    
    Note for writing the result to a .h5m file MOAB should have been compiled with HDF5 support.
    
    Parameters
    ----------
    vertices : jnp.ndarray
        Vertices of the tetrahedral mesh.
    connectivity : jnp.ndarray
        Connectivity of the tetrahedral mesh.
    conversion_factor : float 
        Conversion factor (scaling from m->cm ), default 100
    meshset_name : str, optional
        Name stored on the MOAB meshset.  This becomes the default Exodus
        element-block name when the H5M file is converted.
    blocks : dict, optional
        Mapping of block names to zero-based tetrahedron indices.  When
        provided, one named MOAB meshset is created for each block.
    Returns
    -------
    moab_core : pymoab.core.Core
        The MOAB core containing the tetrahedral mesh.      
    '''
    try:
        import pymoab
        from pymoab import core, types        
    except ImportError as e:                
        raise ImportError(str(e) + "\n\nPyMOAB is required to create a DAGMC mesh. Please install PyMOAB to use this function.")
    
    assert connectivity.shape[1] == 4, "Connectivity must be for tetrahedral elements."
    
    moab_core   = core.Core()
    
    
            
    moab_vertices = moab_core.create_vertices(_moab_coordinates(vertices, conversion_factor)).to_array()
    connectivity  = onp.array(connectivity)    

    connectivity_moab = moab_vertices[connectivity]
    tets_i            = moab_core.create_elements(types.MBTET, connectivity_moab)        
    name_tag = moab_core.tag_get_handle(
        "NAME",
        32,
        types.MB_TYPE_OPAQUE,
        types.MB_TAG_SPARSE | types.MB_TAG_CREAT,
    )

    if blocks is None:
        blocks = {meshset_name or "tetrahedral_mesh": onp.arange(len(tets_i))}
    covered = set()
    for block_name, indices in blocks.items():
        indices = onp.asarray(list(indices), dtype=onp.int64)
        if onp.any(indices < 0) or onp.any(indices >= len(tets_i)):
            raise IndexError(f"Element index outside tetrahedral range in block {block_name!r}")
        if covered.intersection(indices.tolist()):
            raise ValueError("MOAB element blocks overlap")
        covered.update(indices.tolist())
        mesh_set = moab_core.create_meshset()
        moab_core.add_entity(mesh_set, moab_vertices)
        # PyMOAB ranges do not support NumPy fancy indexing.  Add the
        # selected handles individually while preserving the mesh order used
        # by the block-index mapping.
        for index in indices:
            moab_core.add_entity(mesh_set, tets_i[int(index)])
        moab_core.tag_set_data(name_tag, mesh_set, str(block_name))
    if len(covered) != len(tets_i):
        raise ValueError("MOAB element blocks do not cover every tetrahedron")
    return moab_core


def tetrahedral_h5m_to_exodus(
    h5m_filename: str,
    exodus_filename: str,
    blocks: dict = None,
    coordinate_scale: float = 0.01,
):
    """Convert a tetrahedral H5M file to Exodus with named element blocks.

    Parameters
    ----------
    h5m_filename : str
        Input MOAB H5M file.
    exodus_filename : str
        Output Exodus/Genesis file (normally ``.e`` or ``.exo``).
    blocks : dict, optional
        Mapping ``{block_name: element_indices}``.  Indices refer to the
        tetrahedra in MOAB order.  If omitted, named MOAB meshsets are used;
        if no named meshsets exist, all tetrahedra are written as one block
        named ``"tetrahedral_mesh"``.
    coordinate_scale : float, optional
        Scale H5M coordinates before writing Exodus.  The standard MOAB
        exporter stores metres as centimetres, so the default converts back
        to metres.

    Notes
    -----
    Exodus element-block names are written explicitly as ``eb_names``.  The
    H5M produced by :func:`tetrahedral_mesh_to_moab_mesh` contains one named
    block by default.  Separate blanket/divertor material blocks require an
    explicit ``blocks`` mapping because the tetrahedral mesh itself does not
    carry material information.
    """
    try:
        import meshio
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "meshio and netCDF4 are required for H5M to Exodus conversion"
        ) from exc
    try:
        from pymoab import core, types
    except ImportError as exc:
        raise ImportError("PyMOAB is required to read an H5M mesh") from exc

    moab = core.Core()
    moab.load_file(str(h5m_filename))
    root = moab.get_root_set()
    vertex_handles = moab.get_entities_by_type(root, types.MBVERTEX)
    tet_handles = moab.get_entities_by_type(root, types.MBTET)
    if len(tet_handles) == 0:
        raise ValueError(f"No tetrahedral elements found in {h5m_filename!r}")

    vertex_handles = onp.asarray(vertex_handles, dtype=onp.uint64)
    tet_handles = onp.asarray(tet_handles, dtype=onp.uint64)
    vertex_index = {int(handle): index for index, handle in enumerate(vertex_handles)}
    points = onp.asarray(moab.get_coords(vertex_handles), dtype=onp.float64).reshape(-1, 3)
    points *= coordinate_scale
    all_connectivity = onp.asarray([
        [vertex_index[int(vertex)] for vertex in moab.get_connectivity(tet)]
        for tet in tet_handles
    ], dtype=onp.int32)

    if blocks is None:
        blocks = {}
        try:
            name_tag = moab.tag_get_handle("NAME")
        except Exception:
            name_tag = None
        if name_tag is not None:
            meshsets = moab.get_entities_by_type(root, types.MBENTITYSET)
            for meshset in meshsets:
                try:
                    raw_name = moab.tag_get_data(name_tag, meshset)[0]
                    name = raw_name.decode().rstrip("\x00") if isinstance(raw_name, bytes) else str(raw_name)
                    meshset_tets = moab.get_entities_by_type(meshset, types.MBTET)
                    indices = [int(onp.where(tet_handles == tet)[0][0]) for tet in meshset_tets]
                    if name and indices:
                        blocks[name] = indices
                except Exception:
                    continue
        if not blocks:
            blocks = {"tetrahedral_mesh": onp.arange(len(tet_handles))}

    cell_blocks = []
    block_names = []
    covered = set()
    for name, indices in blocks.items():
        indices = onp.asarray(list(indices), dtype=onp.int64)
        if onp.any(indices < 0) or onp.any(indices >= len(all_connectivity)):
            raise IndexError(f"Element index outside H5M tetrahedral range in block {name!r}")
        if covered.intersection(indices.tolist()):
            raise ValueError("Exodus element blocks overlap")
        covered.update(indices.tolist())
        cell_blocks.append(("tetra", all_connectivity[indices]))
        block_names.append(str(name))

    if len(covered) != len(all_connectivity):
        missing = sorted(set(range(len(all_connectivity))) - covered)
        cell_blocks.append(("tetra", all_connectivity[missing]))
        block_names.append("unassigned")

    meshio.write_points_cells(str(exodus_filename), points, cell_blocks)

    # meshio writes one Exodus element block per cell block but does not
    # currently expose eb_names through its public Mesh API.  Add the Exodus
    # standard names after the file has been created.
    with netCDF4.Dataset(str(exodus_filename), "a") as exodus:
        names = exodus.variables.get("eb_names")
        if names is None:
            names = exodus.createVariable(
                "eb_names", "S1", ("num_el_blk", "len_string")
            )
        names.set_auto_mask(False)
        for block_index, name in enumerate(block_names):
            for character_index, character in enumerate(name[:32]):
                names[block_index, character_index] = character.encode()

    return exodus_filename


def tetrahedral_mesh_to_exodus(
    vertices: jnp.ndarray,
    connectivity: jnp.ndarray,
    blocks: dict,
    exodus_filename: str,
    conversion_factor: float = 1.0,
):
    """Write a named tetrahedral mesh directly to an Exodus file.

    This avoids the intermediate H5M and MOAB stages.  ``blocks`` must map
    Exodus element-block names to zero-based indices into ``connectivity``.
    Every tetrahedron must occur in exactly one block.

    Parameters
    ----------
    vertices : jnp.ndarray
        Vertex coordinates.
    connectivity : jnp.ndarray
        Zero-based tetrahedral connectivity with shape ``(n, 4)``.
    blocks : dict
        Mapping ``{block_name: element_indices}``.
    exodus_filename : str
        Output Exodus/Genesis filename.
    conversion_factor : float, optional
        Coordinate scale applied before writing.  Use ``1.0`` when the input
        coordinates are already in the desired Exodus units.
    """
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError("netCDF4 is required for direct Exodus writing") from exc

    points = onp.asarray(vertices, dtype=onp.float64) * conversion_factor
    cells = onp.asarray(connectivity, dtype=onp.int64)
    if cells.ndim != 2 or cells.shape[1] != 4:
        raise ValueError("connectivity must have shape (n_tetrahedra, 4)")
    if len(points.shape) != 2 or points.shape[1] != 3:
        raise ValueError("vertices must have shape (n_vertices, 3)")
    if onp.any(cells < 0) or onp.any(cells >= len(points)):
        raise IndexError("tetrahedral connectivity references an invalid vertex")
    if not blocks:
        raise ValueError("blocks must contain at least one named element block")

    block_cells = []
    block_names = []
    covered = set()
    for block_name, indices in blocks.items():
        indices = onp.asarray(list(indices), dtype=onp.int64)
        if onp.any(indices < 0) or onp.any(indices >= len(cells)):
            raise IndexError(f"Element index outside tetrahedral range in block {block_name!r}")
        if covered.intersection(indices.tolist()):
            raise ValueError("Exodus element blocks overlap")
        covered.update(indices.tolist())
        block_cells.append(cells[indices] + 1)  # Exodus uses one-based nodes.
        block_names.append(str(block_name))
    if len(covered) != len(cells):
        raise ValueError("Exodus element blocks do not cover every tetrahedron")

    with netCDF4.Dataset(str(exodus_filename), "w") as exodus:
        exodus.title = "Tetrahedral mesh generated by jax-sbgeom"
        exodus.version = onp.float32(5.1)
        exodus.api_version = onp.float32(5.1)
        exodus.floating_point_word_size = 8
        exodus.createDimension("num_nodes", len(points))
        exodus.createDimension("num_dim", 3)
        exodus.createDimension("num_elem", len(cells))
        exodus.createDimension("num_el_blk", len(block_cells))
        exodus.createDimension("len_string", 33)
        exodus.createDimension("time_step", None)

        time = exodus.createVariable("time_whole", "f4", ("time_step",))
        time[:] = [0.0]

        coordinate_names = exodus.createVariable(
            "coor_names", "S1", ("num_dim", "len_string")
        )
        for axis, name in enumerate(("X", "Y", "Z")):
            coordinate_names[axis, 0] = name.encode()
        coordinates = exodus.createVariable(
            "coord", "f8", ("num_dim", "num_nodes")
        )
        coordinates[:] = points.T

        properties = exodus.createVariable("eb_prop1", "i4", ("num_el_blk",))
        element_names = exodus.createVariable(
            "eb_names", "S1", ("num_el_blk", "len_string")
        )
        element_names.set_auto_mask(False)
        for block_index, (name, block) in enumerate(zip(block_names, block_cells)):
            properties[block_index] = block_index + 1
            for character_index, character in enumerate(name[:32]):
                element_names[block_index, character_index] = character.encode()
            exodus.createDimension(
                f"num_el_in_blk{block_index + 1}", len(block)
            )
            exodus.createDimension(f"num_nod_per_el{block_index + 1}", 4)
            connectivity_variable = exodus.createVariable(
                f"connect{block_index + 1}",
                "i8",
                (
                    f"num_el_in_blk{block_index + 1}",
                    f"num_nod_per_el{block_index + 1}",
                ),
            )
            connectivity_variable.elem_type = "TETRA"
            connectivity_variable[:] = block

    return exodus_filename

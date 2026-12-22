import numpy as np
from scipy import ndimage

from spatial_engine.geometry import (
    validate_affine,
    voxel_to_world,
)


def analyze_components(
    mask,
    label=2,
    connectivity=6,
):
    if mask.spatial_unit != "mm":
        raise ValueError("Spatial unit not confirmed")

    if mask.data.ndim != 3:
        raise ValueError("Expected 3D mask")

    if label not in {1, 2}:
        raise ValueError("Unsupported label")

    connectivity_map = {
        6: 1,
        18: 2,
        26: 3,
    }

    if connectivity not in connectivity_map:
        raise ValueError("Invalid connectivity")

    affine = validate_affine(mask.affine)

    binary = mask.data == label

    structure = ndimage.generate_binary_structure(
        3, connectivity_map[connectivity]
    )

    labeled, count = ndimage.label(
        binary, structure=structure
    )

    voxel_volume = abs(
        np.linalg.det(affine[:3, :3])
    )

    if count == 0:
        return {
            "label": label,
            "connectivity": connectivity,
            "component_count": 0,
            "total_voxels": 0,
            "total_volume_mm3": 0.0,
            "components": [],
        }

    counts = np.bincount(labeled.ravel())
    slices = ndimage.find_objects(labeled)

    component_ids = list(range(1, count + 1))

    centroids = ndimage.center_of_mass(
        binary,
        labeled,
        component_ids,
    )

    world_centroids = voxel_to_world(
        centroids, affine
    )

    components = []

    for idx, region in enumerate(slices):
        component_id = idx + 1

        voxel_count = int(counts[component_id])

        components.append({
            "component_id": component_id,
            "voxel_count": voxel_count,
            "volume_mm3": float(
                voxel_count * voxel_volume
            ),
            "centroid_world_mm":
                world_centroids[idx].tolist(),
            "bbox_voxel_min": [
                int(s.start) for s in region
            ],
            "bbox_voxel_max_exclusive": [
                int(s.stop) for s in region
            ],
        })

    components.sort(
        key=lambda x: x["voxel_count"],
        reverse=True,
    )

    total_voxels = int(counts[1:].sum())

    return {
        "label": label,
        "connectivity": connectivity,
        "component_count": int(count),
        "total_voxels": total_voxels,
        "total_volume_mm3": float(
            total_voxels * voxel_volume
        ),
        "components": components,
    }

from types import SimpleNamespace

import numpy as np
import pytest

from spatial_engine.tumor_vessel import (
    compute_tumor_vessel_distances,
    summarize_distances,
)


def make_mask(data, affine=None, unit="mm"):

    return SimpleNamespace(
        data=data,
        affine=(
            np.eye(4)
            if affine is None
            else affine
        ),
        spatial_unit=unit,
    )


@pytest.mark.parametrize("method", [
    "custom_kdtree",
    "scipy_kdtree",
    "edt",
])
def test_known_distance(method):

    data = np.zeros(
        (15, 15, 15), dtype=np.uint8
    )

    data[2, 2, 2] = 2
    data[5, 6, 2] = 1

    result = compute_tumor_vessel_distances(
        make_mask(data),
        "Task08",
        method=method,
    )

    np.testing.assert_allclose(
        result["distances_mm"], [5]
    )

    assert result["features"][
        "tv_distance_min_mm"
    ] == 5.0


def test_three_methods_agree():

    rng = np.random.default_rng(42)

    data = rng.choice(
        [0, 1, 2],
        size=(25, 25, 25),
        p=[0.96, 0.03, 0.01],
    ).astype(np.uint8)

    mask = make_mask(data)

    results = [
        compute_tumor_vessel_distances(
            mask, "Task08",
            method=method,
        )["distances_mm"]
        for method in [
            "custom_kdtree",
            "scipy_kdtree",
            "edt",
        ]
    ]

    for result in results[1:]:
        np.testing.assert_allclose(
            result, results[0],
            atol=1e-10,
        )


def test_anisotropic_spacing():

    data = np.zeros(
        (8, 8, 8), dtype=np.uint8
    )

    data[1, 1, 1] = 2
    data[2, 2, 1] = 1

    affine = np.diag([2, 3, 4, 1])

    mask = make_mask(data, affine)

    for method in [
        "custom_kdtree",
        "scipy_kdtree",
        "edt",
    ]:

        result = compute_tumor_vessel_distances(
            mask, "Task08",
            method=method,
        )

        np.testing.assert_allclose(
            result["distances_mm"],
            [np.sqrt(13)],
        )


def test_rotated_affine():

    data = np.zeros(
        (8, 8, 8), dtype=np.uint8
    )

    data[1, 1, 1] = 2
    data[2, 2, 1] = 1

    affine = np.array([
        [0, -3, 0, 100],
        [2, 0, 0, 50],
        [0, 0, 4, -20],
        [0, 0, 0, 1],
    ])

    mask = make_mask(data, affine)

    for method in ["scipy_kdtree", "edt"]:

        result = compute_tumor_vessel_distances(
            mask, "Task08",
            method=method,
        )

        np.testing.assert_allclose(
            result["distances_mm"],
            [np.sqrt(13)],
        )


def test_cropping():

    data = np.zeros(
        (100, 100, 100),
        dtype=np.uint8,
    )

    data[40, 40, 40] = 2
    data[43, 44, 40] = 1

    result = compute_tumor_vessel_distances(
        make_mask(data),
        "Task08",
        method="edt",
    )

    assert result["crop_grid_voxels"] == 20
    assert result["full_grid_voxels"] == 1000000

    np.testing.assert_allclose(
        result["distances_mm"], [5]
    )


@pytest.mark.parametrize("missing_label", [1, 2])
def test_missing_region(missing_label):

    data = np.zeros(
        (5, 5, 5), dtype=np.uint8
    )

    data[1, 1, 1] = 3 - missing_label

    with pytest.raises(ValueError):
        compute_tumor_vessel_distances(
            make_mask(data),
            "Task08",
        )


def test_wrong_dataset():

    data = np.zeros(
        (5, 5, 5), dtype=np.uint8
    )

    with pytest.raises(ValueError):
        compute_tumor_vessel_distances(
            make_mask(data),
            "Task03",
        )


def test_unconfirmed_unit():

    data = np.zeros(
        (5, 5, 5), dtype=np.uint8
    )

    with pytest.raises(ValueError):
        compute_tumor_vessel_distances(
            make_mask(data, unit="unknown"),
            "Task08",
        )


def test_distance_summary():

    result = summarize_distances(
        [1, 3, 5, 10, 20]
    )

    assert len(result) == 12

    assert result[
        "tv_distance_min_mm"
    ] == 1.0

    assert result[
        "tv_within_5mm_ratio"
    ] == 0.6

    assert result[
        "tv_within_20mm_ratio"
    ] == 1.0


def test_chunked_query():

    data = np.zeros(
        (10, 10, 10), dtype=np.uint8
    )

    data[1:4, 1:4, 1:4] = 2
    data[6:8, 6:8, 6:8] = 1

    mask = make_mask(data)

    chunked = compute_tumor_vessel_distances(
        mask, "Task08",
        chunk_size=3,
    )

    full = compute_tumor_vessel_distances(
        mask, "Task08",
        chunk_size=1000,
    )

    np.testing.assert_allclose(
        chunked["distances_mm"],
        full["distances_mm"],
    )


def test_edt_rejects_shear():

    data = np.zeros(
        (5, 5, 5), dtype=np.uint8
    )

    data[1, 1, 1] = 2
    data[3, 3, 3] = 1

    affine = np.eye(4)
    affine[0, 1] = 0.5

    with pytest.raises(ValueError):
        compute_tumor_vessel_distances(
            make_mask(data, affine),
            "Task08",
            method="edt",
        )

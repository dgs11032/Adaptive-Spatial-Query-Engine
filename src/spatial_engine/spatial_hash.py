from collections import defaultdict
from itertools import product
from math import prod

import numpy as np

from spatial_engine.geometry import validate_points


class SpatialHashIndex:

    def __init__(self, points, cell_size=10.0):

        self.points = validate_points(points).copy()

        if len(self.points) == 0:
            raise ValueError("Empty reference points")

        self.cell_size = float(cell_size)

        if (
            not np.isfinite(self.cell_size)
            or self.cell_size <= 0
        ):
            raise ValueError("Invalid cell size")

        self.points.setflags(write=False)

        buckets = defaultdict(list)

        cells = np.floor(
            self.points / self.cell_size
        )

        for i, cell in enumerate(cells):
            key = tuple(int(x) for x in cell)
            buckets[key].append(i)

        self.buckets = {
            key: np.asarray(ids, dtype=np.int64)
            for key, ids in buckets.items()
        }

    def _cell(self, point):

        return tuple(
            int(x) for x in np.floor(
                point / self.cell_size
            )
        )

    def _candidates(self, lower, upper):

        lo = self._cell(lower)
        hi = self._cell(upper)

        cell_count = prod(
            b - a + 1
            for a, b in zip(lo, hi)
        )

        matches = []

        # Avoid enumerating excessive empty cells.
        if cell_count <= len(self.buckets):

            ranges = [
                range(a, b + 1)
                for a, b in zip(lo, hi)
            ]

            for key in product(*ranges):
                ids = self.buckets.get(key)

                if ids is not None:
                    matches.append(ids)

        else:

            for key, ids in self.buckets.items():

                if all(
                    a <= v <= b
                    for a, v, b in zip(lo, key, hi)
                ):
                    matches.append(ids)

        if not matches:
            return np.empty(0, dtype=np.int64)

        return np.concatenate(matches)

    def query_radius(self, queries, radius):

        queries = validate_points(queries)
        radius = float(radius)

        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Invalid radius")

        results = []

        for query in queries:

            ids = self._candidates(
                query - radius,
                query + radius,
            )

            diff = self.points[ids] - query

            dist_sq = np.einsum(
                "ij,ij->i", diff, diff
            )

            matches = ids[
                dist_sq <= radius * radius
            ]

            results.append(np.sort(matches))

        return results

    def query_range(self, lower, upper):

        lower, upper = validate_points(
            [lower, upper]
        )

        if np.any(lower > upper):
            raise ValueError("Invalid range bounds")

        ids = self._candidates(lower, upper)
        points = self.points[ids]

        inside = np.all(
            (points >= lower)
            & (points <= upper),
            axis=1,
        )

        return np.sort(ids[inside])

    def statistics(self):

        sizes = np.asarray([
            len(ids)
            for ids in self.buckets.values()
        ])

        return {
            "point_count": len(self.points),
            "occupied_cells": len(self.buckets),
            "mean_bucket_size": float(sizes.mean()),
            "max_bucket_size": int(sizes.max()),
        }

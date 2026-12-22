from dataclasses import dataclass

import numpy as np

from spatial_engine.geometry import validate_points


@dataclass(slots=True)
class OctreeNode:
    lower: np.ndarray
    upper: np.ndarray
    indices: np.ndarray | None = None
    children: tuple = ()


class OctreeIndex:

    def __init__(
        self,
        points,
        leaf_size=64,
        max_depth=24,
    ):

        self.points = validate_points(points).copy()

        if len(self.points) == 0:
            raise ValueError("Empty reference points")

        if (
            type(leaf_size) is not int
            or leaf_size <= 0
            or type(max_depth) is not int
            or max_depth <= 0
        ):
            raise ValueError("Invalid tree settings")

        self.points.setflags(write=False)

        self.leaf_size = leaf_size
        self.max_depth = max_depth

        self.root = self._build(
            np.arange(len(self.points)), 0
        )

    def _build(self, ids, depth):

        points = self.points[ids]

        lower = points.min(axis=0)
        upper = points.max(axis=0)

        node = OctreeNode(lower, upper)

        if (
            len(ids) <= self.leaf_size
            or depth >= self.max_depth
            or np.all(lower == upper)
        ):
            node.indices = ids.copy()
            return node

        center = lower + (upper - lower) / 2

        sides = points >= center

        octants = (
            sides[:, 0].astype(np.uint8)
            + 2 * sides[:, 1]
            + 4 * sides[:, 2]
        )

        children = []

        for octant in range(8):

            child_ids = ids[octants == octant]

            if len(child_ids):
                children.append(
                    self._build(
                        child_ids, depth + 1
                    )
                )

        node.children = tuple(children)

        return node

    @staticmethod
    def _box_distance_sq(query, node):

        delta = np.maximum(
            np.maximum(
                node.lower - query,
                query - node.upper,
            ),
            0,
        )

        return float(np.dot(delta, delta))

    def _radius_one(self, query, radius):

        radius_sq = radius * radius
        matches = []

        def search(node):

            if (
                self._box_distance_sq(query, node)
                > radius_sq
            ):
                return

            if node.indices is not None:

                ids = node.indices
                diff = self.points[ids] - query

                dist_sq = np.einsum(
                    "ij,ij->i", diff, diff
                )

                matches.extend(
                    ids[dist_sq <= radius_sq].tolist()
                )

                return

            for child in node.children:
                search(child)

        search(self.root)

        return np.asarray(
            sorted(matches), dtype=np.int64
        )

    def query_radius(self, queries, radius):

        queries = validate_points(queries)
        radius = float(radius)

        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Invalid radius")

        return [
            self._radius_one(q, radius)
            for q in queries
        ]

    def query_range(self, lower, upper):

        lower, upper = validate_points(
            [lower, upper]
        )

        if np.any(lower > upper):
            raise ValueError("Invalid range bounds")

        matches = []

        def search(node):

            if (
                np.any(node.upper < lower)
                or np.any(node.lower > upper)
            ):
                return

            if node.indices is not None:

                ids = node.indices
                points = self.points[ids]

                inside = np.all(
                    (points >= lower)
                    & (points <= upper),
                    axis=1,
                )

                matches.extend(
                    ids[inside].tolist()
                )

                return

            for child in node.children:
                search(child)

        search(self.root)

        return np.asarray(
            sorted(matches), dtype=np.int64
        )

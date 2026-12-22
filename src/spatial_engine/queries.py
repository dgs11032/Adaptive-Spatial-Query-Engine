import heapq

import numpy as np

from spatial_engine.geometry import (
    validate_points,
)

from spatial_engine.kdtree_optimized import (
    LeafKDTreeIndex,
)


class SpatialQueryEngine(LeafKDTreeIndex):

    def __init__(self, points, leaf_size=64):
        super().__init__(points, leaf_size)

    def _knn_one(self, query, k):
        heap = []

        def search(node):

            if node.indices is not None:
                ids = node.indices

                diff = self.points[ids] - query

                distances = np.einsum(
                    "ij,ij->i", diff, diff
                )

                for idx, d in zip(ids, distances):

                    item = (-float(d), -int(idx))

                    if len(heap) < k:
                        heapq.heappush(heap, item)

                    elif item > heap[0]:
                        heapq.heapreplace(heap, item)

                return

            delta = query[node.axis] - node.split

            if delta <= 0:
                near, far = node.left, node.right
            else:
                near, far = node.right, node.left

            search(near)

            bound = (
                -heap[0][0]
                if len(heap) == k
                else np.inf
            )

            if delta * delta <= bound:
                search(far)

        search(self.root)

        ordered = sorted(
            (-d, -idx) for d, idx in heap
        )

        return (
            np.sqrt([d for d, _ in ordered]),
            np.array(
                [idx for _, idx in ordered],
                dtype=np.int64,
            ),
        )

    def query_knn(self, queries, k=5):
        queries = validate_points(queries)

        if (
            not isinstance(k, int)
            or isinstance(k, bool)
            or not 1 <= k <= len(self.points)
        ):
            raise ValueError("Invalid k")

        distances = np.empty((len(queries), k))
        indices = np.empty(
            (len(queries), k),
            dtype=np.int64,
        )

        for i, query in enumerate(queries):
            distances[i], indices[i] = (
                self._knn_one(query, k)
            )

        return distances, indices

    def _radius_one(self, query, radius):
        radius_sq = radius * radius
        matches = []

        def search(node):

            if node.indices is not None:
                ids = node.indices

                diff = self.points[ids] - query

                distances = np.einsum(
                    "ij,ij->i", diff, diff
                )

                matches.extend(
                    ids[distances <= radius_sq].tolist()
                )

                return

            delta = query[node.axis] - node.split

            if delta <= 0:
                near, far = node.left, node.right
            else:
                near, far = node.right, node.left

            search(near)

            if delta * delta <= radius_sq:
                search(far)

        search(self.root)

        return np.asarray(
            sorted(matches),
            dtype=np.int64,
        )

    def query_radius(self, queries, radius):
        queries = validate_points(queries)

        radius = float(radius)

        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Invalid radius")

        return [
            self._radius_one(query, radius)
            for query in queries
        ]

    def query_range(self, lower, upper):
        bounds = validate_points([lower, upper])
        lower, upper = bounds

        if np.any(lower > upper):
            raise ValueError("Invalid range bounds")

        matches = []

        def search(node):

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

            axis = node.axis

            if lower[axis] <= node.split:
                search(node.left)

            if upper[axis] >= node.split:
                search(node.right)

        search(self.root)

        return np.asarray(
            sorted(matches),
            dtype=np.int64,
        )

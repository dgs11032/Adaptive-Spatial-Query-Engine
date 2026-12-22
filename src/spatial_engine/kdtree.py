from dataclasses import dataclass

import numpy as np

from spatial_engine.geometry import (
    validate_points,
)


@dataclass(slots=True)
class KDNode:
    point_index: int
    axis: int
    left: "KDNode | None" = None
    right: "KDNode | None" = None


class KDTreeIndex:

    def __init__(self, points):
        self.points = validate_points(points).copy()

        if len(self.points) == 0:
            raise ValueError("Empty reference points")

        self.points.setflags(write=False)

        indices = np.arange(len(self.points))

        self.root = self._build(indices, depth=0)

    def _build(self, indices, depth):

        if len(indices) == 0:
            return None

        axis = depth % 3

        order = np.argsort(
            self.points[indices, axis],
            kind="stable",
        )

        indices = indices[order]

        median = len(indices) // 2

        node = KDNode(
            point_index=int(indices[median]),
            axis=axis,
        )

        node.left = self._build(
            indices[:median],
            depth + 1,
        )

        node.right = self._build(
            indices[median + 1:],
            depth + 1,
        )

        return node

    def _query_one(self, query):

        best_dist_sq = np.inf
        best_idx = -1
        visited = 0

        def search(node):
            nonlocal best_dist_sq
            nonlocal best_idx
            nonlocal visited

            if node is None:
                return

            visited += 1

            point = self.points[node.point_index]

            diff = query - point

            dist_sq = float(np.dot(diff, diff))

            if (
                dist_sq < best_dist_sq
                or (
                    dist_sq == best_dist_sq
                    and node.point_index < best_idx
                )
            ):
                best_dist_sq = dist_sq
                best_idx = node.point_index

            delta = query[node.axis] - point[node.axis]

            if delta <= 0:
                near = node.left
                far = node.right
            else:
                near = node.right
                far = node.left

            search(near)

            # Branch and bound
            if delta * delta <= best_dist_sq:
                search(far)

        search(self.root)

        return (
            np.sqrt(best_dist_sq),
            best_idx,
            visited,
        )

    def query(self, queries, *, return_stats=False):

        queries = validate_points(queries)

        distances = np.empty(
            len(queries), dtype=np.float64
        )

        indices = np.empty(
            len(queries), dtype=np.int64
        )

        visited = np.empty(
            len(queries), dtype=np.int64
        )

        for i, query in enumerate(queries):

            d, idx, count = self._query_one(query)

            distances[i] = d
            indices[i] = idx
            visited[i] = count

        if return_stats:
            return distances, indices, visited

        return distances, indices

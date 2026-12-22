from dataclasses import dataclass

import numpy as np

from spatial_engine.geometry import validate_points


@dataclass(slots=True)
class LeafNode:
    axis: int = -1
    split: float = 0.0
    indices: np.ndarray | None = None
    left: "LeafNode | None" = None
    right: "LeafNode | None" = None


class LeafKDTreeIndex:

    def __init__(self, points, leaf_size=16):
        self.points = validate_points(points).copy()

        if len(self.points) == 0:
            raise ValueError("Empty reference points")

        if (
            not isinstance(leaf_size, int)
            or isinstance(leaf_size, bool)
            or leaf_size <= 0
        ):
            raise ValueError("Invalid leaf size")

        self.points.setflags(write=False)
        self.leaf_size = leaf_size

        indices = np.arange(len(self.points))
        self.root = self._build(indices)

    def _build(self, indices):

        if len(indices) <= self.leaf_size:
            return LeafNode(indices=indices.copy())

        coordinates = self.points[indices]

        # Choose the widest axis
        axis = int(
            np.argmax(np.ptp(coordinates, axis=0))
        )

        median = len(indices) // 2

        # Partition instead of fully sorting
        order = np.argpartition(
            coordinates[:, axis], median
        )

        indices = indices[order]

        split = float(
            self.points[indices[median], axis]
        )

        return LeafNode(
            axis=axis,
            split=split,
            left=self._build(indices[:median]),
            right=self._build(indices[median:]),
        )

    def _query_one(self, query):

        best_dist_sq = np.inf
        best_idx = -1
        visited = 0

        def search(node):
            nonlocal best_dist_sq
            nonlocal best_idx
            nonlocal visited

            if node.indices is not None:

                ids = node.indices
                visited += len(ids)

                diff = self.points[ids] - query

                # Vectorized squared distances
                dist_sq = np.einsum(
                    "ij,ij->i", diff, diff
                )

                local_min = float(dist_sq.min())

                # Deterministic tie-breaking
                local_idx = int(
                    ids[dist_sq == local_min].min()
                )

                if (
                    local_min < best_dist_sq
                    or (
                        local_min == best_dist_sq
                        and (
                            best_idx == -1
                            or local_idx < best_idx
                        )
                    )
                ):
                    best_dist_sq = local_min
                    best_idx = local_idx

                return

            delta = query[node.axis] - node.split

            if delta <= 0:
                near, far = node.left, node.right
            else:
                near, far = node.right, node.left

            search(near)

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

        distances = np.empty(len(queries))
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

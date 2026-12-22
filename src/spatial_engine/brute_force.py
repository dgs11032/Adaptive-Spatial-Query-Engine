import numpy as np
from scipy.spatial.distance import cdist

from spatial_engine.geometry import (
    validate_points,
)


class BruteForceIndex:

    def __init__(
        self,
        points,
        query_block_size=256,
        reference_block_size=4096,
    ):
        self.points = validate_points(points).copy()

        if len(self.points) == 0:
            raise ValueError("Empty reference points")

        if query_block_size <= 0:
            raise ValueError("Invalid query block size")

        if reference_block_size <= 0:
            raise ValueError(
                "Invalid reference block size"
            )

        self.query_block_size = query_block_size
        self.reference_block_size = reference_block_size

    def query(self, queries):
        queries = validate_points(queries)

        n = len(queries)

        distances = np.full(n, np.inf)
        indices = np.full(n, -1, dtype=np.int64)

        for q_start in range(
            0, n, self.query_block_size
        ):
            q_end = min(
                q_start + self.query_block_size,
                n,
            )

            q_block = queries[q_start:q_end]

            best_dist = np.full(
                len(q_block), np.inf
            )

            best_idx = np.full(
                len(q_block), -1, dtype=np.int64
            )

            for r_start in range(
                0,
                len(self.points),
                self.reference_block_size,
            ):
                r_end = min(
                    r_start + self.reference_block_size,
                    len(self.points),
                )

                r_block = self.points[r_start:r_end]

                matrix = cdist(
                    q_block,
                    r_block,
                    metric="sqeuclidean",
                )

                local_idx = matrix.argmin(axis=1)

                local_dist = matrix[
                    np.arange(len(q_block)),
                    local_idx,
                ]

                improved = local_dist < best_dist

                best_dist[improved] = (
                    local_dist[improved]
                )

                best_idx[improved] = (
                    r_start + local_idx[improved]
                )

            distances[q_start:q_end] = np.sqrt(
                best_dist
            )

            indices[q_start:q_end] = best_idx

        return distances, indices

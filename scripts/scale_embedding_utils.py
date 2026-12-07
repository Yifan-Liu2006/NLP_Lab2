import numpy as np


def match_scale(matrix, covered, target_mean_norm):
    if matrix.dtype != np.float32 or matrix.ndim != 2:
        raise ValueError("Expected a float32 embedding matrix")
    if covered.dtype != np.bool_ or covered.shape != (len(matrix),) or not covered.any() or covered[0]:
        raise ValueError("Invalid coverage mask")
    if not np.isfinite(matrix).all() or np.count_nonzero(matrix[0]):
        raise ValueError("Nonfinite embeddings or nonzero PAD")
    if not np.isfinite(target_mean_norm) or target_mean_norm <= 0:
        raise ValueError("Target norm must be finite and positive")
    before = float(np.linalg.norm(matrix[covered].astype(np.float64), axis=1).mean())
    if before <= 0:
        raise ValueError("Covered vectors have zero mean norm")
    factor = target_mean_norm / before
    scaled = matrix.copy()
    scaled[covered] = (matrix[covered].astype(np.float64) * factor).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Scaling overflowed")
    if not np.array_equal(scaled[~covered], matrix[~covered]):
        raise AssertionError("Uncovered rows changed")
    after = float(np.linalg.norm(scaled[covered].astype(np.float64), axis=1).mean())
    if not np.isclose(after, target_mean_norm, rtol=1e-6):
        raise AssertionError("Scaled mean norm differs from fixed target")
    return scaled, {"factor": factor, "covered_mean_norm_before": before,
                    "covered_mean_norm_after": after, "target_mean_norm": target_mean_norm}

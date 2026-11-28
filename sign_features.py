import numpy as np

FEATURE_DIM = 137


def make_features(coordinates, present, ambiguous, aspect_ratio):
    points = np.asarray(coordinates, dtype=np.float32).copy()
    mask = np.asarray(present, dtype=bool)
    if points.ndim != 4 or points.shape[1:] != (2, 21, 3) or mask.shape != points.shape[:2]:
        raise ValueError('Expected T x 2 x 21 x 3 coordinates and T x 2 mask')
    if not np.isfinite(points).all() or aspect_ratio <= 0:
        raise ValueError('Invalid coordinates or aspect ratio')
    if np.asarray(ambiguous).shape != (len(points),):
        raise ValueError('Invalid ambiguity mask')
    points[..., 0] *= aspect_ratio
    points[..., 2] *= aspect_ratio
    wrists = points[:, :, 0, :]
    if mask.any():
        origin = np.median(wrists[..., :2][mask], axis=0)
        lengths = np.linalg.norm(points[:, :, 9, :2] - wrists[..., :2], axis=-1)[mask]
        valid_lengths = lengths[lengths > 1e-4]
        scale = max(float(np.median(valid_lengths)), 1e-3) if len(valid_lengths) else 1.0
    else:
        origin, scale = np.zeros(2, dtype=np.float32), 1.0
    local_shape = (points - wrists[:, :, None, :]) / scale
    trajectory = (wrists[..., :2] - origin) / scale
    absolute = np.asarray(coordinates, dtype=np.float32)[:, :, 0, :2]
    local_shape[~mask] = 0
    trajectory[~mask] = 0
    absolute = np.where(mask[..., None], absolute, 0)
    hand_features = np.concatenate([local_shape.reshape(len(points), 2, 63), trajectory, absolute], axis=-1)
    features = np.concatenate([hand_features.reshape(len(points), 134), mask.astype(np.float32),
                               np.asarray(ambiguous, dtype=np.float32)[:, None]], axis=-1)
    features[~mask.any(axis=1)] = 0
    assert features.shape == (len(points), FEATURE_DIM) and np.isfinite(features).all()
    return features.astype(np.float32), {'palm_scale': scale, 'origin_xy': origin.tolist(),
                                        'degenerate_scale': bool(mask.any() and not len(valid_lengths))}


def swap_slots(features):
    swapped = features.copy()
    swapped[..., :67] = features[..., 67:134]
    swapped[..., 67:134] = features[..., :67]
    swapped[..., 134] = features[..., 135]
    swapped[..., 135] = features[..., 134]
    return swapped

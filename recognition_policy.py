import numpy as np


def clip_quality(features, observed):
    motion = []
    for slot, offset in [(0, 0), (1, 67)]:
        present = features[:, 134 + slot] > .5
        pairs = present[1:] & present[:-1]
        if pairs.any():
            changes = np.diff(features[:, offset:offset + 65], axis=0)[pairs]
            motion.extend(np.sqrt(np.mean(changes ** 2, axis=1)).tolist())
    return {'observed_fraction': float(np.mean(observed)),
            'motion': float(np.mean(motion)) if motion else 0.0}


def rejection_reason(probabilities, quality, policy):
    if quality['observed_fraction'] < policy['min_observed_fraction']:
        return 'insufficient_hands'
    if quality['motion'] < policy['min_motion']:
        return 'insufficient_motion'
    ordered = np.sort(probabilities)
    if ordered[-1] < policy['min_score'] or ordered[-1] - ordered[-2] < policy['min_margin']:
        return 'low_score'
    return None

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from recognition_policy import clip_quality, rejection_reason
from sign_model import SignGRU

BASE = Path(__file__).resolve().parent


def run():
    torch.set_num_threads(4)
    output = BASE / 'data/training_runs/gru_baseline_v1'
    weights = output / 'best.pt'
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    model = SignGRU()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    with np.load(BASE / 'data/training_inputs/validation.npz') as data:
        x, observed, labels = data['features'].copy(), data['observed'].copy(), data['labels'].copy()
        assert all(int(Path(name).stem.split('_')[1]) == 8 for name in data['paths'])
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(x), torch.from_numpy(observed)).softmax(1).numpy()
    qualities = [clip_quality(a, b) for a, b in zip(x, observed)]
    predictions = probabilities.argmax(1)
    candidates = []
    for score in np.arange(.6, .951, .05):
        for margin in (0., .1, .2, .3):
            policy = {'min_score': float(round(score, 2)), 'min_margin': margin,
                      'min_observed_fraction': .25, 'min_motion': .005}
            accepted = np.array([rejection_reason(p, q, policy) is None for p, q in zip(probabilities, qualities)])
            count = int(accepted.sum())
            accuracy = float(np.mean(predictions[accepted] == labels[accepted])) if count else 0.
            candidates.append({**policy, 'accepted': count, 'accuracy_accepted': accuracy, 'coverage': count / len(labels)})
    eligible = [c for c in candidates if c['accuracy_accepted'] >= .9 and c['accepted'] >= 96]
    if eligible:
        selected = max(eligible, key=lambda c: (c['accepted'], c['accuracy_accepted']))
    else:
        selected = max([c for c in candidates if c['accepted'] >= 64], key=lambda c: (c['accuracy_accepted'], c['accepted']))
    policy = {key: selected[key] for key in ('min_score', 'min_margin', 'min_observed_fraction', 'min_motion')}
    policy.update({'checkpoint_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
                   'feature_code_sha256': hashlib.sha256((BASE / 'sign_features.py').read_bytes()).hexdigest(),
                   'validation': selected,
                   'limitations': 'Selected on the same development validation used for model selection. Does not establish open-set rejection or bare-hand accuracy.'})
    (output / 'recognition_policy.json').write_text(json.dumps(policy, indent=2), encoding='utf-8')
    (output / 'policy_candidates.json').write_text(json.dumps(candidates, indent=2), encoding='utf-8')
    print(json.dumps(policy, indent=2))


if __name__ == '__main__':
    run()

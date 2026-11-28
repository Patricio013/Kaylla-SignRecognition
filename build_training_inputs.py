import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from sign_features import FEATURE_DIM, make_features

BASE = Path(__file__).resolve().parent


def build():
    prepared = BASE / 'data/prepared_development'
    output = BASE / 'data/training_inputs'
    prep = json.loads((prepared / 'preparation.json').read_text(encoding='utf-8'))
    audit = json.loads((prepared / 'audit.json').read_text(encoding='utf-8'))
    assert prep['complete'] and not prep['failures'] and len(prep['videos']) == 2560
    assert audit['verified_videos'] == 2560
    output.mkdir(parents=True, exist_ok=True)
    report = {'complete': False, 'preparation_sha256': hashlib.sha256((prepared / 'preparation.json').read_bytes()).hexdigest(),
              'feature_code_sha256': hashlib.sha256((BASE / 'sign_features.py').read_bytes()).hexdigest(),
              'feature_dim': FEATURE_DIM, 'steps': 64, 'splits': {}, 'quality': []}
    for split, count in [('train', 2240), ('validation', 320)]:
        with (BASE / 'data/manifests' / (split + '.csv')).open(encoding='utf-8', newline='') as f:
            manifest = list(csv.DictReader(f))
        rows = [r for r in prep['videos'] if r['split'] == split]
        assert len(rows) == count and [r['path'] for r in rows] == [r['path'] for r in manifest]
        x, y, masks, paths = [], [], [], []
        for row, expected in zip(rows, manifest):
            assert row['signer_id'] == int(expected['signer_id'])
            assert row['signer_id'] in (range(1, 8) if split == 'train' else [8])
            source = prepared / 'sequences' / (Path(row['path']).stem + '.npz')
            assert hashlib.sha256(source.read_bytes()).hexdigest() == row['sequence_sha256']
            with np.load(source) as seq:
                assert int(seq['class_index']) == int(expected['class_id']) - 1
                assert int(seq['signer_id']) == row['signer_id']
                mask = seq['present']
                assert mask.shape == (64, 2)
                assert bool(not mask.any()) == row['all_missing_sequence']
                features, normalization = make_features(seq['coordinates'], mask, seq['association_ambiguous'],
                                                         int(expected['width']) / int(expected['height']))
                x.append(features)
                y.append(int(seq['class_index']))
                masks.append(mask.any(axis=1))
                paths.append(row['path'])
                report['quality'].append({'path': row['path'], 'split': split, 'class_id': row['class_id'],
                                          'signer_id': row['signer_id'], 'all_missing': bool(not mask.any()),
                                          'observed_frame_fraction': float(mask.any(axis=1).mean()), **normalization})
        x, y, observed = np.array(x), np.array(y), np.array(masks)
        assert x.shape == (count, 64, FEATURE_DIM)
        assert set(y.tolist()) == set(range(64)) and np.isfinite(x).all()
        np.savez_compressed(output / (split + '.npz'), features=x, labels=y, observed=observed, paths=np.array(paths))
        report['splits'][split] = {'videos': count, 'all_missing': int((~observed.any(axis=1)).sum()),
                                   'features_shape': list(x.shape),
                                   'file_sha256': hashlib.sha256((output / (split + '.npz')).read_bytes()).hexdigest()}
        if split == 'train':
            assert set(y[observed.any(axis=1)].tolist()) == set(range(64)), 'A class has no usable training clips'
        print(f'{split}: {count} clips; empty={report["splits"][split]["all_missing"]}', flush=True)
    report['complete'] = True
    (output / 'inputs.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (output / 'quality.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=report['quality'][0].keys())
        writer.writeheader()
        writer.writerows(report['quality'])


if __name__ == '__main__':
    build()

import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def audit():
    output = BASE / 'data/training_runs/gru_baseline_v1'
    result = json.loads((output / 'results.json').read_text(encoding='utf-8'))
    inputs = json.loads((BASE / 'data/training_inputs/inputs.json').read_text(encoding='utf-8'))
    assert result['complete']
    with (output / 'validation_predictions.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 320 and len({r['path'] for r in rows}) == 320
    with (BASE / 'data/manifests/validation.csv').open(encoding='utf-8', newline='') as f:
        manifest = list(csv.DictReader(f))
    assert [r['path'] for r in rows] == [r['path'] for r in manifest]
    confusion = np.zeros((64, 65), dtype=np.int64)
    for row, expected in zip(rows, manifest):
        assert int(expected['signer_id']) == 8
        actual = int(row['true_class_id']) - 1
        assert actual == int(expected['class_id']) - 1
        predicted = int(row['predicted_class_id']) - 1 if row['predicted_class_id'] else 64
        assert 0 <= actual < 64 and 0 <= predicted <= 64
        confusion[actual, predicted] += 1
    np.testing.assert_array_equal(confusion, np.array(result['validation']['confusion_matrix']))
    tp = np.diag(confusion[:, :64])
    support, predicted_count = confusion.sum(1), confusion[:, :64].sum(0)
    f1 = np.divide(2 * tp, support + predicted_count, out=np.zeros(64, float), where=(support + predicted_count) > 0)
    assert np.isclose(tp.sum() / 320, result['validation']['accuracy'])
    assert np.isclose(f1.mean(), result['validation']['macro_f1'])
    missing = [r for r in inputs['quality'] if r['all_missing']]
    assert sum(r['split'] == 'train' for r in missing) == 35
    assert sum(r['split'] == 'validation' for r in missing) == 14
    assert int(confusion[:, 64].sum()) == 14
    quality = {'verified_validation_clips': 320, 'correct': int(tp.sum()),
               'wrong_class': int(confusion[:, :64].sum() - tp.sum()),
               'abstentions_without_detection': 14,
               'degenerate_scale_clips': [r['path'] for r in inputs['quality'] if r['degenerate_scale']],
               'missing_clips': missing,
               'lowest_recall_classes': sorted(result['validation']['per_class'], key=lambda r: r['recall'])[:10]}
    (output / 'audit.json').write_text(json.dumps(quality, indent=2), encoding='utf-8')
    with (output / 'missing_clips.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'split', 'class_id', 'signer_id'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in missing)
    with (output / 'per_class.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result['validation']['per_class'][0].keys())
        writer.writeheader()
        writer.writerows(result['validation']['per_class'])
    print(json.dumps({k: v for k, v in quality.items() if k not in ('missing_clips', 'lowest_recall_classes')}, indent=2))


if __name__ == '__main__':
    audit()

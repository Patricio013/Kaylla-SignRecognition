import csv
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

from recognizer import SignRecognizer

BASE = Path(__file__).resolve().parent


def run():
    url = 'http://127.0.0.1:5001'
    def request(path, body=None, headers=None):
        req = urllib.request.Request(url + path, data=body, headers=headers or {})
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.loads(response.read())
    health = request('/health')
    engine = SignRecognizer()
    assert health['model_id'] == engine.model_id
    with (BASE / 'data/training_runs/gru_baseline_v1/validation_predictions.csv').open(encoding='utf-8', newline='') as f:
        candidates = sorted([r for r in csv.DictReader(f) if r['true_class_id'] == r['predicted_class_id']],
                            key=lambda row: float(row['softmax_score']), reverse=True)
    with np.load(BASE / 'data/training_inputs/validation.npz') as data:
        paths = data['paths'].tolist()
        selected = next(row for row in candidates if engine.predict_features(
            data['features'][paths.index(row['path'])], data['observed'][paths.index(row['path'])])['status'] == 'recognized')
    source = BASE.parent / 'signdataset/lsa64_raw/all' / selected['path']
    boundary = 'kaylla-' + uuid.uuid4().hex
    payload = (f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="{source.name}"\r\n'
               'Content-Type: video/mp4\r\n\r\n').encode() + source.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
    result = request('/recognize-sign', payload, {'Content-Type': 'multipart/form-data; boundary=' + boundary})
    assert result['status'] == 'recognized' and result['class_id'] == int(selected['true_class_id'])
    assert result['label'] == engine.labels[int(selected['true_class_id'])]
    vocabulary = request('/vocabulary')['signs']
    assert len(vocabulary) == 64
    try:
        request('/recognize-sign', b'')
        raise AssertionError('Missing upload was accepted')
    except urllib.error.HTTPError as error:
        assert error.code == 400
    report = {'health': health, 'video': source.name, 'response': result, 'vocabulary_count': len(vocabulary),
              'missing_video_status': 400, 'note': 'One known development video; not a new accuracy evaluation.'}
    (BASE / 'data/service/smoke.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    run()

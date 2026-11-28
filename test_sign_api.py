import io
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from api import create_app
from recognition_policy import rejection_reason
from recognizer import InvalidVideo, SignRecognizer


class FakeRecognizer:
    model_id = 'fake-model'
    labels = {1: 'Opaco'}

    def __init__(self):
        self.last_path = None

    def predict_video(self, path):
        self.last_path = path
        if path.read_bytes() == b'invalid':
            raise InvalidVideo('Video inválido.')
        return {'status': 'recognized', 'class_id': 1, 'label': 'Opaco', 'message': 'Sugerencia', 'experimental': True}


class APITests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeRecognizer()
        self.app = create_app(self.engine)
        self.client = self.app.test_client()

    def test_missing_upload(self):
        self.assertEqual(self.client.post('/recognize-sign').status_code, 400)

    def test_invalid_video_and_temporary_cleanup(self):
        response = self.client.post('/recognize-sign', data={'video': (io.BytesIO(b'invalid'), 'bad.mp4')})
        self.assertEqual(response.status_code, 422)
        self.assertFalse(self.engine.last_path.exists())

    def test_valid_response_and_temporary_cleanup(self):
        response = self.client.post('/recognize-sign', data={'video': (io.BytesIO(b'valid'), '../clip.mp4')})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['label'], 'Opaco')
        self.assertEqual(self.engine.last_path.name, 'clip.mp4')
        self.assertFalse(self.engine.last_path.exists())

    def test_request_limit(self):
        self.app.config['MAX_CONTENT_LENGTH'] = 128
        response = self.client.post('/recognize-sign', data={'video': (io.BytesIO(b'0' * 512), 'large.mp4')})
        self.assertEqual(response.status_code, 413)

    def test_health_and_vocabulary(self):
        self.assertEqual(self.client.get('/health').json['status'], 'ready')
        self.assertEqual(self.client.get('/vocabulary').json['signs'][0]['label'], 'Opaco')

    def test_quality_rejection_not_overridden_by_high_score(self):
        policy = {'min_observed_fraction': .25, 'min_motion': .005, 'min_score': .65, 'min_margin': .1}
        scores = np.array([.99, .01])
        self.assertEqual(rejection_reason(scores, {'observed_fraction': 0., 'motion': 1.}, policy), 'insufficient_hands')
        self.assertEqual(rejection_reason(scores, {'observed_fraction': 1., 'motion': 0.}, policy), 'insufficient_motion')


class RealInferenceTests(unittest.TestCase):
    def test_known_validation_video_returns_its_word(self):
        engine = SignRecognizer()
        base = Path(__file__).resolve().parent
        with (base / 'data/training_runs/gru_baseline_v1/validation_predictions.csv').open(encoding='utf-8', newline='') as f:
            rows = sorted([r for r in csv.DictReader(f) if r['true_class_id'] == r['predicted_class_id']],
                          key=lambda r: float(r['softmax_score']), reverse=True)
        with np.load(base / 'data/training_inputs/validation.npz') as data:
            paths = data['paths'].tolist()
            selected = None
            for row in rows:
                index = paths.index(row['path'])
                if engine.predict_features(data['features'][index], data['observed'][index])['status'] == 'recognized':
                    selected = row
                    break
        self.assertIsNotNone(selected)
        source = base.parent / 'signdataset/lsa64_raw/all' / selected['path']
        with source.open('rb') as video:
            response = create_app(engine).test_client().post('/recognize-sign', data={'video': (video, source.name)})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['status'], 'recognized')
        self.assertEqual(response.json['class_id'], int(selected['true_class_id']))
        self.assertEqual(response.json['label'], engine.labels[int(selected['true_class_id'])])

    def test_blank_video_abstains_end_to_end(self):
        engine = SignRecognizer()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'blank.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 12, (320, 240))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((240, 320, 3), np.uint8))
            writer.release()
            with path.open('rb') as video:
                response = create_app(engine).test_client().post('/recognize-sign', data={'video': (video, 'blank.mp4')})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json['status'], 'not_recognized')
            self.assertEqual(response.json['reason'], 'insufficient_hands')
            self.assertIsNone(response.json['label'])


if __name__ == '__main__':
    unittest.main()

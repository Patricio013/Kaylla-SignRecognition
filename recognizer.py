# Reconocimiento de señas
import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_tracking import HandTracker
from prepare_dataset import make_sequence
from recognition_policy import clip_quality, rejection_reason
from sign_features import make_features
from sign_model import SignGRU

BASE = Path(__file__).resolve().parent
MESSAGES = {
    'insufficient_hands': 'No pude ver las manos con suficiente claridad. Mostralas completas y probá con más luz.',
    'insufficient_motion': 'No pude identificar el movimiento de una seña. Realizá una sola seña durante la grabación.',
    'low_score': 'No pude reconocer la seña con suficiente claridad. Intentá nuevamente.',
}


class InvalidVideo(ValueError):
    pass


def extract_video(path, hand_model):
    cap = cv2.VideoCapture(str(path))
    points, masks, times, ambiguities = [], [], [], []
    try:
        if not cap.isOpened():
            raise InvalidVideo('No se pudo abrir el video.')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or not .1 < fps <= 90:
            raise InvalidVideo('El video tiene una frecuencia de cuadros no admitida.')
        tracker = HandTracker()
        options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(hand_model)),
                    running_mode=vision.RunningMode.VIDEO, num_hands=2,
                    min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5)
        aspect = None
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index = len(points)
                if index >= 480 or index / fps > 7:
                    raise InvalidVideo('El video es demasiado largo. Grabá una sola seña de hasta cuatro segundos.')
                height, width = frame.shape[:2]
                if width * height > 3840 * 2160:
                    raise InvalidVideo('La resolución del video es demasiado alta.')
                aspect = width / height
                if width > 960:
                    frame = cv2.resize(frame, (960, round(height * 960 / width)))
                timestamp = round(index * 1000 / fps)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                detected = detector.detect_for_video(image, timestamp)
                hands = [np.array([(p.x, p.y, p.z) for p in hand], np.float32) for hand in detected.hand_landmarks]
                labels = [categories[0].category_name if categories else 'Unknown' for categories in detected.handedness]
                assigned, indices, ambiguous, _ = tracker.update(hands, labels, timestamp)
                points.append(assigned)
                masks.append(indices >= 0)
                times.append(timestamp)
                ambiguities.append(ambiguous)
    finally:
        cap.release()
    if len(points) < 2 or len(points) / fps < .5:
        raise InvalidVideo('El video es demasiado corto. Grabá la seña completa.')
    coords, present, indices = make_sequence(np.array(points), np.array(masks), np.array(times))
    features, _ = make_features(coords, present, np.array(ambiguities)[indices], aspect)
    return features, present.any(1)


class SignRecognizer:
    def __init__(self):
        torch.set_num_threads(4)
        folder = BASE / 'data/training_runs/gru_baseline_v1'
        weights = folder / 'best.pt'
        self.policy = json.loads((folder / 'recognition_policy.json').read_text(encoding='utf-8'))
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest != self.policy['checkpoint_sha256']:
            raise ValueError('Recognition policy does not match model')
        if hashlib.sha256((BASE / 'sign_features.py').read_bytes()).hexdigest() != self.policy['feature_code_sha256']:
            raise ValueError('Recognition policy does not match feature code')
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        self.model = SignGRU()
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        vocabulary = json.loads((BASE / 'vocabulary.json').read_text(encoding='utf-8'))
        assert [r[0] for r in vocabulary['labels']] == list(range(1, 65))
        self.labels = {r[0]: r[2] for r in vocabulary['labels']}
        self.model_id = 'lsa64-gru-' + digest[:12]
        self.hand_model = BASE / 'models/hand_landmarker.task'

    def predict_features(self, features, observed):
        quality = clip_quality(features, observed)
        with torch.inference_mode():
            probabilities = self.model(torch.from_numpy(features[None]), torch.from_numpy(observed[None])).softmax(1)[0].numpy()
        reason = rejection_reason(probabilities, quality, self.policy)
        common = {'experimental': True, 'model_id': self.model_id}
        if reason:
            return {**common, 'status': 'not_recognized', 'reason': reason, 'message': MESSAGES[reason], 'label': None, 'class_id': None}
        class_id = int(probabilities.argmax()) + 1
        return {**common, 'status': 'recognized', 'class_id': class_id, 'label': self.labels[class_id],
                'score': float(probabilities.max()), 'message': 'Palabra sugerida. Confirmá que coincida con tu seña.'}

    def predict_video(self, path):
        features, observed = extract_video(path, self.hand_model)
        return self.predict_features(features, observed)

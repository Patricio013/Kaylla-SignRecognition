from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

TWO_HANDED = {29, 31, 32, 34, 35, 36, 43, 44, 45, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58, 60, 61, 63}


def select_sample(manifests: Path) -> list[dict]:
    selected = []
    for split in ['train', 'validation']:
        with (manifests / f'{split}.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        for cls in range(1, 65):
            signer = 1 + (cls - 1) % 7 if split == 'train' else 8
            matches = [r for r in rows if int(r['class_id']) == cls and int(r['signer_id']) == signer and int(r['repetition']) == 1]
            if len(matches) != 1:
                raise ValueError(f'Expected one sample: {split}, class {cls}, signer {signer}')
            selected.extend(matches)
    return selected


def probe(row: dict, root: Path, model: Path, output: Path, frame_count: int, max_width: int,
          confidence: float = 0.5, tracking_frames: int = 0) -> dict:
    cap = cv2.VideoCapture(str(root / row['path']))
    samples = []
    coords, masks = [], []
    latency = []
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise ValueError('Invalid video metadata')
        indices = np.unique(np.linspace(0, total - 1, min(frame_count, total), dtype=int))
        measured_indices = set(indices.tolist())
        processed_indices = np.union1d(indices, np.linspace(0, total - 1, min(tracking_frames, total), dtype=int)) if tracking_frames else indices
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        with vision.HandLandmarker.create_from_options(options) as detector:
            for index in processed_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode frame {index}')
                if bgr.shape[1] > max_width:
                    bgr = cv2.resize(bgr, (max_width, round(bgr.shape[0] * max_width / bgr.shape[1])))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                timestamp = int(round(int(index) * 1000 / fps))
                t = time.perf_counter()
                result = detector.detect_for_video(image, timestamp)
                latency.append((time.perf_counter() - t) * 1000)
                if int(index) not in measured_indices:
                    continue
                points = np.full((2, 21, 3), np.nan, dtype=np.float32)
                present = np.zeros(2, dtype=bool)
                slot_scores = [-1., -1.]
                for hand, categories in zip(result.hand_landmarks, result.handedness):
                    if not categories:
                        continue
                    category = categories[0]
                    slot = 0 if category.category_name == 'Left' else 1
                    if category.score > slot_scores[slot]:
                        points[slot] = [(p.x, p.y, p.z) for p in hand]
                        present[slot] = True
                        slot_scores[slot] = category.score
                coords.append(points)
                masks.append(present)
                samples.append({'frame_index': int(index), 'timestamp_ms': timestamp, 'hands_detected': len(result.hand_landmarks), 'slots_present': int(present.sum())})
        path = output / 'landmarks' / (Path(row['path']).stem + '.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, landmarks=np.asarray(coords), present=np.asarray(masks), frame_indices=indices, timestamps_ms=[s['timestamp_ms'] for s in samples])
    finally:
        cap.release()
    expected = (2 if int(row['class_id']) in TWO_HANDED else 1) if row.get('class_id') is not None else None
    n = len(samples)
    middle = samples[max(0, n // 5):max(1, n - n // 5)]
    return {
        'path': row['path'], 'split': row['split'], 'class_id': int(row['class_id']) if row.get('class_id') is not None else None,
        'signer_id': int(row['signer_id']) if row.get('signer_id') is not None else None,
        'expected_active_hands': expected, 'sampled_frames': n,
        'processed_frames': len(processed_indices),
        'frames_any_hand': sum(s['hands_detected'] >= 1 for s in samples),
        'frames_two_hands': sum(s['hands_detected'] >= 2 for s in samples),
        'coverage_any': sum(s['hands_detected'] >= 1 for s in samples) / n,
        'coverage_expected_count': sum(s['hands_detected'] >= expected for s in samples) / n if expected is not None else None,
        'coverage_expected_middle': sum(s['hands_detected'] >= expected for s in middle) / len(middle) if expected is not None else None,
        'median_inference_ms': float(np.median(latency)),
        'samples': samples,
    }


def run(args):
    if args.frames < 2 or args.max_width < 64:
        raise ValueError('Use at least 2 frames and width >= 64')
    if not 0 < args.confidence <= 1 or args.tracking_frames < 0:
        raise ValueError('Confidence must be in (0, 1]; tracking frames must be nonnegative')
    if not args.model.is_file():
        raise ValueError('Download the hand_landmarker.task model first')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = select_sample(args.manifests)
    results, failures = [], []
    for i, row in enumerate(rows, 1):
        try:
            results.append(probe(row, args.dataset, args.model, args.output, args.frames, args.max_width,
                                 args.confidence, args.tracking_frames))
        except (ValueError, RuntimeError) as exc:
            failures.append({'path': row['path'], 'split': row['split'], 'error': str(exc)})
        if i % 8 == 0:
            print(f'Processed {i}/{len(rows)}; failures={len(failures)}', flush=True)
    groups = defaultdict(list)
    for r in results:
        groups[r['split']].append(r)
    summary = {}
    for split, items in groups.items():
        count = sum(x['sampled_frames'] for x in items)
        summary[split] = {
            'videos': len(items), 'sampled_frames': count,
            'coverage_any_hand': sum(x['frames_any_hand'] for x in items) / count,
            'coverage_two_hands': sum(x['frames_two_hands'] for x in items) / count,
            'mean_coverage_expected_count': float(np.mean([x['coverage_expected_count'] for x in items])),
            'mean_coverage_expected_middle': float(np.mean([x['coverage_expected_middle'] for x in items])),
            'videos_with_no_hand': sum(x['frames_any_hand'] == 0 for x in items),
            'median_video_inference_ms': float(np.median([x['median_inference_ms'] for x in items])),
        }
    report = {
        'config': {'frames_per_video': args.frames, 'max_width': args.max_width, 'confidence': args.confidence,
                   'tracking_frames': args.tracking_frames, 'num_hands': 2,
                   'mediapipe': mp.__version__, 'opencv': cv2.__version__, 'numpy': np.__version__,
                   'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   'sample_selection': 'One repetition per class from rotating training signers and validation signer 8; no test videos.'},
        'summary': summary, 'failures': failures,
        'worst_videos': sorted([{k: v for k, v in r.items() if k != 'samples'} for r in results], key=lambda r: r['coverage_expected_count'])[:20],
        'limitations': ['Coverage is not landmark accuracy or sign recognition accuracy.', 'Active-hand count is a heuristic; idle hands can also be detected.', 'Middle frames are not annotated sign boundaries.', 'NaN denotes missing hands; never treat missing coordinates as measured zero.', 'Handedness and finger placement require visual validation, especially with colored gloves.', 'These measurements do not establish bare-hand or mobile performance.'],
        'videos': results,
    }
    (args.output / 'coverage.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if results:
        flat = [{k: v for k, v in r.items() if k != 'samples'} for r in results]
        with (args.output / 'coverage.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=flat[0].keys())
            writer.writeheader()
            writer.writerows(flat)
    print(json.dumps(summary, indent=2))
    if failures:
        raise RuntimeError(f'{len(failures)} videos failed; inspect coverage.json')


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--manifests', type=Path, default=base / 'data/manifests')
    parser.add_argument('--model', type=Path, default=base / 'models/hand_landmarker.task')
    parser.add_argument('--output', type=Path, default=base / 'data/landmark_probe')
    parser.add_argument('--frames', type=int, default=24)
    parser.add_argument('--max-width', type=int, default=960)
    parser.add_argument('--confidence', type=float, default=0.5)
    parser.add_argument('--tracking-frames', type=int, default=0)
    run(parser.parse_args())

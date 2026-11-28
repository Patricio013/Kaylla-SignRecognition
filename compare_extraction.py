import argparse
import json
from pathlib import Path

import numpy as np

from probe_landmarks import probe, select_sample

BASE = Path(__file__).resolve().parent
SCREEN_CLASSES = {1, 9, 17, 25, 40, 64, 29, 35, 43, 50, 57, 63}
SETTINGS = {
    'resolution_1280': dict(max_width=1280, confidence=0.5, tracking_frames=0),
    'confidence_030': dict(max_width=960, confidence=0.3, tracking_frames=0),
    'tracking_48': dict(max_width=960, confidence=0.5, tracking_frames=48),
}


def summarize(rows):
    result = {}
    for split in ('train', 'validation'):
        subset = [r for r in rows if r['split'] == split]
        frames = [s for r in subset for s in r['samples']]
        expected = [(s, r['expected_active_hands']) for r in subset for s in r['samples']]
        bilateral = [s for r in subset if r['expected_active_hands'] == 2 for s in r['samples']]
        result[split] = {
            'videos': len(subset), 'measured_frames': len(frames),
            'any_hand': float(np.mean([s['hands_detected'] >= 1 for s in frames])),
            'expected_count': float(np.mean([s['hands_detected'] >= n for s, n in expected])),
            'expected_stored_slots': float(np.mean([s['slots_present'] >= n for s, n in expected])),
            'two_hands_in_bilateral_classes': float(np.mean([s['hands_detected'] >= 2 for s in bilateral])),
            'no_hand_videos': sum(r['frames_any_hand'] == 0 for r in subset),
            'slot_collisions': sum(s['hands_detected'] > s['slots_present'] for s in frames),
            'median_inference_ms': float(np.median([r['median_inference_ms'] for r in subset])),
            'processed_frames': sum(r.get('processed_frames', r['sampled_frames']) for r in subset),
        }
    return result


def collect(name, rows, settings, dataset, output):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for i, row in enumerate(rows, 1):
        result = probe(row, dataset, BASE / 'models/hand_landmarker.task', folder, 24, **settings)
        results.append(result)
        if i % 8 == 0:
            print(f'{name}: {i}/{len(rows)}', flush=True)
    report = {'settings': settings, 'summary': summarize(results), 'videos': results}
    (folder / 'coverage.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def run(dataset):
    output = BASE / 'data/extraction_comparison'
    output.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((BASE / 'data/landmark_probe/coverage.json').read_text(encoding='utf-8'))
    rows = select_sample(BASE / 'data/manifests')
    assert {r['split'] for r in rows} == {'train', 'validation'}
    screen = [r for r in rows if int(r['class_id']) in SCREEN_CLASSES]
    baseline_rows = [r for r in baseline['videos'] if r['class_id'] in SCREEN_CLASSES]
    reports = {'baseline': {'summary': summarize(baseline_rows), 'videos': baseline_rows}}
    for name, settings in SETTINGS.items():
        reports[name] = collect(name, screen, settings, dataset, output)
        assert [r['path'] for r in reports[name]['videos']] == [r['path'] for r in baseline_rows]
        for new, old in zip(reports[name]['videos'], baseline_rows):
            assert [s['frame_index'] for s in new['samples']] == [s['frame_index'] for s in old['samples']]
    winner = max(reports, key=lambda name: np.mean([
        reports[name]['summary'][split]['expected_stored_slots'] for split in ('train', 'validation')]))
    comparison = {
        'baseline_config': baseline['config'], 'screen_classes': sorted(SCREEN_CLASSES),
        'screen': {name: report['summary'] for name, report in reports.items()},
        'selection_metric': 'mean expected_stored_slots across train and validation; exploratory only',
        'winner': winner,
        'limitations': ['Detection coverage is not landmark or recognition accuracy.',
                        'Lower thresholds may increase false detections; visual review required.',
                        'Expected hand count is a heuristic, including possible idle hands.',
                        'No bare-hand or mobile validation; no test videos used.'],
    }
    (output / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    print(f'Screen winner: {winner}', flush=True)
    if winner != 'baseline':
        confirmed = collect('confirmation_' + winner, rows, SETTINGS[winner], dataset, output)
        comparison['confirmation'] = confirmed['summary']
    else:
        comparison['confirmation'] = summarize(baseline['videos'])
    comparison['baseline_full'] = summarize(baseline['videos'])
    (output / 'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    run(parser.parse_args().dataset)

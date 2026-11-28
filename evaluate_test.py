import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from prepare_dataset import STEPS, make_sequence
from probe_continuous import extract
from recognition_policy import clip_quality, rejection_reason
from sign_features import FEATURE_DIM, make_features
from sign_model import SignGRU
from train_baseline import evaluate

BASE = Path(__file__).resolve().parent
RUN = BASE / 'data/training_runs/gru_baseline_v1'
TEST_SIGNERS = {9, 10}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(limit):
    with (BASE / 'data/manifests/test.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 640, 'El manifiesto de prueba debería tener 640 videos'
    for row in rows:
        assert row['split'] == 'test' and int(row['signer_id']) in TEST_SIGNERS
    if limit:
        rows = rows[::max(1, len(rows) // limit)][:limit]
    return rows


def load_model():
    policy = json.loads((RUN / 'recognition_policy.json').read_text(encoding='utf-8'))
    weights = RUN / 'best.pt'
    if digest(weights) != policy['checkpoint_sha256']:
        raise SystemExit('Los pesos no coinciden con la política de aceptación guardada.')
    if digest(BASE / 'sign_features.py') != policy['feature_code_sha256']:
        raise SystemExit('sign_features.py cambió desde el entrenamiento: los resultados no serían comparables.')
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    model = SignGRU()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, policy, digest(weights)


def features_for(row, dataset, hand_model, output):
    name = Path(row['path']).stem
    source = dataset / row['path']
    if not source.exists():
        raise FileNotFoundError(f'No se encontró el video {source}')
    source_hash = digest(source)
    cache = output / 'features' / (name + '.npz')
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved['source_sha256']) == source_hash:
                return saved['features'].copy(), saved['observed'].copy(), True
    anchors = np.unique(np.linspace(0, int(row['frames']) - 1, 24, dtype=int))
    reference = {'samples': [{'frame_index': int(index)} for index in anchors]}
    extract(source, hand_model, output, reference)
    raw_path = output / 'landmarks' / (name + '.npz')
    with np.load(raw_path) as data:
        values, mask, indices = make_sequence(data['landmarks'], data['present'], data['timestamps_ms'])
        ambiguous = data['association_ambiguous'][indices]
    features, _ = make_features(values, mask, ambiguous, int(row['width']) / int(row['height']))
    observed = mask.any(axis=1)
    assert features.shape == (STEPS, FEATURE_DIM)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, features=features, observed=observed, source_sha256=np.array(source_hash))
    raw_path.unlink()
    return features, observed, False


def summarize(labels, predictions, probabilities, observed):
    usable = observed.any(axis=1)
    top5 = np.array([bool(usable[i] and labels[i] in np.argsort(probabilities[i])[-5:]) for i in range(len(labels))])
    return {'videos': int(len(labels)), 'accuracy': float(np.mean(predictions == labels)),
            'top5_accuracy': float(np.mean(top5)), 'no_detection': int((~usable).sum()),
            'accuracy_on_clips_with_detection': float(np.mean(predictions[usable] == labels[usable])) if usable.any() else 0.0}


def run(args):
    torch.set_num_threads(4)
    output = args.output / ('pilot' if args.limit else 'final')
    results_path = output / 'results.json'
    if results_path.exists() and not args.limit and not args.force:
        raise SystemExit(f'Ya existe una evaluación final en {output}. La prueba se informa una sola vez; '
                         'usá --force solo si necesitás regenerar el informe con el mismo modelo.')
    output.mkdir(parents=True, exist_ok=True)
    model, policy, weights_hash = load_model()
    hand_model = BASE / 'models/hand_landmarker.task'
    rows = load_rows(args.limit)

    started = time.perf_counter()
    features, observed, labels, signers = [], [], [], []
    for i, row in enumerate(rows, 1):
        x, obs, reused = features_for(row, args.dataset, hand_model, output)
        features.append(x)
        observed.append(obs)
        labels.append(int(row['class_id']) - 1)
        signers.append(int(row['signer_id']))
        print(f'{i}/{len(rows)} {row["path"]} {"(reutilizado)" if reused else ""}', flush=True)

    x = torch.from_numpy(np.array(features))
    obs = torch.from_numpy(np.array(observed))
    labels = np.array(labels)
    signers = np.array(signers)
    scores, predictions, probabilities = evaluate(model, x, obs, labels)

    qualities = [clip_quality(a, b) for a, b in zip(np.array(features), np.array(observed))]
    reasons = [rejection_reason(p, q, policy) for p, q in zip(probabilities, qualities)]
    accepted = np.array([r is None for r in reasons])
    best = probabilities.argmax(1)
    policy_result = {
        'accepted': int(accepted.sum()), 'coverage': float(accepted.mean()),
        'accuracy_accepted': float(np.mean(best[accepted] == labels[accepted])) if accepted.any() else 0.0,
        'rejections': {reason: int(sum(r == reason for r in reasons))
                       for reason in ('insufficient_hands', 'insufficient_motion', 'low_score')},
    }
    by_signer = {str(s): summarize(labels[signers == s], predictions[signers == s],
                                   probabilities[signers == s], np.array(observed)[signers == s])
                 for s in sorted(set(signers.tolist()))}

    vocabulary = {r[0]: r[2] for r in json.loads((BASE / 'vocabulary.json').read_text(encoding='utf-8'))['labels']}
    per_class = [dict(row, label=vocabulary[row['class_id']]) for row in scores['per_class']]
    result = {
        'complete': True, 'pilot': bool(args.limit), 'videos': len(rows),
        'checkpoint_sha256': weights_hash, 'policy': {k: policy[k] for k in
                                                       ('min_score', 'min_margin', 'min_observed_fraction', 'min_motion')},
        'overall': {k: v for k, v in scores.items() if k not in ('confusion_matrix', 'per_class')},
        'with_acceptance_policy': policy_result, 'by_signer': by_signer,
        'per_class': per_class, 'confusion_matrix': scores['confusion_matrix'],
        'elapsed_seconds': time.perf_counter() - started,
        'notes': ['Participantes 9 y 10 de LSA64, no usados para entrenar ni para elegir época o umbral.',
                  'La documentación de LSA64 advierte que el participante 10 cambia entre sesiones de grabación.',
                  'LSA64 se grabó con guantes de colores: no mide el desempeño sin guantes.'],
    }
    results_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')

    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'signer_id', 'true_class_id', 'true_label', 'predicted_class_id',
                         'predicted_label', 'score', 'accepted_by_policy', 'rejection_reason'])
        for row, true, pred, prob, reason in zip(rows, labels, predictions, probabilities, reasons):
            writer.writerow([row['path'], row['signer_id'], int(true) + 1, vocabulary[int(true) + 1],
                             int(pred) + 1 if pred >= 0 else '', vocabulary[int(pred) + 1] if pred >= 0 else '',
                             round(float(prob.max()), 4), reason is None, reason or ''])
    with (output / 'per_class.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['class_id', 'label', 'support', 'precision', 'recall', 'f1'])
        writer.writeheader()
        writer.writerows(per_class)

    overall = result['overall']
    worst = sorted(per_class, key=lambda r: (r['recall'], r['class_id']))[:8]
    lines = ['# Evaluación con los participantes reservados de LSA64', '',
             ('**Prueba piloto con pocos videos: no es un resultado final.**' if args.limit else
              'Evaluación final: participantes 9 y 10, no utilizados para entrenar ni para elegir la época o el umbral.'), '',
             f'- Videos evaluados: {len(rows)}.',
             f'- Acierto: {overall["accuracy"]:.2%}.',
             f'- F1 macro: {overall["macro_f1"]:.4f}.',
             f'- Seña correcta entre las cinco primeras: {overall["top5_accuracy"]:.2%}.',
             f'- Videos sin manos detectadas: {overall["abstentions_no_detection"]}.',
             f'- Acierto solo en videos con detección: {overall["accuracy_on_clips_with_detection"]:.2%}.', '',
             f'Con la política de la aplicación (puntaje mínimo {policy["min_score"]}):',
             f'- Videos aceptados: {policy_result["accepted"]} ({policy_result["coverage"]:.2%}).',
             f'- Acierto en los aceptados: {policy_result["accuracy_accepted"]:.2%}.', '',
             '| Participante | Videos | Acierto | Top-5 | Sin manos |', '|---|---:|---:|---:|---:|']
    lines += [f'| {s} | {v["videos"]} | {v["accuracy"]:.2%} | {v["top5_accuracy"]:.2%} | {v["no_detection"]} |'
              for s, v in by_signer.items()]
    lines += ['', 'Señas con menor exhaustividad:', '']
    lines += [f'- {r["label"]} (clase {r["class_id"]}): {r["recall"]:.0%}' for r in worst]
    lines += ['', 'Referencia de desarrollo (participante 8, validación): acierto 77,81 %, top-5 91,25 %, '
                  'aceptados 75,94 % con 90,12 % de acierto.', '',
              'LSA64 se grabó con guantes de colores; este resultado no mide el desempeño sin guantes.', '']
    (output / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=BASE.parent / 'signdataset/lsa64_raw/all',
                        help='Carpeta con los videos de LSA64 (la misma usada para entrenar).')
    parser.add_argument('--output', type=Path, default=BASE / 'data/test_evaluation')
    parser.add_argument('--limit', type=int, default=0, help='Evaluar solo N videos para probar el script.')
    parser.add_argument('--force', action='store_true', help='Regenerar el informe final si ya existe.')
    run(parser.parse_args())

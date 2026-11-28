import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sign_model import SignGRU

BASE = Path(__file__).resolve().parent


def metrics(labels, predictions, top5):
    confusion = np.zeros((64, 65), dtype=np.int64)
    for true, pred in zip(labels, predictions):
        confusion[int(true), int(pred) if pred >= 0 else 64] += 1
    tp = np.diag(confusion[:, :64])
    supports = confusion.sum(axis=1)
    predicted = confusion[:, :64].sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(64, dtype=float), where=predicted > 0)
    recall = np.divide(tp, supports, out=np.zeros(64, dtype=float), where=supports > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(64, dtype=float), where=precision + recall > 0)
    return {'accuracy': float(np.mean(labels == predictions)), 'macro_f1': float(f1.mean()),
            'top5_accuracy': float(np.mean(top5)), 'abstentions_no_detection': int((predictions < 0).sum()),
            'confusion_matrix': confusion.tolist(),
            'per_class': [{'class_id': c + 1, 'support': int(supports[c]), 'precision': float(precision[c]),
                           'recall': float(recall[c]), 'f1': float(f1[c])} for c in range(64)]}


def evaluate(model, x, observed, labels):
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(x), 128):
            logits.append(model(x[start:start + 128], observed[start:start + 128]))
    logits = torch.cat(logits)
    probabilities = logits.softmax(1).numpy()
    predictions = probabilities.argmax(1)
    usable = observed.any(1).numpy()
    predictions[~usable] = -1
    top5 = np.array([bool(usable[i] and labels[i] in np.argsort(probabilities[i])[-5:]) for i in range(len(labels))])
    scores = metrics(labels, predictions, top5)
    scores['accuracy_on_clips_with_detection'] = float(np.mean(predictions[usable] == labels[usable]))
    scores['loss_on_clips_with_detection'] = float(nn.functional.cross_entropy(logits[usable], torch.as_tensor(labels[usable])))
    return scores, predictions, probabilities


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    input_folder = BASE / 'data/training_inputs'
    info = json.loads((input_folder / 'inputs.json').read_text(encoding='utf-8'))
    assert info['complete']
    if (args.output / 'best.pt').exists():
        raise ValueError('Output already contains a trained model; choose a new --output')
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    for split, count in [('train', 2240), ('validation', 320)]:
        source = input_folder / (split + '.npz')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == info['splits'][split]['file_sha256']
        with np.load(source) as saved:
            assert len(saved['features']) == count
            signers = [int(Path(name).stem.split('_')[1]) for name in saved['paths']]
            assert set(signers) == (set(range(1, 8)) if split == 'train' else {8})
            data[split] = (torch.from_numpy(saved['features'].copy()), torch.from_numpy(saved['observed'].copy()),
                           saved['labels'].copy(), saved['paths'].copy())
    train_x, train_observed, train_y, _ = data['train']
    usable = train_observed.any(1)
    labels = torch.from_numpy(train_y[usable.numpy()])
    counts = torch.bincount(labels, minlength=64).float()
    assert (counts > 0).all()
    weights = 1 / counts
    weights /= weights.mean()
    loader = DataLoader(TensorDataset(train_x[usable], train_observed[usable], labels), batch_size=64,
                        shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    model = SignGRU()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=weights)
    config = {'seed': args.seed, 'max_epochs': args.epochs, 'patience': 7, 'batch_size': 64,
              'hidden_size': 64, 'architecture': 'bidirectional GRU; observed-frame mean/max pooling',
              'selection': 'highest macro F1 on all 320 validation clips, including empty clips',
              'optimizer': 'AdamW', 'learning_rate': 1e-3, 'weight_decay': 1e-4,
              'class_weights': 'inverse usable training count, mean normalized to one',
              'augmentation': 'swap both slots for the entire clip with probability 0.5; no spatial mirroring',
              'train_clips_used': int(usable.sum()), 'train_empty_excluded': int((~usable).sum()),
              'validation_clips': 320, 'torch': str(torch.__version__), 'numpy': str(np.__version__), 'device': 'cpu',
              'input_manifest_sha256': hashlib.sha256((input_folder / 'inputs.json').read_bytes()).hexdigest(),
              'source_code_sha256': {name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
                                     for name in ('sign_features.py', 'sign_model.py', 'train_baseline.py')}}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    history, best, best_epoch, stale = [], -1., 0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, examples = 0., 0
        for x, observed, y in loader:
            x = x.clone()
            swap = torch.rand(len(x)) < .5
            original = x[swap].clone()
            x[swap, :, :67] = original[:, :, 67:134]
            x[swap, :, 67:134] = original[:, :, :67]
            x[swap, :, 134] = original[:, :, 135]
            x[swap, :, 135] = original[:, :, 134]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, observed), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            running += float(loss.detach()) * len(x)
            examples += len(x)
        val_x, val_observed, val_y, _ = data['validation']
        scores, _, _ = evaluate(model, val_x, val_observed, val_y)
        entry = {'epoch': epoch, 'train_loss': running / examples, 'validation_accuracy': scores['accuracy'],
                 'validation_macro_f1': scores['macro_f1'], 'elapsed_seconds': time.perf_counter() - started}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        (args.output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        if scores['macro_f1'] > best + 1e-4:
            best, best_epoch, stale = scores['macro_f1'], epoch, 0
            torch.save({'state_dict': model.state_dict(), 'config': config, 'epoch': epoch}, args.output / 'best.pt')
        else:
            stale += 1
        if stale >= config['patience']:
            break
    checkpoint = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    train_scores, _, _ = evaluate(model, train_x, train_observed, train_y)
    val_scores, predictions, probabilities = evaluate(model, *data['validation'][:3])
    result = {'complete': True, 'best_epoch': best_epoch, 'epochs_run': len(history),
              'elapsed_seconds': time.perf_counter() - started, 'train': train_scores, 'validation': val_scores,
              'majority_class_accuracy_validation': 1 / 64,
              'limitations': ['Single development signer for validation; test remains untouched.',
                              'No verified mapping from class IDs to Spanish words yet.',
                              'Softmax scores are not calibrated confidence.',
                              'No bare-hand sign accuracy or mobile performance evaluation.']}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    with (args.output / 'validation_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'true_class_id', 'predicted_class_id', 'softmax_score', 'no_detection'])
        for path, true, pred, prob in zip(data['validation'][3], data['validation'][2], predictions, probabilities):
            writer.writerow([path, int(true) + 1, int(pred) + 1 if pred >= 0 else '', float(prob.max()) if pred >= 0 else 0., bool(pred < 0)])
    lines = ['# Primer clasificador experimental de LSA64', '',
             f'Época seleccionada: {best_epoch} de {len(history)} ejecutadas.',
             f'Videos usados para aprender: {config["train_clips_used"]}; vacíos excluidos: {config["train_empty_excluded"]}.',
             'Se evaluaron los 320 videos de validación, sin excluir las 14 secuencias vacías.', '',
             f'- Acierto en validación completa: {val_scores["accuracy"]:.2%}.',
             f'- Macro F1: {val_scores["macro_f1"]:.4f}.',
             f'- Clase correcta entre las cinco primeras: {val_scores["top5_accuracy"]:.2%}.',
             f'- Acierto solo en clips con detecciones (métrica complementaria): {val_scores["accuracy_on_clips_with_detection"]:.2%}.',
             f'- Acierto en entrenamiento completo: {train_scores["accuracy"]:.2%}.', '',
             'Los clips sin manos producen abstención, no una seña inventada. No se definió',
             'todavía un umbral de rechazo para otras entradas. El conjunto de prueba no se',
             'procesó ni se utilizó para seleccionar el modelo. Validación sí se usó para',
             'seleccionar la época, por lo que no es una evaluación final independiente.', '',
             'No demuestra reconocimiento de señas sin guantes ni funcionamiento en el celular.',
             'Las clases siguen identificadas por número; falta verificar su correspondencia',
             'con palabras antes de mostrarlas en la aplicación.', '']
    (args.output / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'best_epoch': best_epoch, 'validation_accuracy': val_scores['accuracy'],
                     'macro_f1': val_scores['macro_f1'], 'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=BASE / 'data/training_runs/gru_baseline_v1')
    run(parser.parse_args())

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_dataset import BASE, development_rows


def audit(folder):
    report = json.loads((folder / 'preparation.json').read_text(encoding='utf-8'))
    assert report['complete'] and not report['failures']
    selected = development_rows(report['mode'] == 'pilot')
    assert [r['path'] for r in report['videos']] == [r['path'] for r in selected]
    for row, expected in zip(report['videos'], selected):
        assert row['split'] == expected['split']
        assert row['signer_id'] == int(expected['signer_id']) <= 8
        name = Path(row['path']).stem
        raw_path = folder / 'landmarks' / (name + '.npz')
        sequence_path = folder / 'sequences' / (name + '.npz')
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == row['raw_sha256']
        assert hashlib.sha256(sequence_path.read_bytes()).hexdigest() == row['sequence_sha256']
        with np.load(raw_path) as raw, np.load(sequence_path) as seq:
            assert len(raw['landmarks']) == int(expected['frames'])
            assert seq['coordinates'].shape == (64, 2, 21, 3)
            assert seq['present'].shape == (64, 2)
            assert int(seq['class_index']) == int(expected['class_id']) - 1
            assert int(seq['signer_id']) == int(expected['signer_id'])
            indices = seq['source_frame_indices']
            assert indices[0] == 0 and indices[-1] == len(raw['landmarks']) - 1
            assert np.all(np.diff(indices) >= 0)
            np.testing.assert_array_equal(seq['present'], raw['present'][indices])
            np.testing.assert_array_equal(seq['timestamps_ms'], raw['timestamps_ms'][indices])
            assert np.isfinite(seq['coordinates']).all()
            assert (seq['coordinates'][~seq['present']] == 0).all()
            np.testing.assert_array_equal(seq['coordinates'][seq['present']], raw['landmarks'][indices][seq['present']])
            targets = np.linspace(raw['timestamps_ms'][0], raw['timestamps_ms'][-1], 64)
            nearest_error = np.abs(targets[:, None] - raw['timestamps_ms'][None, :]).min(axis=1)
            np.testing.assert_allclose(np.abs(targets - seq['timestamps_ms']), nearest_error)
    estimates = {}
    full = development_rows(False)
    for split in ('train', 'validation'):
        items = [r for r in report['videos'] if r['split'] == split]
        all_items = [r for r in full if r['split'] == split]
        frames = sum(r['frames'] for r in items)
        full_frames = sum(int(r['frames']) for r in all_items)
        seconds_per_frame = sum(r['elapsed_seconds'] for r in items) / frames
        estimates[split] = {'videos': len(all_items), 'frames': full_frames,
                            'estimated_seconds_total': seconds_per_frame * full_frames,
                            'estimated_seconds_remaining': seconds_per_frame * (full_frames - frames),
                            'estimated_raw_bytes': sum(r['raw_bytes'] for r in items) / frames * full_frames,
                            'estimated_sequence_bytes': sum(r['sequence_bytes'] for r in items) / len(items) * len(all_items)}
    is_pilot = report['mode'] == 'pilot'
    summary = {'verified_videos': len(selected),
               'reused_files_this_run': sum(r['reused'] for r in report['videos']), 'estimates': estimates,
               'estimate_limitations': ('Small fixed sample; approximate extrapolation, not a confidence interval.' if is_pilot else
                                        'Full development dataset processed; values describe measured extraction, not an extrapolation.') + ' Excludes model training and test.'}
    (folder / 'audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    lines = ['# Preparación de datos: tanda piloto' if report['mode'] == 'pilot' else '# Preparación de datos de desarrollo', '',
             f'Videos preparados y auditados: {len(selected)}.',
             f'Archivos reutilizados en la última ejecución: {summary["reused_files_this_run"]}.',
             f'Tiempo de extracción medido: {sum(r["elapsed_seconds"] for r in report["videos"]):.1f} segundos.',
             f'Extracciones originales: {report["total_raw_bytes"] / 2**20:.2f} MiB.',
             f'Secuencias preparadas: {report["total_sequence_bytes"] / 2**20:.2f} MiB.', '',
             '## Formato', '',
             '- 64 pasos temporales, 2 trayectorias, 21 puntos, 3 coordenadas.',
             '- Coordenadas normalizadas respecto de la imagen por MediaPipe; aún sin normalización adicional de posición o tamaño.',
             '- Máscara de presencia independiente: los ceros en manos ausentes son marcadores numéricos, no mediciones.',
             '- Muestreo de la observación más cercana en el tiempo, sin interpolar manos ausentes.',
             '- Se conservan índices originales, timestamps, duración, clase (0 a 63) y participante.',
             '- Los videos completamente sin detecciones se conservan y se identifican para revisión.', '',
             f'Secuencias sin ninguna mano entre los pasos muestreados: {len(report["all_missing_sequences"])}.', '',
             '## Estimación para entrenamiento y validación completos' if is_pilot else '## Medición de entrenamiento y validación completos', '',
             '| Grupo | Videos | Horas estimadas de extracción | Datos estimados (MiB) |' if is_pilot else
             '| Grupo | Videos | Horas de extracción medidas | Datos generados (MiB) |', '|---|---:|---:|---:|']
    for split, label in [('train', 'Entrenamiento'), ('validation', 'Validación')]:
        e = estimates[split]
        lines.append(f'| {label} | {e["videos"]} | {e["estimated_seconds_total"] / 3600:.2f} | {(e["estimated_raw_bytes"] + e["estimated_sequence_bytes"]) / 2**20:.1f} |')
    remaining = sum(e['estimated_seconds_remaining'] for e in estimates.values()) / 3600
    if is_pilot:
        lines += ['', f'Tiempo restante aproximado reutilizando esta tanda: {remaining:.2f} horas.',
              'Es una extrapolación de una muestra pequeña, no un intervalo estadístico.',
              'Puede variar por duración, detecciones, carga de la computadora y almacenamiento.',
              'No incluye entrenamiento del modelo ni procesamiento del conjunto de prueba.', '',
              'La tanda piloto utiliza 16 clases y la repetición 2; todavía no es el dataset completo.',
              'No se entrenó un clasificador ni se midió reconocimiento de señas.',
              'El proceso completo requiere ejecutar prepare_dataset.py con --full; conserva las',
              'salidas compatibles y verifica hashes antes de reutilizarlas.', '']
    else:
        lines += ['', 'La extracción y la auditoría del conjunto de desarrollo están completas.',
                  'Los tiempos suman las mediciones por video, incluida la tanda piloto reutilizada.',
                  'No incluyen entrenamiento del modelo ni procesamiento del conjunto de prueba.',
                  'Las secuencias vacías están identificadas para revisión y no se quitaron de validación.', '']
    (folder / 'RESULTADOS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'data/prepared_development')
    audit(parser.parse_args().output)

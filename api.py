# API de reconocimiento de señas
import argparse
import logging
import tempfile
import threading
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from recognizer import InvalidVideo, SignRecognizer


def create_app(recognizer=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
    CORS(app)
    engine = recognizer if recognizer is not None else SignRecognizer()
    busy = threading.BoundedSemaphore(1)

    @app.get('/health')
    def health():
        return jsonify({'status': 'ready', 'model_id': engine.model_id, 'experimental': True})

    @app.get('/vocabulary')
    def vocabulary():
        return jsonify({'signs': [{'class_id': k, 'label': v} for k, v in engine.labels.items()]})

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify({'error': 'El video es demasiado grande. Grabá hasta cuatro segundos con calidad baja.'}), 413

    @app.post('/recognize-sign')
    def recognize():
        if 'video' not in request.files:
            return jsonify({'error': 'Falta el video de la seña.'}), 400
        upload = request.files['video']
        if not upload.filename or Path(upload.filename).suffix.lower() not in ('.mp4', '.mov', '.webm'):
            return jsonify({'error': 'Formato de video no admitido.'}), 400
        if not busy.acquire(blocking=False):
            return jsonify({'error': 'El servicio está procesando otra seña. Probá nuevamente en unos segundos.'}), 429
        try:
            with tempfile.TemporaryDirectory(prefix='kaylla-sign-') as folder:
                path = Path(folder) / ('clip' + Path(upload.filename).suffix.lower())
                upload.save(path)
                if not path.stat().st_size:
                    return jsonify({'error': 'El video está vacío.'}), 400
                result = engine.predict_video(path)
            return jsonify(result)
        except InvalidVideo as exc:
            return jsonify({'error': str(exc)}), 422
        except Exception:
            app.logger.exception('Sign recognition failed')
            return jsonify({'error': 'No se pudo procesar la seña. Intentá nuevamente.'}), 500
        finally:
            busy.release()

    return app


if __name__ == '__main__':
    from waitress import serve
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5001)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    serve(create_app(), host=args.host, port=args.port, threads=4, max_request_body_size=25 * 1024 * 1024)

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
root = Path(__file__).resolve().parent / 'models'
root.mkdir(parents=True, exist_ok=True)
path = root / 'hand_landmarker.task'
if not path.exists():
    temporary = path.with_suffix('.download')
    with urlopen(URL, timeout=90) as response:
        temporary.write_bytes(response.read())
    with ZipFile(temporary) as bundle:
        if not bundle.namelist():
            raise ValueError('Empty model bundle')
    temporary.replace(path)
metadata = {'url': URL, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size}
path.with_suffix('.source.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(json.dumps(metadata, indent=2))

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
         (13,17),(0,17),(17,18),(18,19),(19,20)]


def preview(dataset: Path, folder: Path, output: Path, names: list[str]):
    if not names:
        names = [p.stem for p in sorted((folder / 'landmarks').glob('*.npz'))[:4]]
    if not names:
        raise ValueError('No saved landmarks found')
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 3.2 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        data = np.load(folder / 'landmarks' / (name + '.npz'))
        points = data['landmarks']
        assert points.shape[1:] == (2, 21, 3)
        assert data['present'].shape == points.shape[:2]
        assert np.all(np.diff(data['timestamps_ms']) > 0)
        cap = cv2.VideoCapture(str(dataset / (name + '.mp4')))
        try:
            for col, index in enumerate([len(points)//4, len(points)//2, 3*len(points)//4]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(data['frame_indices'][index]))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode {name}')
                h, w = frame.shape[:2]
                ax = axes[row, col]
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for hand, color in enumerate(['#ff6600', '#00ffff']):
                    if not data['present'][index, hand]:
                        assert np.isnan(points[index, hand]).all()
                        continue
                    xy = points[index, hand, :, :2] * [w, h]
                    for a, b in EDGES:
                        ax.plot(xy[[a,b],0], xy[[a,b],1], color=color, linewidth=1)
                    ax.scatter(xy[:,0], xy[:,1], color=color, s=4)
                ax.set_title(f'{name} | {int(data["timestamps_ms"][index])} ms', fontsize=9)
                ax.set_xlim(0,w)
                ax.set_ylim(h,0)
                ax.axis('off')
        finally:
            cap.release()
            data.close()
    fig.suptitle('Diagnóstico de extracción; no es una predicción de señas', fontsize=12)
    fig.tight_layout()
    fig.savefig(output, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--probe', type=Path, default=base / 'data/landmark_probe')
    parser.add_argument('--output', type=Path, default=base / 'data/landmark_probe/preview.png')
    parser.add_argument('--videos', nargs='*', default=[])
    args = parser.parse_args()
    preview(args.dataset, args.probe, args.output, args.videos)

"""Portable IO and the unchanged archived artificial-2025 metric definitions."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENDPOINTS = ('overall', 'high', 'area_mean_error_1e15', 'mae_linear_1e15', 'rmse_linear_1e15')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def checked(root, entry):
    root = Path(root).resolve()
    p = (root / entry['file']).resolve()
    p.relative_to(root)
    if p.stat().st_size != entry['bytes'] or sha(p) != entry['sha256']:
        raise ValueError('File identity mismatch: ' + entry['file'])
    return p


def load_arrays(root, entry):
    p = checked(root, entry)
    with np.load(p, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    if set(data) != set(entry['arrays']):
        raise ValueError('Array fields changed: ' + entry['file'])
    for k, a in data.items():
        expected = entry['arrays'][k]
        h = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        if list(a.shape) != expected['shape'] or a.dtype.str != expected['dtype'] or h != expected['sha256']:
            raise ValueError('Array identity mismatch: ' + entry['file'] + ':' + k)
    return data


def metrics(prediction, y, linear, query, keep, observed, lat, high_threshold):
    query, keep = np.asarray(query, bool), np.asarray(keep, bool)
    if prediction.shape != query.shape or query.shape != keep.shape or y.shape != query.shape or linear.shape != query.shape:
        raise ValueError('Prediction, label or mask shape changed')
    if not query.any() or (query & keep).any() or not np.isfinite(prediction).all():
        raise ValueError('Invalid query/support or nonfinite prediction')
    if not np.array_equal(prediction[keep], observed[keep]):
        raise ValueError('Current observations were not retained exactly')
    yy, truth = y[query].astype(float), linear[query].astype(float)
    if not np.isfinite(yy).all() or not np.isfinite(truth).all() or not (truth > 0).all():
        raise ValueError('Invalid original linear reference')
    pp = prediction[query].astype(float)
    e = np.abs(pp - yy)
    high = yy > high_threshold
    with np.errstate(over='raise', invalid='raise'):
        delta = np.power(10., pp) - truth
        squared = delta * delta
    weights = np.broadcast_to(np.cos(np.deg2rad(lat.astype(float)))[None, :, None], query.shape)[query]
    return dict(query=int(query.sum()), keep=int(keep.sum()), high_count=int(high.sum()),
                overall=float(e.mean()), high=float(e[high].mean()) if high.any() else None,
                area_mean_error_1e15=float(abs(np.dot(weights, delta) / weights.sum())),
                mae_linear_1e15=float(np.abs(delta).mean()), rmse_linear_1e15=float(np.sqrt(np.mean(squared))))


def macro(rows):
    return {k: math.fsum(r[k] for r in rows if r[k] is not None) /
            sum(r[k] is not None for r in rows) if any(r[k] is not None for r in rows) else None
            for k in ENDPOINTS}

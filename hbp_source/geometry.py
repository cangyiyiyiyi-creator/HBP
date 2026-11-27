"""Bounded mask-only nearest-visible geometry; no observations or labels."""
from collections import OrderedDict
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def build(keep):
    assert keep.ndim == 2 and keep.dtype == bool
    height, width = keep.shape; size = keep.size
    known = np.flatnonzero(keep.reshape(-1)); unknown = np.flatnonzero(~keep.reshape(-1))
    indices = np.zeros((size, 3), np.int64)
    distance = np.zeros((size, 3), np.float64)
    valid = np.zeros((size, 3), bool)
    if not len(known) or not len(unknown): return indices, distance, valid
    coordinates = np.stack(np.unravel_index(known, (height, width)), 1)
    queries = np.stack(np.unravel_index(unknown, (height, width)), 1)
    tree = cKDTree(coordinates); count = min(3, len(known))
    distances, positions = tree.query(queries, k=min(count + 1, len(known)), workers=1)
    if distances.ndim == 1: distances, positions = distances[:, None], positions[:, None]
    selected = positions[:, :count]
    square = ((coordinates[selected] - queries[:, None]) ** 2).sum(-1)
    order = np.lexsort((known[selected], square), axis=1)
    selected = np.take_along_axis(selected, order, axis=1)
    indices[unknown, :count] = known[selected]
    distance[unknown, :count] = np.sqrt(np.take_along_axis(square, order, axis=1))
    valid[unknown, :count] = True
    ties = np.flatnonzero(distances[:, count] == distances[:, count - 1]) if len(known) > count else []
    for i in ties:
        node = unknown[i]
        # Include all cutoff ties before applying the stable row-major choice.
        cutoff_square = int(round(distances[i, count - 1] ** 2))
        radius = np.sqrt(cutoff_square) * (1. + 1e-12) + 1e-9
        candidates = np.asarray(tree.query_ball_point(queries[i], radius), dtype=np.int64)
        square = ((coordinates[candidates] - queries[i]) ** 2).sum(1)
        eligible = square <= cutoff_square
        candidates, square = candidates[eligible], square[eligible]
        assert len(candidates) >= count
        order = np.lexsort((known[candidates], square))[:count]
        indices[node, :count] = known[candidates[order]]
        distance[node, :count] = np.sqrt(square[order])
        valid[node, :count] = True
    return indices, distance, valid


class GeometryCache:
    def __init__(self, max_bytes=256 * 2**20):
        self.entries = OrderedDict(); self.max_bytes = max_bytes
        self.resident = 0; self.hits = 0; self.builds = 0

    def get(self, keep):
        mask = np.ascontiguousarray(keep, dtype=bool)
        key = (mask.shape, hashlib.sha256(mask.tobytes()).digest())
        if key in self.entries:
            self.hits += 1; self.entries.move_to_end(key); return self.entries[key]
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
        assert available >= 12 * 2**30, 'system memory reserve below12GiB'
        result = build(mask); size = sum(x.nbytes for x in result); self.builds += 1
        while self.entries and self.resident + size > self.max_bytes:
            _, removed = self.entries.popitem(last=False)
            self.resident -= sum(x.nbytes for x in removed)
        if size <= self.max_bytes:
            self.entries[key] = result; self.resident += size
        return result

    def summary(self):
        return {'max_bytes': self.max_bytes, 'resident_bytes': self.resident,
                'entries': len(self.entries), 'hits': self.hits, 'builds': self.builds,
                'key': 'shape+sha256(boolKmask)', 'geometry_only': True}


CACHE = GeometryCache()

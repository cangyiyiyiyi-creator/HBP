"""Generate HBP's fourteen prepared groups with the included frozen teacher."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
from verify_weights import HERE, checked_path, digest, verify_sources

sys.path.insert(0, str(HERE / 'teacher_source'))
from input_contract import load
from io_helpers import setup, delivery, state_digest, rng_digest
from teacher import FrozenTeacher, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--weights', help='Optional relocated copy of the exact frozen teacher')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    verify_sources()
    row = json.loads((HERE / 'WEIGHTS_MANIFEST.json').read_text())['teacher']
    if args.weights:
        weights = Path(args.weights)
        if weights.stat().st_size != row['bytes'] or digest(weights) != row['sha256']:
            raise ValueError('The exact frozen teacher is required')
    else:
        weights = checked_path(row)
    raw, lat, lon = load(args.input)
    if not np.isin(raw['xt'][19:26], [0, 1]).all():
        raise ValueError('History masks must be binary')
    if np.any(raw['xs'][0][raw['xs'][1] == 0] != 0):
        raise ValueError('Current observations must be zero outside K in prepared49 inputs')
    if not torch.cuda.is_available():
        raise RuntimeError('The frozen feature generation path requires CUDA')
    setup()
    model = FrozenTeacher()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval().requires_grad_(False)
    before, rng = state_digest(model), rng_digest()
    result = delivery(build(model, raw, lat, lon))
    if state_digest(model) != before or rng_digest() != rng:
        raise RuntimeError('Teacher state or RNG changed during feature generation')
    with output.open('xb') as stream:
        np.savez_compressed(stream, **result)
    print(json.dumps(dict(state='COMPLETE', teacher_step=7000, teacher_sha256=row['sha256'],
        groups=len(result), channels=99, output=str(output), labels_read=False)), flush=True)


if __name__ == '__main__':
    main()

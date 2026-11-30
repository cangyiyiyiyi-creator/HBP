"""Evaluate one fixed HBP checkpoint on the prepared artificial-2025 cases."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import argparse
import numpy as np
import torch
from .common import HERE, ROOT, read, write, sha
from inputs import KEYS, load, tensors
from cli import Model, configure, identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    identity()
    manifest = Path(args.manifest).resolve()
    cfg = read(manifest)
    if cfg['registry_sha256'] != sha(HERE / 'cases.json'):
        raise ValueError('Prepared data came from a different experiment registry')
    if any(r['split'] != 'test2025' for r in cfg['records']):
        raise ValueError('Use the generated test2025.json manifest')
    if len({r['id'] for r in cfg['records']}) != len(cfg['records']):
        raise ValueError('Duplicate cases')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    configure(3)
    model = Model()
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True), strict=True)
    model = model.cuda().eval()
    predictions = []
    with torch.no_grad():
        for i, row in enumerate(cfg['records']):
            path = (manifest.parent / row['file']).resolve()
            path.relative_to(manifest.parent)
            if sha(path) != row['sha256']:
                raise ValueError('Prepared case identity mismatch')
            b = tensors([load(path)], 'cuda')
            prediction = model(*(b[k] for k in KEYS))
            if not torch.isfinite(prediction).all() or not torch.equal(prediction[b['keep'].bool()], b['observed'][b['keep'].bool()]):
                raise ValueError('Nonfinite prediction or current-boundary change')
            dest = output / (row['id'] + '.npz')
            with dest.open('xb') as f:
                np.savez_compressed(f, prediction=prediction[0].cpu().numpy())
            predictions.append(dict(id=row['id'], file=dest.name, bytes=dest.stat().st_size,
                                    sha256=sha(dest), prepared_sha256=row['sha256']))
            print('Predicted', i + 1, '/', len(cfg['records']), flush=True)
    write(output / 'predictions.json', dict(registry_sha256=cfg['registry_sha256'],
          prepared_manifest_sha256=sha(manifest), checkpoint_sha256=sha(args.weights),
          model_source_identity_sha256=sha(ROOT / 'SOURCE_IDENTITY.json'), records=predictions))


if __name__ == '__main__':
    main()

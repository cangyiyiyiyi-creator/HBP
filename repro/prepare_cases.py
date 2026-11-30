"""Generate exact 99-channel cases once with the published frozen teacher."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import argparse
import numpy as np
import torch
from .common import HERE, ROOT, read, write, sha, checked, load_arrays
import teacher_generate as teacher
from inputs import load as load_prepared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True, help='New directory for generated prepared99 cases')
    p.add_argument('--split', choices=('train', 'dev', 'test2025', 'all'), default='all')
    p.add_argument('--case', action='append', help='Optional exact case ID; repeat for multiple cases')
    args = p.parse_args()
    cfg = read(HERE / 'cases.json')
    rows = [r for r in cfg['records'] if args.split == 'all' or r['split'] == args.split]
    if args.case:
        rows = [r for r in rows if r['id'] in set(args.case)]
        if {r['id'] for r in rows} != set(args.case):
            raise ValueError('Unknown or split-mismatched case ID')
    if not rows:
        raise ValueError('No selected cases')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    teacher.verify_sources()
    wrow = read(ROOT / 'WEIGHTS_MANIFEST.json')['teacher']
    weights = teacher.checked_path(wrow)
    teacher.setup()
    model = teacher.FrozenTeacher()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model = model.cuda().eval().requires_grad_(False)
    before = teacher.state_digest(model)
    records = []
    for i, row in enumerate(rows):
        source = checked(args.data, row['input'])
        raw, lat, lon = teacher.load(source)
        # build has access only to five input groups and coordinates, never to labels/Q.
        rng = teacher.rng_digest()
        result = teacher.delivery(teacher.build(model, raw, lat, lon))
        if teacher.rng_digest() != rng or teacher.state_digest(model) != before:
            raise RuntimeError('Teacher state or RNG changed')
        labels = load_arrays(args.data, row['labels'])
        result.update(labels)
        result.update(lat=lat, lon=lon)
        path = output / 'cases' / row['split'] / (row['id'] + '.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            np.savez_compressed(f, **result)
        load_prepared(path, supervised=True)
        records.append({k: row[k] for k in ('id', 'split', 'region', 'date', 'donor')})
        records[-1].update(file=path.relative_to(output).as_posix(), sha256=sha(path),
                           source_input_sha256=row['input']['sha256'])
        print('Prepared', i + 1, '/', len(rows), row['id'], flush=True)
    binding = dict(registry_sha256=sha(HERE / 'cases.json'), teacher_sha256=wrow['sha256'])
    write(output / 'cases.json', dict(binding, records=records))
    train_dev = [r for r in records if r['split'] in ('train', 'dev')]
    tests = [r for r in records if r['split'] == 'test2025']
    if train_dev:
        write(output / 'train_dev.json', dict(binding, records=train_dev))
    if tests:
        write(output / 'test2025.json', dict(binding, records=tests))


if __name__ == '__main__':
    main()

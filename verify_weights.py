"""Verify included weight hashes; optionally load every tensor state strictly on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked_path(row):
    path = (HERE / row['file']).resolve()
    path.relative_to(HERE.resolve())
    if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
        raise ValueError('Weight identity mismatch: ' + row['file'])
    return path


def verify_sources():
    manifest = json.loads((HERE / 'WEIGHTS_MANIFEST.json').read_text())
    for name, field in [('SOURCE_IDENTITY.json', 'model_source_identity_sha256'), ('TEACHER_SOURCE_IDENTITY.json', 'teacher_source_identity_sha256')]:
        if digest(HERE / name) != manifest[field]:
            raise ValueError('Source manifest binding mismatch: ' + name)
        for row in json.loads((HERE / name).read_text())['files']:
            if digest(HERE / row['file']) != row['sha256']:
                raise ValueError('Source identity mismatch: ' + row['file'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load', action='store_true', help='Strictly load all teacher/HBP state dictionaries on CPU')
    args = parser.parse_args()
    manifest = json.loads((HERE / 'WEIGHTS_MANIFEST.json').read_text())
    verify_sources()
    rows = [manifest['teacher']] + manifest['hbp']
    paths = [checked_path(row) for row in rows]
    loaded = []
    if args.load:
        import torch
        torch.set_num_threads(2)
        sys.path.insert(0, str(HERE / 'hbp_source'))
        from model import Model
        sys.path.insert(0, str(HERE / 'teacher_source'))
        from teacher import FrozenTeacher
        for i, (row, path) in enumerate(zip(rows, paths)):
            state = torch.load(path, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) and torch.isfinite(v).all() for v in state.values()):
                raise ValueError('Expected finite tensor state dictionary: ' + row['file'])
            model = FrozenTeacher() if i == 0 else Model()
            model.load_state_dict(state, strict=True)
            if not all(torch.equal(model.state_dict()[k], v) for k, v in state.items()):
                raise ValueError('Loaded tensor differs: ' + row['file'])
            loaded.append(dict(file=row['file'], tensors=len(state), parameters=sum(p.numel() for p in model.parameters())))
    print(json.dumps(dict(state='PASS', weight_files=len(paths), sha256_verified=True,
        source_identity_verified=True, strict_cpu_load=args.load, loaded=loaded)), flush=True)


if __name__ == '__main__':
    main()

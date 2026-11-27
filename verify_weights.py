"""Verify packaged weight hashes and optionally load tensors safely on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load', action='store_true',
                        help='Load with weights_only=True and strictly check all HBP state dictionaries.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'WEIGHTS_MANIFEST.json').read_text(encoding='utf8'))
    records = [('teacher', manifest['teacher'])] + [('hbp', row) for row in manifest['hbp']]
    source_file = ROOT / 'SOURCE_IDENTITY.json'
    source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    if source_hash != manifest['model_source_identity_sha256']:
        raise ValueError('Source-identity manifest does not match the weight package')
    for row in json.loads(source_file.read_text(encoding='utf8'))['files']:
        if hashlib.sha256((ROOT / row['file']).read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Model source mismatch: ' + row['file'])
    model = None
    if args.load:
        import torch
        sys.path.insert(0, str(ROOT / 'hbp_source'))
        from model import Model
        model = Model().cpu()
    checks = []
    for kind, record in records:
        path = (ROOT / record['file']).resolve()
        if ROOT not in path.parents:
            raise ValueError('Weight path leaves the repository')
        data = path.read_bytes()
        if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
            raise ValueError('Weight integrity mismatch: ' + record['file'])
        check = {'file': record['file'], 'bytes': len(data), 'sha256_verified': True}
        if args.load:
            state = torch.load(path, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or not state:
                raise ValueError('Expected a nonempty state dictionary: ' + record['file'])
            if not all(isinstance(key, str) and isinstance(value, torch.Tensor)
                       for key, value in state.items()):
                raise ValueError('Expected named tensors only: ' + record['file'])
            if not all(torch.isfinite(value).all().item() for value in state.values()):
                raise ValueError('Nonfinite parameter: ' + record['file'])
            check['tensors_finite'] = True
            check['tensor_count'] = len(state)
            if kind == 'hbp':
                model.load_state_dict(state, strict=True)
                check['strict_hbp_load'] = True
            else:
                check['teacher_architecture_load_tested'] = False
        checks.append(check)
    print(json.dumps({'weights': len(checks), 'checks': checks,
                      'teacher_architecture_source_included': False,
                      'full_cuda_inference_tested': False}, indent=2))


if __name__ == '__main__':
    main()

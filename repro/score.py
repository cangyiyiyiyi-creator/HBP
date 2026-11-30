"""Score frozen artificial-2025 predictions using the exact original linear labels."""
from pathlib import Path
import argparse
import numpy as np
from .common import HERE, read, write, checked, load_arrays, sha, metrics, macro


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--predictions', required=True, help='predictions.json from repro.predict')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = read(HERE / 'cases.json')
    pm = Path(args.predictions).resolve()
    preds = read(pm)
    if preds['registry_sha256'] != sha(HERE / 'cases.json'):
        raise ValueError('Experiment registry mismatch')
    rows = {r['id']: r for r in cfg['records'] if r['split'] == 'test2025'}
    ids = [r['id'] for r in preds['records']]
    if len(set(ids)) != len(ids) or not ids or any(i not in rows for i in ids):
        raise ValueError('Invalid or duplicate test cases')
    results = []
    for pred in preds['records']:
        r = rows[pred['id']]
        inputs, labels = load_arrays(args.data, r['input']), load_arrays(args.data, r['labels'])
        with np.load(checked(pm.parent, pred), allow_pickle=False) as z:
            pp = z['prediction']
        vals = metrics(pp, labels['y'], labels['linear'], labels['miss'], inputs['xs'][1:2],
                       inputs['xs'][0:1], inputs['lat'], cfg['high_threshold'])
        results.append(dict(id=r['id'], date=r['date'], region=r['region'], donor=r['donor'], **vals))
    write(args.output, dict(state='COMPLETE', full_974_cases=len(ids) == 974,
          subset_evaluation=len(ids) != 974, checkpoint_sha256=preds['checkpoint_sha256'],
          registry_sha256=sha(HERE / 'cases.json'), predictions_manifest_sha256=sha(pm),
          high_threshold=cfg['high_threshold'], aggregation='Case macro; high excludes cases with no high query pixels',
          metrics=macro(results), records=results))


if __name__ == '__main__':
    main()

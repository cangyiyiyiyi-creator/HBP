"""Verify every supplied experiment input, original label and fixed K/Q mask."""
import argparse
import numpy as np
from .common import HERE, read, checked, load_arrays, write, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, help='Extracted input-data directory')
    p.add_argument('--report', required=True)
    args = p.parse_args()
    cfg = read(HERE / 'cases.json')
    masks_path = checked(HERE, cfg['fixed_masks'])
    with np.load(masks_path, allow_pickle=False) as masks:
        for i, row in enumerate(cfg['records']):
            d, labels = load_arrays(args.data, row['input']), load_arrays(args.data, row['labels'])
            shape, n = tuple(row['shape']), int(np.prod(row['shape']))
            k = np.unpackbits(masks[row['mask_keys']['keep']], bitorder='little', count=n).reshape(shape).astype(bool)
            q = np.unpackbits(masks[row['mask_keys']['query']], bitorder='little', count=n).reshape(shape).astype(bool)
            if not np.array_equal(k, d['xs'][1:2]) or not np.array_equal(q, labels['miss']):
                raise ValueError('Fixed mask mismatch: ' + row['id'])
            if (k & q).any() or k.sum() != row['n_keep'] or q.sum() != row['n_query']:
                raise ValueError('Invalid mask support')
            for key, channels in zip(cfg['raw_keys'], cfg['channels']):
                a = d[key]
                if a.dtype != np.float32 or a.shape != (channels, *shape[-2:]) or not np.isfinite(a).all():
                    raise ValueError('Input contract changed: ' + row['id'] + ':' + key)
            if (np.diff(d['lat']) <= 0).any() or (np.diff(d['lon']) <= 0).any():
                raise ValueError('Coordinate order changed')
            if i % 200 == 0:
                print('Verified', i + 1, '/', len(cfg['records']), flush=True)
    write(args.report, dict(state='PASS', cases=len(cfg['records']), splits=cfg['counts'],
                           registry_sha256=sha(HERE / 'cases.json'), real_data_scored=False))


if __name__ == '__main__':
    main()

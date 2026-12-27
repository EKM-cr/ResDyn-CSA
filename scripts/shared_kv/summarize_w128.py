"""Recompute the paired comparisons from integer counts (standard library only)."""
import argparse
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[2]/'results'/'w128'
SEEDS = (42, 1337, 2026, 3407, 12345)
NAMES = ('csa', 'resdyn')
PARAMS = dict(csa=1053200, resdyn=1007248)


def scores(record, probe=False):
    assert set(record) == {'inside', 'outside'}
    expected = [(16336, 437), (3858, 75)] if probe else [(130342, 3425), (33670, 671)]
    for key, (tokens, seqs) in zip(('inside', 'outside'), expected):
        c, n, e, k = record[key]
        assert all(type(i) is int for i in (c,n,e,k))
        assert (n,k) == (tokens,seqs) and 0 <= c <= n and 0 <= e <= k
        assert k-e <= n-c <= 64*(k-e)
    both = [a+b for a,b in zip(record['inside'], record['outside'])]
    result = {}
    for label, (c,n,e,k) in dict(all=both, **record).items():
        result[label+'_exact'] = 100*e/k
        result[label+'_token'] = 100*c/n
    return result


def read(root, extended=False):
    steps = 8000 if extended else 4000
    suffix = '_8k' if extended else ''
    runs = {}
    for seed in SEEDS:
        for name in NAMES:
            x = json.loads((root/f'{name}_{seed}{suffix}.json').read_text())
            assert (x['model'], x['seed'], x['data_seed']) == (name, seed, seed+1000000)
            assert (x['steps'], x['params'], x['batch'], x['seq']) == (steps, PARAMS[name], 16, 256)
            assert (x['probe_seed'], x['eval_seed']) == (9999, 12345)
            assert set(map(int,x['trajectory'])) == {500,1000,2000,3000,4000} | ({6000,8000} if extended else set())
            for r in x['trajectory'].values():
                scores(r, True)
            scores(x['final'])
            if extended:
                scores(x['midpoint'])
            runs[seed,name] = x
        for field in ['common_init_sha256', 'batches_sha256'] + (['midpoint_sha256'] if extended else []):
            a,b = [runs[seed,k][field] for k in NAMES]
            assert a == b and len(bytes.fromhex(a)) == 32
    for field in ('common_init_sha256', 'batches_sha256'):
        assert len({x[field] for x in runs.values()}) == len(SEEDS)
    return runs


def pairs(runs, metric, at='final'):
    def get(x):
        if isinstance(at,int):
            return scores(x['trajectory'][str(at)],True)[metric]
        return scores(x[at])[metric]
    return [[get(runs[s,k]) for k in NAMES] for s in SEEDS]


def stats(rows):
    a,b = zip(*rows)
    d = [y-x for x,y in rows]
    return [(st.mean(v),st.stdev(v)) for v in (a,b,d)]


def report(runs, checkpoint='final'):
    print('CSA / ResDyn / paired difference (mean +/- sample SD)')
    for metric in scores(next(iter(runs.values()))['final']):
        rows = pairs(runs,metric,checkpoint)
        print(metric, ' '.join(f'{m:.4f} +/- {s:.4f}' for m,s in stats(rows)))
    for s,(a,b) in zip(SEEDS,pairs(runs,'all_exact',checkpoint)):
        print(f'seed {s:5d}  exact {a:.4f}  {b:.4f}  {b-a:+.4f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=ROOT)
    parser.add_argument('--primary-only', action='store_true')
    args = parser.parse_args()
    primary = read(args.root)
    print('Primary, step 4000')
    report(primary)
    if args.primary_only:
        return
    extra = read(args.root, True)
    for k, v in extra.items():
        assert v['common_init_sha256'] == primary[k]['common_init_sha256']
        assert v['midpoint_sha256'] == primary[k]['batches_sha256']
    matched = sum(v['midpoint']==primary[k]['final'] for k,v in extra.items())
    print('Replayed step 4000 test counts identical in', matched, 'of 10 runs')
    if matched != 10:
        report(extra, 'midpoint')
    print('Extension, step 8000')
    report(extra)


if __name__ == '__main__':
    main()

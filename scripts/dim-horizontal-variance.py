"""Compare per-candidate score dispersion with the existing worker-wise scales."""
import json
from pathlib import Path

root = Path('results/dim-study/spherical-global-local-k')


def read(name):
    return [json.loads(line) for line in (root/name).read_text().splitlines()]


old, rows = read('k0.jsonl'), read('horizontal.jsonl')
assert len(rows) == 104
assert len({(r['layout'], r['scoring'], r['limit'], r['method']) for r in rows}) == 104


def one(layout, scoring, limit, method):
    matched = [r for r in rows if r['layout'] == layout and r['scoring'] == scoring
               and r['limit'] == limit and r['method'] == method]
    assert len(matched) == 1
    return matched[0]


for r in old:
    new = one(r['layout'], r['scoring'], r['limit'], r['method'])
    for metric in ('coverage', 'overlap', 'recall'):
        assert abs(new[metric]-r[metric]) < 1e-10, (r['layout'],r['method'],r['limit'],metric)
for r in rows:
    assert r['global_k'] == 1024 and r['probes'] == 64 and r['local_k'] == 0
    assert r['queries'] == 3490 and r['workers'] == 8
    oracle = one(r['layout'],r['scoring'],r['limit'],'oracle')
    assert abs(oracle['coverage']-r['coverage']) < 1e-10

print('# Within-document partial-score variance\n')
print('Same centroid-free eight-worker Euclidean experiment, global spherical K=1024, nprobe=64, '
      '8,841,823 documents and 3,490 evaluation queries. Each new estimator uses the cutoff-centered '
      'censored common shift and cutoff midpoint, replacing the worker-wise score scale with dispersion '
      'across the observed scores of each candidate. Candidate selection and network traffic are identical.\n')
print('- Document raw scale: sample standard deviation of observed partial scores. Reuse reply scales when fewer than two different scores are available.')
print('- Document excess scale: sample standard deviation of observed scores minus their corresponding worker cutoffs, with the same fallback.')
print('- Document normalized scale: compute sample standard deviation of observed cutoff-relative scores divided by each worker’s corpus-derived standard deviation. Multiply worker scales by that candidate-specific factor, and retain the original worker scales when dispersion cannot be estimated.\n')
print('The first two variants use only returned scores and cutoffs. The normalized variant also retains the existing corpus-derived score variance.\n')
methods = ('cutoff', 'cutoff_base_common_midpoint', 'reply_scale_common_midpoint',
           'document_raw_scale_midpoint', 'document_excess_scale_midpoint', 'document_normalized_scale_midpoint')
for layout in ('contiguous','rotation'):
    print(f'## {layout}\n')
    print('| L | Method | Coverage % | Overlap % | Recall % |')
    print('|---:|---|---:|---:|---:|')
    for limit in (10,50,100,150):
        for method in methods:
            r = one(layout,'euclidean',limit,method)
            print(f"| {limit} | {method} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
    print()

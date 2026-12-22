"""Validate the centroid-free Euclidean scoring ablation."""
import json
from pathlib import Path

root = Path('results/dim-study/spherical-global-local-k')


def read(name):
    return [json.loads(line) for line in (root/name).read_text().splitlines()]


rows = [r for r in read('k0.jsonl') if not r['method'].startswith('document_')]
assert len(rows) == 80
assert len({(r['layout'], r['scoring'], r['limit'], r['method']) for r in rows}) == 80
k1, k4 = read('k1.jsonl'), read('k4.jsonl')
limits = (10, 50, 100, 150)
methods = ('cutoff', 'raw_mean', 'raw_mean_midpoint', 'zero_base_common_midpoint',
           'cutoff_base_common_midpoint', 'reply_scale_common_midpoint')


def one(rows, layout, limit, method):
    matched = [r for r in rows if r['layout'] == layout and r['scoring'] == 'euclidean'
               and r['limit'] == limit and r['method'] == method]
    assert len(matched) == 1
    return matched[0]


for r in rows:
    assert r['local_k'] == 0 and r['global_k'] == 1024 and r['probes'] == 64
    assert r['workers'] == 8 and r['queries'] == 3490
    if r['scoring'] == 'euclidean':
        oracle = one(rows, r['layout'], r['limit'], 'oracle')
        assert abs(oracle['coverage']-r['coverage']) < 1e-10
        assert abs(oracle['coverage']-oracle['overlap']) <= 1/34900 + 1e-10
        control = one(k1, r['layout'], r['limit'], 'cutoff')
        assert abs(control['coverage']-r['coverage']) < 1e-10
        if r['method'] == 'cutoff':
            for metric in ('overlap', 'recall'):
                assert abs(r[metric]-control[metric]) < 1e-10

print('# Centroid-free Euclidean score estimation\n')
print('Global spherical K=1024, nprobe=64, eight workers, all 3,490 queries and 8,841,823 documents. '
      'Same contiguous and rotation layouts, Euclidean candidate lists and network payload. '
      'K=0 removes centroid fitting, cluster IDs, centroid/norm priors and document-specific coordinator metadata from Euclidean ranking.\n')
print('- Raw mean estimates an absent score using the mean of returned scores, clipped at the missing worker cutoff. Raw mean midpoint averages that estimate and the cutoff.')
print('- Zero-base common midpoint retains the shared censored shift, with zero mean anchor and score standard deviation obtained from unclustered document sample covariance.')
print('- Cutoff-base common midpoint uses the worker cutoff as its anchor, with the same sample-derived standard deviation.')
print('- Reply-scale common midpoint uses the cutoff anchor and the standard deviation of each worker’s returned scores. This estimator needs only the existing response payloads.')
print('- K=1 and K=4 common midpoint results are existing controls. No fitted query parameters are used.\n')
for layout in ('contiguous','rotation'):
    print(f'## {layout}\n')
    print('| L | Method | Coverage % | Overlap % | Recall % |')
    print('|---:|---|---:|---:|---:|')
    for limit in limits:
        selected = [(method, one(rows, layout, limit, method)) for method in methods]
        selected.extend((f'K={k} common midpoint', one(previous, layout, limit, 'common_midpoint'))
                        for k,previous in ((1,k1),(4,k4)))
        for method,r in selected:
            print(f"| {limit} | {method} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
    print()

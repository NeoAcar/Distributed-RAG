"""Validate local cluster covariance ablations at fixed Euclidean candidates."""
import json
from pathlib import Path

root = Path('results/dim-study/spherical-global-local-k')


def read(name):
    return [json.loads(line) for line in (root/name).read_text().splitlines()]


def one(rows, layout, limit, method):
    found = [r for r in rows if r['layout'] == layout and r['limit'] == limit
             and r['scoring'] == 'euclidean' and r['method'] == method]
    assert len(found) == 1
    return found[0]


control = read('k0.jsonl')
results = {}
for k in (16,64,1024):
    rows = read(f'variance-k{k}.jsonl')
    assert len(rows) == 96
    assert len({(r['layout'], r['scoring'], r['method'], r['limit']) for r in rows}) == 96
    for r in rows:
        assert r['local_k'] == k and r['global_k'] == 1024 and r['probes'] == 64
        assert r['queries'] == 3490 and r['workers'] == 8
        if r['scoring'] == 'euclidean':
            oracle = one(rows,r['layout'],r['limit'],'oracle')
            assert abs(r['coverage']-oracle['coverage']) < 1e-10
            if r['method'] in ('cutoff','global_scale_common_midpoint'):
                old = one(control,r['layout'],r['limit'],
                          'cutoff' if r['method']=='cutoff' else 'cutoff_base_common_midpoint')
                for metric in ('coverage','overlap','recall'):
                    assert abs(r[metric]-old[metric]) < 1e-10, (r['layout'],r['method'],r['limit'],metric)
    results[k] = rows

print('# Local cluster query-dependent score variance\n')
print('Global spherical K=1024, nprobe=64, eight workers, 8,841,823 documents, 3,490 queries. '
      'Same Euclidean candidates, cutoff anchor and censored common midpoint as the centroid-free control. '
      'For each worker-local cluster, estimate the covariance of its 48 embedding coordinates and squared norm '
      'on the frozen document sample. For the query slice q, compute the score variance '
      'as [q, -0.5] C [q, -0.5]ᵀ, where C is the cluster covariance. No centroid score prediction is used. '
      'The pooled estimator averages global and local variances before taking the square root, with fixed equal weights. '
      'Both variants fall back to global variance for clusters containing fewer than two training documents.\n')
for layout in ('contiguous','rotation'):
    print(f'## {layout}\n')
    print('| L | Method | K=16 coverage / overlap / recall % | K=64 coverage / overlap / recall % | K=1024 coverage / overlap / recall % |')
    print('|---:|---|---:|---:|---:|')
    for limit in (10,50,100,150):
        for method in ('cutoff','global_scale_common_midpoint','cluster_scale_common_midpoint','pooled_scale_common_midpoint'):
            vals = [' / '.join(f'{100*r[m]:.2f}' for m in ('coverage','overlap','recall'))
                    for r in (one(results[k],layout,limit,method) for k in (16,64,1024))]
            print(f'| {limit} | {method} | '+' | '.join(vals)+' |')
    print()
print('## Additional coordinator metadata\n')
print('FP32 full 49-by-49 covariance tables total 1.23 MB at K=16, 4.92 MB at K=64 and 78.68 MB at K=1024. '
      'Document-local cluster tags require 70.73 MB with uint8 encoding at K=16/64, or 141.47 MB with uint16 encoding at K=1024. '
      'No candidate-specific norm table is used by these predictors; network payload is unchanged. '
      'The covariance matrix can be stored symmetrically if desired; this experiment uses the full matrix.\n')

"""Compare the local Euclidean K sweep at fixed global IVF routing."""
import json
from pathlib import Path

OLD = Path('results/dim-study/spherical-global')
ROOT = Path('results/dim-study/spherical-global-local-k')
LIMITS = (10, 50, 100, 150)
METHODS = (('euclidean', 'cutoff'), ('euclidean', 'common_midpoint'),
           ('cosine_selection', 'expected_midpoint'))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def one(rows, layout, scoring, method, limit):
    matches = [r for r in rows if r['layout'] == layout
               and r.get('scoring', 'cosine_selection') == scoring
               and r['method'] == method and r['limit'] == limit
               and (scoring != 'euclidean' or method == 'oracle'
                    or r.get('stage') == 'prediction')]
    assert len(matches) == 1, (layout, scoring, method, limit)
    return matches[0]


control = [r for r in read(OLD/'suite.jsonl') if r.get('clustering') == 'euclidean']
control += read(OLD/'cosine.jsonl') + read(OLD/'15x.jsonl')
rows_by_k = {256: control}
for k in (1, 4, 8, 16, 64):
    rows = read(ROOT/f'k{k}.jsonl')
    assert len(rows) == 2*len(LIMITS)*17
    assert len({(r['layout'], r['scoring'], r['method'], r['limit']) for r in rows}) == len(rows)
    for r in rows:
        assert r['local_k'] == k and r['global_k'] == 1024
        assert r['probes'] == 64 and r['queries'] == 3490 and r['workers'] == 8
        oracle = one(rows, r['layout'], r['scoring'], 'oracle', r['limit'])
        assert abs(r['coverage']-oracle['coverage']) < 1e-10
        assert abs(oracle['coverage']-oracle['overlap']) <= 1/34900 + 1e-10
    rows_by_k[k] = rows

print('# Local Euclidean K sweep\n')
print('Global spherical K=1024, nprobe=64, eight workers, 3,490 queries, 8,841,823 documents. '
      'Local K=1/4/8/16/64 is trained from the same document-only sample on each layout. '
      'K=1 uses one centroid per worker, eliminating local cluster identity variation. The previous K=256 suite, cosine, and 15× measurement provide the comparison. '
      'Coverage / overlap / relevance recall are percentages. Network payload stays fixed at every L.\n')
for layout in ('contiguous', 'rotation'):
    print(f'## {layout}\n')
    print('| Candidates per worker | Method | K=1 | K=4 | K=8 | K=16 | K=64 | K=256 | Bytes/query |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for l in LIMITS:
        for scoring, method in METHODS:
            results = [one(rows_by_k[k], layout, scoring, method, l) for k in (1,4,8,16,64,256)]
            assert max(r['coverage'] for r in results)-min(r['coverage'] for r in results) <= 1/34900 + 1e-10, (layout,l,scoring)
            values = [' / '.join(f'{100*r[m]:.2f}' for m in ('coverage','overlap','recall')) for r in results]
            print(f'| {l} | {scoring} {method} | '+' | '.join(values)+f' | {4000+64*l:,} |')
    print()
print('## Local cluster metadata\n')
print('| Local K | FP32 centroids (MB) | Current uint8 tags (MB) | Ideal packed tags (MB) |')
print('|---:|---:|---:|---:|')
for k in (1,4,8,16,64,256):
    print(f'| {k} | {8*k*48*4/1e6:.4f} | {8841823*8/1e6:.2f} | {8841823*8*(k-1).bit_length()/8/1e6:.2f} |')
print('\nThe packed sizes are theoretical. The implementation retains one byte per local cluster tag, '
      'and the centroid table sizes exclude other estimator metadata such as residual moments and norms.')

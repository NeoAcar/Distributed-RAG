"""Validate and compare the enlarged spherical IVF experiment."""
import json
from pathlib import Path

ROOT = Path('results/dim-study/spherical-global-k8192')
OLD = Path('results/dim-study/spherical-global')
PROBES = (32, 128, 512, 1024)
LIMITS = (10, 25, 50, 100, 122, 150, 200, 500, 1000)
METHODS = (('euclidean', 'cutoff'), ('euclidean', 'common_midpoint'),
           ('cosine_selection', 'expected_midpoint'))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def one(rows, **values):
    matches = [r for r in rows if all(r.get(k) == v for k, v in values.items())]
    assert len(matches) == 1, values
    return matches[0]


def pct(x):
    return f'{100*x:.2f}'


def metrics(r):
    return ' / '.join(pct(r[k]) for k in ('coverage', 'overlap', 'recall'))


fit = json.loads((ROOT/'fit.json').read_text())
assert fit['nlist'] == 8192 and fit['rows'] == 8_841_823 and fit['empty_lists'] == 0
assert len(fit['training_objective']) == 12
assert all(a <= b for a, b in zip(fit['training_objective'], fit['training_objective'][1:]))
old, baselines = read(OLD/'baselines.jsonl'), read(ROOT/'baselines.jsonl')
assert len(baselines) == 56
for r in baselines:
    assert r['queries'] == 3490 and r['global_k'] == 8192 and r['id_bytes'] == 4
    if r['probes']:
        d = one(baselines, method='direct', workers=1, probes=r['probes'])
        for key in ('overlap', 'recall', 'ordered_id_sha256', 'rows_per_query'):
            assert r[key] == d[key]
print('# Spherical global IVF K=8192\n')
print('8,841,823 normalized FP32 vectors, 384 dimensions, 3,490 evaluation queries. '
      'Global K=8192 and nprobe=32/128/512/1024. Global spherical training uses '
      '524,288 uniformly sampled documents and 12 Lloyd iterations. Local Euclidean K=256. '
      'Both contiguous and fixed rotation layouts use eight workers. Traffic is modeled; '
      'distributed latency is unmeasured. Overlap uses exact top 10, recall uses relevance labels. The FP32 Euclidean oracle differs from the dot-product reference by up to one top-10 slot across all 3,490 queries.\n')
print(f"Cluster size range: {fit['min_list']:,}–{fit['max_list']:,} documents.\n")
print('## Direct IVF before and after\n')
print('| Old → new nprobe | Old → new overlap % | Old → new recall % | Old → new rows/query |')
print('|---|---:|---:|---:|')
for p in PROBES:
    a = one(old, method='direct', workers=1, probes=p//8)
    b = one(baselines, method='direct', workers=1, probes=p)
    print(f"| {p//8} → {p} | {pct(a['overlap'])} → {pct(b['overlap'])} | {pct(a['recall'])} → {pct(b['recall'])} | {a['rows_per_query']:,.0f} → {b['rows_per_query']:,.0f} |")
print('\n## Non-dimension-split baselines\n')
print('| Method | Workers | Probes | Overlap % | Recall % | Scanned | Mean fanout | Mean busiest | P95 busiest | Bytes/query |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in baselines:
    print(f"| {r['method']} | {r['workers']} | {r['probes']} | {pct(r['overlap'])} | {pct(r['recall'])} | {r['rows_per_query']:,.0f} | {r['mean_fanout']:.2f} | {r['mean_busiest']:,.0f} | {r.get('p95_busiest',r['mean_busiest']):,.0f} | {r['modeled_bytes']:,.0f} |")
for p in PROBES:
    path = ROOT/f'best-p{p}.jsonl'
    if not path.exists():
        continue
    rows = read(path)
    assert len(rows) == 2*len(LIMITS)*17, (p,len(rows))
    for r in rows:
        assert r['global_k'] == 8192 and r['queries'] == 3490 and r['probes'] == p
        oracle = one(rows, layout=r['layout'], scoring=r['scoring'], limit=r['limit'], method='oracle')
        # FP32 Euclidean and dot-product reference rankings can differ at a near tie.
        tolerance = 1 / (3490 * 10) + 1e-10 if r['scoring'] == 'euclidean' else 1e-10
        assert abs(oracle['coverage']-oracle['overlap']) <= tolerance
        assert abs(r['coverage']-oracle['coverage']) < 1e-10
    lpt = one(baselines, method='lpt', workers=8, probes=p)
    print(f'\n## Dimension split, nprobe={p}\n')
    fixed = 8*(192+52+4*p)
    matching = int((lpt['modeled_bytes']-fixed)//64)
    tested = [l for l in LIMITS if l <= matching]
    if tested:
        print(f'Largest tested L within the LPT traffic budget: {max(tested)} (calculated maximum integer L: {matching}).\n')
    else:
        print('Routing and query overhead alone exceeds the LPT traffic budget.\n')
    print(f"8-worker LPT IVF: {pct(lpt['overlap'])}% overlap, {pct(lpt['recall'])}% recall, {lpt['modeled_bytes']:,.0f} bytes/query. Entries below are coverage / overlap / recall in percent.\n")
    for layout in ('contiguous', 'rotation'):
        print(f'### {layout}\n')
        print('| L | Bytes/query | Euclidean cutoff | Euclidean common midpoint | Cosine expected midpoint | Euclidean oracle | Cosine oracle |')
        print('|---:|---:|---:|---:|---:|---:|---:|')
        for l in LIMITS:
            selected = [one(rows, layout=layout, scoring=s, method=m, limit=l) for s,m in (*METHODS, ('euclidean','oracle'), ('cosine_selection','oracle'))]
            network = 8*(192+52+4*p+8*l)
            print(f'| {l} | {network:,} | '+' | '.join(map(metrics,selected))+' |')
        print()
    print(f'With existing 4-byte routing IDs, the fixed dimension-split payload is {8*(192+52+4*p):,} bytes before hits. A hypothetical lossless 2-byte routing ID saves {16*p:,} bytes/query in dimension split, {2*p:,} in LPT IVF. No routing protocol change was benchmarked.\n')
    if p == 512:
        previous = read(OLD/'15x.jsonl')
        print('### Previous K=1024 versus K=8192, rotation, 15×\n')
        print('| Method | K=1024 | K=8192 |')
        print('|---|---:|---:|')
        for s,m in METHODS:
            a = one(previous, layout='rotation', scoring=s, method=m, limit=150)
            b = one(rows, layout='rotation', scoring=s, method=m, limit=150)
            print(f'| {s} {m} | {metrics(a)} | {metrics(b)} |')

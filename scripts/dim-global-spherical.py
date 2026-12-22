"""Validate and summarize the separate global spherical IVF experiments."""
import json
from pathlib import Path

root=Path("results/dim-study")
new=root/"spherical-global"
def read(path): return [json.loads(l) for l in path.read_text().splitlines()]
oldbase=read(new/"old-baselines.jsonl")
base=read(new/"baselines.jsonl")
suite=read(new/"suite.jsonl")
cosine=read(new/"cosine.jsonl")
probe=read(new/"probes.jsonl")
assert len(oldbase)==len(base)==56
assert len(suite)==432 and len(cosine)==112 and len(probe)==120
assert all(r["queries"]==3490 for group in (oldbase,base,suite,cosine,probe) for r in group)
old={(r["method"],r["workers"],r["probes"]):r for r in oldbase}
b={(r["method"],r["workers"],r["probes"]):r for r in base}
s={(r["layout"],r["scoring"],r["stage"],r["method"],r["limit"]):r for r in suite}
c={(r["layout"],r["method"],r["limit"]):r for r in cosine}
assert len(s)==432 and len(c)==112
ref=json.loads((root/"ivf-reference.jsonl").read_text())
assert old["direct",1,64]["ordered_id_sha256"]==ref["ivf_digest"]
for collection in (oldbase,base):
    direct={r["probes"]:r for r in collection if r["method"]=="direct"}
    for r in collection:
        if r["probes"]:
            d=direct[r["probes"]]
            assert r["ordered_id_sha256"]==d["ordered_id_sha256"] and r["recall"]==d["recall"] and r["overlap"]==d["overlap"]
for r in suite:
    cutoff=s[r["layout"],r["scoring"],"prediction","cutoff",r["limit"]]
    assert r["coverage"]==cutoff["coverage"]
    if r["scoring"]=="euclidean" and (r["stage"],r["method"]) in (("distance","cutoff"),("distance","expected_distance"),("distance","midpoint")):
        p=s[r["layout"],"euclidean","prediction",r["method"],r["limit"]]
        assert all(abs(r[m]-p[m])<1e-12 for m in ("overlap","recall"))
    if r["method"]=="oracle":
        assert abs(r["coverage"]-r["overlap"])<1e-12
for r in cosine:
    if r["method"]=="oracle":
        assert abs(r["coverage"]-r["overlap"])<1e-12
for r in probe:
    if r["budget_probes"]==r["probes"]==64 and r["limit"] not in (116,120,124,130):
        cutoff=s[r["layout"],"euclidean","distance","cutoff",r["limit"]]
        assert all(abs(r[m]-cutoff[m])<1e-12 for m in ("coverage","overlap","recall"))

print("# Global spherical IVF: baseline and dimension-split rerun\n")
print("8,841,823 normalized documents, 3,490 evaluation queries, global K=1024. All vectors and the exhaustive reference are unchanged. The spherical model uses the same frozen 131,072-document sample, 12 Lloyd iterations and normalized centroid updates; initialization is from the first 1,024 sample rows. All new independent worker-local models are Euclidean K=256. Baselines use exact full-vector scores on selected global lists. The reported traffic is modeled application bytes and scan loads, not measured distributed latency.\n")
print("## Global IVF quality and scan costs\n")
print("| Probes | Old overlap % | New overlap % | Old recall % | New recall % | Old mean rows | New mean rows |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for p in (4,16,64,128):
    a,z=old["direct",1,p],b["direct",1,p]
    print(f"| {p} | {100*a['overlap']:.2f} | {100*z['overlap']:.2f} | {100*a['recall']:.2f} | {100*z['recall']:.2f} | {a['rows_per_query']:,.0f} | {z['rows_per_query']:,.0f} |")
print(f"\nExhaustive direct recall: {100*b['exhaustive_direct',1,0]['recall']:.2f}%.\n")
print("## Spherical distributed IVF placement, eight workers\n")
print("| Probes | Placement | Recall % | Mean fanout | Mean busiest rows | Mean bytes |")
print("|---:|---|---:|---:|---:|---:|")
for p in (4,16,64,128):
    for m in ("contiguous","roundrobin","lpt","striped"):
        r=b[m,8,p]
        print(f"| {p} | {m} | {100*r['recall']:.2f} | {r['mean_fanout']:.3f} | {r['mean_busiest']:,.0f} | {r['modeled_bytes']:,.0f} |")
r=b["exhaustive_doc_split",8,0]
print(f"| 0 | exhaustive doc split | {100*r['recall']:.2f} | 8 | {r['mean_busiest']:,} | {r['modeled_bytes']:,} |")
for layout in ("contiguous","rotation"):
    print(f"\n## New spherical IVF, {layout}\n")
    print("| L | Method | Coverage % | Overlap % | Recall % |")
    print("|---:|---|---:|---:|---:|")
    for l in (10,25,50,100,122,200,500,1000):
        selected=[
            ("dot cutoff",s[layout,"dot","prediction","cutoff",l]),
            ("dot centroid",s[layout,"dot","prediction","local_centroid",l]),
            ("dot common censored",s[layout,"dot","prediction","common_censored",l]),
            ("dot oracle",s[layout,"dot","oracle","oracle",l]),
            ("Euclidean cutoff",s[layout,"euclidean","distance","cutoff",l]),
            ("Euclidean expected distance",s[layout,"euclidean","distance","expected_distance",l]),
            ("Euclidean common midpoint",s[layout,"euclidean","prediction","common_midpoint",l]),
            ("Euclidean oracle",s[layout,"euclidean","distance","oracle",l]),
            ("Cosine selection + dot bound",c[layout,"cosine_cutoff_bound",l]),
            ("Cosine selection + expected midpoint",c[layout,"expected_midpoint",l]),
            ("Cosine selection + oracle",c[layout,"oracle",l])]
        for label,r in selected:
            print(f"| {l} | {label} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} |")
print("\n## Euclidean dimension split probe and scan-budget sweep, rotation\n")
print("| Probes | Row budget equivalent probes | L | Coverage % | Overlap % | Recall % | Bytes |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for r in probe:
    if r["layout"]=="rotation" and r["limit"] in (10,25,50,100,200,500,1000):
        print(f"| {r['probes']} | {r['budget_probes']} | {r['limit']} | {100*r['coverage']:.2f} | {100*r['overlap']:.2f} | {100*r['recall']:.2f} | {r['modeled_bytes']:,} |")

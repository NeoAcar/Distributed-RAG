# Compact uint32 document ID traffic

The query, routing, and reply headers are unchanged. Each candidate has a four-byte ID and four-byte FP32 score. The previously measured retrieval metrics are unchanged by lossless serialization. The traffic is modeled.

| Method | Probes | uint64 bytes/query | uint32 bytes/query | Reduction |
|---|---:|---:|---:|---:|
| contiguous | 64 | 13,918.5 | 13,598.6 | 2.30% |
| roundrobin | 64 | 13,918.0 | 13,598.1 | 2.30% |
| lpt | 64 | 13,918.5 | 13,598.6 | 2.30% |
| striped | 64 | 15,712.0 | 15,392.0 | 2.04% |
| exhaustive_doc_split | 0 | 13,664.0 | 13,344.0 | 2.34% |

| Dimension split L | uint64 bytes/query | uint32 bytes/query | Coverage % | Overlap % | Recall % |
|---:|---:|---:|---:|---:|---:|
| 10 | 4,960 | 4,640 | 88.55 | 71.68 | 51.02 |
| 25 | 6,400 | 5,600 | 93.49 | 78.85 | 52.41 |
| 50 | 8,800 | 7,200 | 94.99 | 82.75 | 53.03 |
| 100 | 13,600 | 10,400 | 95.70 | 86.02 | 53.23 |
| 150 | 18,400 | 13,600 | 95.88 | 87.53 | 53.65 |
| 200 | 23,200 | 16,800 | 95.97 | 88.55 | 53.78 |
| 500 | 52,000 | 36,000 | 96.12 | 91.12 | 53.95 |
| 1000 | 100,000 | 68,000 | 96.13 | 92.61 | 54.09 |

The 71.74 MB centroid/prediction metadata estimate uses one byte per local cluster ID for K=256. Larger K=1024 uses two bytes. No corpus vector, score, routing list ID or exact-reference digest format was changed.

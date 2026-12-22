# Known worker-0 failure and exact query rewrite

All 3,490 queries, 64 spherical global probes; 150 candidates per active worker. The q-f methods know worker 0 is unavailable before distributing queries. Seven survivors receive q_i - q_f and the parity worker receives q_f. Dot contributions sum to the original full dot product. Corrected Euclidean contributions also include survivor squared norms and the missing slice squared norm at the parity shard, so their sum preserves the full Euclidean ranking up to a query-only constant. The oracle scores only the received union.

## contiguous

| Method | Coverage % | Overlap % | Recall % | Oracle recall % |
|---|---:|---:|---:|---:|
| cutoff_ignore | 95.62 | 80.50 | 53.02 | — |
| common_ignore | 95.62 | 83.08 | 53.59 | — |
| parity_union | 95.70 | 82.21 | 53.51 | — |
| qf_dot_cutoff | 80.36 | 23.54 | 25.41 | 51.20 |
| qf_euclidean_cutoff | 84.28 | 28.69 | 29.68 | 51.75 |
## rotation

| Method | Coverage % | Overlap % | Recall % | Oracle recall % |
|---|---:|---:|---:|---:|
| cutoff_ignore | 95.76 | 81.31 | 52.57 | — |
| common_ignore | 95.76 | 83.54 | 53.09 | — |
| parity_union | 95.83 | 82.62 | 53.39 | — |
| qf_dot_cutoff | 80.37 | 23.46 | 26.26 | 50.89 |
| qf_euclidean_cutoff | 83.55 | 27.40 | 28.68 | 51.73 |

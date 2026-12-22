//! Shared IVF, one FP32 message per worker. Block streaming is local simulation.
use super::input::Input;
use crate::{
    full::D,
    index::{insert, Hit, K},
};
use anyhow::{ensure, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{cmp::Ordering, collections::BTreeMap, fs, path::Path};

pub(super) mod balance;
pub(super) mod cosine_selection;
pub(super) mod estimates;
pub(super) mod fault_rewrite;
pub(super) mod local_kmeans;
pub(super) mod parity;
pub(super) mod probes;
pub(super) mod replies;
pub(super) mod tcp;
use balance::Transform;
const LIMITS: [usize; 8] = [10, 25, 50, 100, 122, 200, 500, 1000];
const MAX: usize = 1000;

// For independent document pairs, the expected sum of squared partial
// scores is the sum of squared second moments within each worker.
fn balanced(data: &Path, p: usize) -> Result<Vec<usize>> {
    let mut c = moments(&sample(data)?);
    for v in &mut c {
        *v *= *v;
    }
    Ok(partition(&c, p))
}
fn sample(data: &Path) -> Result<Vec<f32>> {
    let raw = fs::read(data.join("fit.f32"))?;
    let fit: Value = serde_json::from_slice(&fs::read("results/full-cloud/fit-8.json")?)?;
    ensure!(
        raw.len() == 131072 * D * 4
            && fit["sample_sha256"] == format!("{:x}", Sha256::digest(&raw)),
        "Unexpected fit sample"
    );
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&x| f32::from_le_bytes(x))
        .collect())
}
fn moments(x: &[f32]) -> Vec<f64> {
    let docs = x.as_chunks::<D>().0;
    let mut cost = vec![0f64; D * D];
    cost.par_chunks_mut(D * 16)
        .enumerate()
        .for_each(|(block, rows)| {
            for doc in docs {
                for (k, row) in rows.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                    let x = doc[block * 16 + k] as f64;
                    for (v, &y) in row.iter_mut().zip(doc) {
                        *v += x * y as f64;
                    }
                }
            }
        });
    cost
}

fn partition(cost: &[f64], p: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..D).collect();
    order.sort_by(|&i, &j| cost[j * D + j].total_cmp(&cost[i * D + i]));
    let mut groups = vec![Vec::new(); p];
    let weight = |i: usize, g: &[usize]| {
        g.iter()
            .filter(|&&j| j != i)
            .map(|&j| cost[i * D + j])
            .sum::<f64>()
    };
    for i in order {
        let g = groups
            .iter_mut()
            .filter(|g| g.len() < D / p)
            .min_by(|a, b| weight(i, a).total_cmp(&weight(i, b)))
            .unwrap();
        g.push(i);
    }
    loop {
        let mut changed = false;
        for a in 0..p {
            for b in a + 1..p {
                for i in 0..D / p {
                    for j in 0..D / p {
                        let (x, y) = (groups[a][i], groups[b][j]);
                        let before = weight(x, &groups[a]) + weight(y, &groups[b]);
                        let after =
                            weight(y, &groups[a]) + weight(x, &groups[b]) - 2. * cost[x * D + y];
                        if after + 1e-9 < before {
                            groups[a][i] = y;
                            groups[b][j] = x;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    groups.concat()
}

fn compare(a: &Hit, b: &Hit) -> Ordering {
    b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id))
}

#[derive(Default)]
struct Local(Vec<Hit>);
impl Local {
    fn push(&mut self, h: Hit) {
        self.push_limit(h, MAX);
    }
    fn push_limit(&mut self, h: Hit, limit: usize) {
        if self.0.len() >= limit && compare(&h, &self.0[limit - 1]) != Ordering::Less {
            return;
        }
        self.0.push(h);
        if self.0.len() == limit {
            self.0.select_nth_unstable_by(limit - 1, compare);
        }
        if self.0.len() == 2 * limit {
            self.0.select_nth_unstable_by(limit - 1, compare);
            self.0.truncate(limit);
        }
    }
    fn finish(&mut self) {
        self.finish_limit(MAX);
    }
    fn finish_limit(&mut self, limit: usize) {
        self.0.sort_unstable_by(compare);
        self.0.truncate(limit);
    }
}

// Subtract the common sum of all cutoffs. Only returned scores are visible.
fn merge(workers: &[Local], limit: usize) -> (Vec<Hit>, BTreeMap<i64, f32>) {
    let mut scores = BTreeMap::new();
    for worker in workers {
        let sent = &worker.0[..limit.min(worker.0.len())];
        let cutoff = sent.last().unwrap().score;
        for h in sent {
            *scores.entry(h.id).or_default() += h.score - cutoff;
        }
    }
    let mut hits = vec![];
    for (&id, &score) in &scores {
        insert(&mut hits, Hit { id, score });
    }
    (hits, scores)
}

// Vectorize across documents, retaining index::dot's FP32 reduction order.
const TILE: usize = 16;
struct Tile(Box<[[f32; TILE]]>);
impl Tile {
    fn new(matrix: &[[f32; D]], ids: &[usize]) -> Self {
        let mut x = vec![[0.; TILE]; D];
        for (i, &r) in ids.iter().enumerate() {
            for (col, &v) in x.iter_mut().zip(&matrix[r]) {
                col[i] = v;
            }
        }
        Self(x.into_boxed_slice())
    }
    #[inline]
    fn scores(&self, offset: usize, q: &[f32]) -> [f32; TILE] {
        debug_assert!(q.len().is_multiple_of(16));
        let mut out = [0.; TILE];
        let rows = &self.0[offset..offset + q.len()];
        for k in 0..16 {
            let mut lane = [0.; TILE];
            for j in (k..q.len()).step_by(16) {
                for (s, x) in lane.iter_mut().zip(&rows[j]) {
                    *s += x * q[j];
                }
            }
            for (s, x) in out.iter_mut().zip(lane) {
                *s += x;
            }
        }
        out
    }
}

struct Scan {
    reference: Vec<Hit>,
    workers: Vec<Vec<Local>>,
    vectors: Vec<Vec<f32>>,
}

pub(super) fn run(data: &Path, input: &Input, p: usize, mode: &str) -> Result<()> {
    let d = D / p;
    let layouts = if mode != "single" {
        balance::layouts(data, input, p)?
    } else {
        vec![
            Transform::permutation("contiguous", (0..D).collect()),
            Transform::permutation("document", balanced(data, p)?),
        ]
    };
    let layouts: Vec<_> = layouts
        .into_iter()
        .filter(|t| {
            !matches!(mode, "missing" | "oracle") || matches!(t.name, "contiguous" | "rotation")
        })
        .collect();
    let depth = input.queries[0].exact.len();
    let mut truth = vec![vec![[0f32; D]; depth]; input.queries.len()];
    let mut scans: Vec<_> = input
        .queries
        .iter()
        .map(|q| Scan {
            reference: vec![],
            workers: layouts
                .iter()
                .map(|_| (0..p).map(|_| Local::default()).collect())
                .collect(),
            vectors: layouts
                .iter()
                .map(|t| t.apply(&q.vector).to_vec())
                .collect(),
        })
        .collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!("Block {} of 270", start / crate::full::BLOCK + 1);
        }
        for (docs, q) in truth.iter_mut().zip(&input.queries) {
            for (doc, &id) in docs.iter_mut().zip(&q.exact) {
                let id = id as usize;
                if (start..start + labels.len()).contains(&id) {
                    *doc = rows.as_chunks::<D>().0[id - start];
                }
            }
        }
        if mode == "pairs" {
            return;
        }
        let mut lists = vec![vec![]; input.counts.len()];
        for (r, &j) in labels.iter().enumerate() {
            lists[j].push(r);
        }
        let mut transformed = vec![[0f32; D]; labels.len()];
        for (l, t) in layouts.iter().enumerate() {
            let matrix = if l == 0 {
                rows.as_chunks::<D>().0
            } else {
                transformed
                    .par_iter_mut()
                    .zip(rows.par_chunks(D))
                    .for_each(|(out, row)| *out = t.apply(row));
                &transformed
            };
            let tiles: Vec<Vec<_>> = lists
                .iter()
                .map(|ids| {
                    ids.chunks(TILE)
                        .map(|chunk| Tile::new(matrix, chunk))
                        .collect()
                })
                .collect();
            scans
                .par_iter_mut()
                .zip(&input.queries)
                .for_each(|(scan, q)| {
                    let workers = &mut scan.workers[l];
                    for &j in &q.lists {
                        for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            if l == 0 {
                                let scores = tile.scores(0, &q.vector);
                                for (&r, score) in chunk.iter().zip(scores) {
                                    insert(
                                        &mut scan.reference,
                                        Hit {
                                            id: (start + r) as i64,
                                            score,
                                        },
                                    );
                                }
                            }
                            for (w, (worker, v)) in workers
                                .iter_mut()
                                .zip(scan.vectors[l].chunks_exact(d))
                                .enumerate()
                            {
                                let scores = tile.scores(w * d, v);
                                for (&r, score) in chunk.iter().zip(scores) {
                                    worker.push(Hit {
                                        id: (start + r) as i64,
                                        score,
                                    });
                                }
                            }
                        }
                    }
                });
        }
    })?;
    if mode == "pairs" {
        for t in &layouts {
            let mut depths = vec![K];
            if depth > K {
                depths.push(depth);
            }
            for &neighbors in &depths {
                println!(
                    "{}",
                    json!({"layout":t.name,"workers":p,"queries":input.queries.len(),"neighbors":neighbors,
                "balance":balance::evaluate(t,input,&truth,p,neighbors)?})
                );
            }
        }
        return Ok(());
    }
    if mode == "missing" {
        return report_missing(input, p, &layouts, &mut scans);
    }
    if mode == "oracle" {
        return report_oracle(data, input, p, &layouts, &mut scans);
    }
    report(input, p, &layouts, &mut scans, &truth)
}

// Oracle changes only the ranking of the already returned candidate union.
struct OracleCandidate {
    id: i64,
    first_rank: [u16; 2],
    score: f32,
}
struct OracleQuery {
    candidates: Vec<OracleCandidate>,
    cursor: usize,
}
fn report_oracle(
    data: &Path,
    input: &Input,
    p: usize,
    layouts: &[Transform],
    scans: &mut [Scan],
) -> Result<()> {
    ensure!(layouts.len() == 2, "Expected two layouts");
    let mut oracle: Vec<_> = scans
        .par_iter_mut()
        .map(|s| {
            let mut ids = BTreeMap::<i64, [u16; 2]>::new();
            for (l, workers) in s.workers.iter_mut().enumerate() {
                for w in workers {
                    w.finish();
                    for (i, h) in w.0.iter().enumerate() {
                        let ranks = ids.entry(h.id).or_insert([u16::MAX; 2]);
                        ranks[l] = ranks[l].min((i + 1) as u16);
                    }
                }
            }
            OracleQuery {
                candidates: ids
                    .into_iter()
                    .map(|(id, first_rank)| OracleCandidate {
                        id,
                        first_rank,
                        score: 0.,
                    })
                    .collect(),
                cursor: 0,
            }
        })
        .collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!(
                "Oracle full scores block {}",
                start / crate::full::BLOCK + 1
            );
        }
        oracle
            .par_iter_mut()
            .zip(&input.queries)
            .for_each(|(o, q)| {
                let end = o.cursor
                    + o.candidates[o.cursor..]
                        .partition_point(|c| (c.id as usize) < start + labels.len());
                for c in &mut o.candidates[o.cursor..end] {
                    c.score = crate::index::dot(
                        &q.vector,
                        &rows.as_chunks::<D>().0[c.id as usize - start],
                    );
                }
                o.cursor = end;
            });
    })?;
    ensure!(
        oracle.iter().all(|o| o.cursor == o.candidates.len()),
        "Missing oracle scores"
    );
    let ivf_recall = scans
        .iter()
        .zip(&input.queries)
        .map(|(s, q)| {
            s.reference
                .iter()
                .filter(|h| q.relevant.contains(&h.id))
                .count() as f64
                / q.relevant.len() as f64
        })
        .sum::<f64>()
        / scans.len() as f64;
    for (l, t) in layouts.iter().enumerate() {
        for limit in LIMITS {
            let rows: Vec<_> = oracle
                .par_iter()
                .zip(scans.par_iter().zip(&input.queries))
                .map(|(o, (s, q))| {
                    let mut exact = Vec::new();
                    let mut covered = 0;
                    let mut unique = 0;
                    for c in &o.candidates {
                        if c.first_rank[l] as usize <= limit {
                            insert(
                                &mut exact,
                                Hit {
                                    id: c.id,
                                    score: c.score,
                                },
                            );
                            covered += usize::from(q.exact[..K].contains(&c.id));
                            unique += 1;
                        }
                    }
                    let (cutoff, _) = merge(&s.workers[l], limit);
                    let eval = |h: &[Hit]| Quality {
                        coverage: covered as f64 / K as f64,
                        overlap: h.iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64
                            / K as f64,
                        recall: h.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                            / q.relevant.len() as f64,
                        agreement: h
                            .iter()
                            .filter(|h| s.reference.iter().any(|r| r.id == h.id))
                            .count() as f64
                            / K as f64,
                        unique: unique as f64,
                        ..Default::default()
                    };
                    (
                        eval(&exact),
                        eval(&cutoff),
                        usize::from(exact[0].id == q.exact[0]),
                    )
                })
                .collect();
            let new: Vec<_> = rows.iter().map(|r| r.0).collect();
            let base: Vec<_> = rows.iter().map(|r| r.1).collect();
            let avg = |v: &[Quality], f: fn(&Quality) -> f64| {
                v.iter().map(f).sum::<f64>() / v.len() as f64
            };
            println!(
                "{}",
                json!({"layout":t.name,"workers":p,"probes":input.queries[0].lists.len(),"queries":rows.len(),"limit":limit,
            "coverage":avg(&new,|r|r.coverage),"oracle_overlap":avg(&new,|r|r.overlap),"oracle_recall":avg(&new,|r|r.recall),
            "oracle_top1":rows.iter().map(|r|r.2).sum::<usize>() as f64/rows.len() as f64,
            "oracle_agreement_with_ivf":avg(&new,|r|r.agreement),"cutoff_overlap":avg(&base,|r|r.overlap),"cutoff_recall":avg(&base,|r|r.recall),
            "ivf_recall":ivf_recall,"unique":avg(&new,|r|r.unique),"vs_cutoff":{"overlap":paired(&new,&base,|r|r.overlap),"recall":paired(&new,&base,|r|r.recall)}})
            );
        }
    }
    Ok(())
}

// Count exact-neighbor appearances in the same worker prefixes used for merging.
fn missing_parts(workers: &[Local], limit: usize, id: i64) -> usize {
    workers
        .iter()
        .filter(|w| !w.0[..limit.min(w.0.len())].iter().any(|h| h.id == id))
        .count()
}

fn report_missing(
    input: &Input,
    p: usize,
    layouts: &[Transform],
    scans: &mut [Scan],
) -> Result<()> {
    for (l, t) in layouts.iter().enumerate() {
        for scan in scans.iter_mut() {
            for w in &mut scan.workers[l] {
                w.finish();
            }
        }
        for limit in LIMITS {
            for depth in [1, K] {
                let mut hist = vec![0usize; p + 1];
                let mut routed_hist = vec![0usize; p + 1];
                let mut complete_queries = 0;
                let mut union_complete_queries = 0;
                for (s, q) in scans.iter().zip(&input.queries) {
                    let mut complete = true;
                    let mut all_in_union = true;
                    for &id in &q.exact[..depth] {
                        let missing = missing_parts(&s.workers[l], limit, id);
                        hist[missing] += 1;
                        let routed = q
                            .lists
                            .binary_search(&input.assignments[id as usize])
                            .is_ok();
                        if routed {
                            routed_hist[missing] += 1;
                        } else {
                            ensure!(missing == p, "Unrouted candidate");
                        }
                        complete &= missing == 0;
                        all_in_union &= missing < p;
                    }
                    complete_queries += usize::from(complete);
                    union_complete_queries += usize::from(all_in_union);
                }
                ensure!(
                    hist.iter().sum::<usize>() == input.queries.len() * depth,
                    "Invalid counts"
                );
                println!(
                    "{}",
                    json!({"layout":t.name,"workers":p,"probes":input.queries[0].lists.len(),"queries":input.queries.len(),"limit":limit,"depth":depth,"missing_counts":hist,"routed_missing_counts":routed_hist,"all_parts_all_neighbors_queries":complete_queries,"all_neighbors_in_union_queries":union_complete_queries})
                );
            }
        }
    }
    Ok(())
}

#[derive(Default, Clone, Copy)]
struct Quality {
    coverage: f64,
    overlap: f64,
    recall: f64,
    agreement: f64,
    unique: f64,
    bytes: f64,
}

fn paired(rows: &[Quality], base: &[Quality], metric: fn(&Quality) -> f64) -> Value {
    let n = rows.len() as f64;
    let ds: Vec<_> = rows
        .iter()
        .zip(base)
        .map(|(r, b)| metric(r) - metric(b))
        .collect();
    let mean = ds.iter().sum::<f64>() / n;
    let se = (n > 1.)
        .then(|| (ds.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt());
    json!({"delta":mean,"paired_se":se,"wins":ds.iter().filter(|&&d|d>0.).count(),"losses":ds.iter().filter(|&&d|d<0.).count()})
}

fn report(
    input: &Input,
    p: usize,
    layouts: &[Transform],
    scans: &mut [Scan],
    truth: &[Vec<[f32; D]>],
) -> Result<()> {
    let mut digest = Sha256::new();
    let mut ivf = 0;
    for (scan, q) in scans.iter().zip(&input.queries) {
        ensure!(scan.reference.len() == K, "Too few candidates");
        for h in &scan.reference {
            digest.update(h.id.to_le_bytes());
            ivf += usize::from(q.exact[..K].contains(&h.id));
        }
    }
    scans.par_iter_mut().for_each(|s| {
        for w in s.workers.iter_mut().flatten() {
            w.finish();
        }
    });
    let hash = format!("{:x}", digest.finalize());
    let n = scans.len() as f64;
    let mut bases = Vec::new();
    for (l, t) in layouts.iter().enumerate() {
        let metrics = balance::evaluate(t, input, truth, p, K)?;
        for (idx, limit) in LIMITS.into_iter().enumerate() {
            let rows: Vec<_> = scans
                .par_iter()
                .zip(&input.queries)
                .map(|(scan, q)| {
                    let workers = &scan.workers[l];
                    let (hits, union) = merge(workers, limit);
                    let top = &q.exact[..K];
                    Quality {
                        coverage: top.iter().filter(|id| union.contains_key(id)).count() as f64
                            / K as f64,
                        overlap: hits.iter().filter(|h| top.contains(&h.id)).count() as f64
                            / K as f64,
                        recall: hits.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                            / q.relevant.len() as f64,
                        agreement: hits
                            .iter()
                            .filter(|h| scan.reference.iter().any(|r| r.id == h.id))
                            .count() as f64
                            / K as f64,
                        unique: union.len() as f64,
                        bytes: (D * 4
                            + p * (52
                                + 4 * q.lists.len()
                                + crate::wire::HIT_BYTES * limit.min(workers[0].0.len())))
                            as f64,
                    }
                })
                .collect();
            if l == 0 {
                ensure!(t.name == "contiguous", "Expected untouched control");
                bases.push(rows.clone());
            }
            let base = &bases[idx];
            let avg = |f: fn(&Quality) -> f64| rows.iter().map(f).sum::<f64>() / n;
            println!(
                "{}",
                json!({"balance":metrics,"workers":p,"probes":input.queries[0].lists.len(),"queries":scans.len(),"layout":t.name,"limit":limit,
                    "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),
                    "ivf_overlap":ivf as f64/(n*K as f64),"agreement_with_ivf":avg(|r|r.agreement),
                    "unique":avg(|r|r.unique),"id_bytes":crate::wire::ID_BYTES,"modeled_bytes":avg(|r|r.bytes),"ivf_digest":hash,
                    "vs_contiguous":{"coverage":paired(&rows,base,|r|r.coverage),"overlap":paired(&rows,base,|r|r.overlap),"recall":paired(&rows,base,|r|r.recall)}
                })
            );
        }
    }
    Ok(())
}

// Rescore the exhaustive top-100 when it contains enough routed documents.
// For any query with fewer than ten routed neighbors, scan all selected lists.
// The resulting ordered ID digest must match the earlier full IVF scan.
pub(super) fn ivf_reference(data: &Path, input: &Input) -> Result<()> {
    let candidates: Vec<Vec<i64>> = input
        .queries
        .iter()
        .map(|q| {
            q.exact
                .iter()
                .copied()
                .filter(|&id| {
                    q.lists
                        .binary_search(&input.assignments[id as usize])
                        .is_ok()
                })
                .collect()
        })
        .collect();
    let fallback = candidates.iter().filter(|c| c.len() < K).count();
    let mut hits = vec![Vec::<Hit>::new(); input.queries.len()];
    input.visit(data, |start, rows, labels| {
        hits.par_iter_mut()
            .zip(input.queries.par_iter().zip(&candidates))
            .for_each(|(out, (q, c))| {
                if c.len() < K {
                    for (r, &j) in labels.iter().enumerate() {
                        if q.lists.binary_search(&j).is_ok() {
                            insert(
                                out,
                                Hit {
                                    id: (start + r) as i64,
                                    score: crate::index::dot(
                                        &q.vector,
                                        &rows.as_chunks::<D>().0[r],
                                    ),
                                },
                            );
                        }
                    }
                } else {
                    for &id in c {
                        let r = id as usize;
                        if (start..start + labels.len()).contains(&r) {
                            insert(
                                out,
                                Hit {
                                    id,
                                    score: crate::index::dot(
                                        &q.vector,
                                        &rows.as_chunks::<D>().0[r - start],
                                    ),
                                },
                            );
                        }
                    }
                }
            });
    })?;
    let mut digest = Sha256::new();
    let mut overlap = 0;
    let mut recall = 0.;
    for (h, q) in hits.iter().zip(&input.queries) {
        ensure!(h.len() == K, "Too few IVF hits");
        for x in h {
            digest.update(x.id.to_le_bytes());
            overlap += usize::from(q.exact[..K].contains(&x.id));
        }
        recall += h.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
            / q.relevant.len() as f64;
    }
    let hash = format!("{:x}", digest.finalize());
    let old: Value = serde_json::from_str(
        fs::read_to_string("results/dim-study/retrieval-all.jsonl")?
            .lines()
            .next()
            .unwrap(),
    )?;
    ensure!(
        old["ivf_digest"] == hash,
        "IVF reference ordered ID digest differs from full scan: {hash}"
    );
    let n = input.queries.len();
    println!(
        "{}",
        json!({"queries":n,"workers":8,"probes":64,"overlap":overlap as f64/(n*K) as f64,"recall":recall/n as f64,"ivf_digest":hash,"fallback_queries":fallback})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_parts_respects_each_worker_prefix() {
        let hits = |ids: &[i64]| {
            Local(
                ids.iter()
                    .enumerate()
                    .map(|(i, &id)| Hit {
                        id,
                        score: 10. - i as f32,
                    })
                    .collect(),
            )
        };
        let workers = [hits(&[1, 2]), hits(&[2, 1]), hits(&[3, 4])];
        assert_eq!(missing_parts(&workers, 1, 1), 2);
        assert_eq!(missing_parts(&workers, 2, 1), 1);
        assert_eq!(missing_parts(&workers, 2, 99), 3);
    }

    #[test]
    fn tiled_scores_match_original_kernel_even_for_partial_tiles() {
        let data: Vec<[f32; D]> = (0..TILE)
            .map(|r| std::array::from_fn(|i| ((r * D + i) as f32).sin()))
            .collect();
        let q = &data[1];
        for n in [1, 7, TILE] {
            let ids: Vec<_> = (0..n).rev().collect();
            let tile = Tile::new(&data, &ids);
            for p in [1, 2, 4, 8] {
                for (w, part) in q.chunks_exact(D / p).enumerate() {
                    let start = w * D / p;
                    let scores = tile.scores(start, part);
                    for (i, &r) in ids.iter().enumerate() {
                        assert_eq!(
                            scores[i],
                            crate::index::dot(&data[r][start..start + part.len()], part)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pruned_local_prefixes_match_full_sort() {
        let mut worker = Local::default();
        let mut all = Vec::new();
        for id in 0..20_000 {
            let h = Hit {
                id,
                score: ((id * 37) % 1531) as f32 - 700.,
            };
            worker.push(h);
            all.push(h);
        }
        all.sort_by(compare);
        worker.finish();
        for limit in LIMITS {
            assert_eq!(worker.0[..limit], all[..limit]);
        }
    }

    #[test]
    fn paired_changes_count_query_wins_and_losses() {
        let rows = |values: [f64; 3]| {
            values.map(|recall| Quality {
                recall,
                ..Quality::default()
            })
        };
        let result = paired(&rows([1., 0., 0.5]), &rows([0., 0.5, 0.5]), |x| x.recall);
        assert_eq!(result["delta"], 1. / 6.);
        assert_eq!(result["wins"], 1);
        assert_eq!(result["losses"], 1);
    }

    #[test]
    fn missing_scores_use_each_workers_own_cutoff() {
        let replies = [
            Local(vec![
                Hit { id: 1, score: 4. },
                Hit { id: 2, score: 2. },
                Hit { id: 4, score: 1. },
            ]),
            Local(vec![
                Hit { id: 2, score: -1. },
                Hit { id: 3, score: -4. },
                Hit { id: 4, score: -5. },
            ]),
        ];
        let (hits, scores) = merge(&replies, 2);
        assert_eq!(hits[0].id, 2);
        assert_eq!(scores, BTreeMap::from([(1, 2.), (2, 3.), (3, 0.)]));
    }

    #[test]
    fn streaming_top_preserves_tie_order() {
        let mut worker = Local::default();
        for id in (0..5001).rev() {
            worker.push(Hit { id, score: 1. });
        }
        worker.finish();
        assert_eq!(worker.0.len(), MAX);
        assert!(worker.0.iter().enumerate().all(|(i, h)| h.id == i as i64));
    }

    #[test]
    fn partition_separates_correlated_pairs() {
        let mut cost = vec![0.; D * D];
        for i in 0..D {
            cost[i * D + i] = 1.;
            cost[i * D + (i ^ 1)] = 1.;
        }
        let mut order = partition(&cost, 2);
        for g in order.as_chunks::<{ D / 2 }>().0 {
            assert!(g.iter().all(|&i| !g.contains(&(i ^ 1))));
        }
        order.sort_unstable();
        assert_eq!(order, (0..D).collect::<Vec<_>>());
    }
}

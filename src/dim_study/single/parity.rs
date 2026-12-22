//! Healthy parity retrieval via query mean subtraction and one-round cutoff merge.
use super::*;
use crate::index::dot;
const P: usize = 8;
const W: usize = D / P;
const Q: usize = P + 1;
const DEPTHS: [usize; 6] = [10, 25, 50, 100, 126, 150];
const CAP: usize = 150;

struct State {
    query: [f32; D],
    shifted: [f32; D],
    mean: [f32; W],
    norm: [f32; P],
    shifted_norm: [f32; P],
    regular: [Local; P],
    parity: [Local; Q],
}
fn query_parts(q: [f32; D]) -> State {
    let mean =
        std::array::from_fn(|i| q.as_chunks::<W>().0.iter().map(|p| p[i]).sum::<f32>() / P as f32);
    let shifted = std::array::from_fn(|i| q[i] - mean[i % W]);
    let norm = std::array::from_fn(|w| {
        let v = &q.as_chunks::<W>().0[w];
        dot(v, v)
    });
    let shifted_norm = std::array::from_fn(|w| {
        let v = &shifted.as_chunks::<W>().0[w];
        dot(v, v)
    });
    State {
        query: q,
        shifted,
        mean,
        norm,
        shifted_norm,
        regular: Default::default(),
        parity: Default::default(),
    }
}
pub(super) fn parity_tile(matrix: &[[f32; D]], ids: &[usize]) -> Tile {
    let mut x = vec![[0.; TILE]; W];
    for (i, &r) in ids.iter().enumerate() {
        for part in matrix[r].as_chunks::<W>().0 {
            for (col, &value) in x.iter_mut().zip(part) {
                col[i] += value;
            }
        }
    }
    Tile(x.into_boxed_slice())
}

struct Oracle {
    scores: Vec<(i64, f32)>,
    cursor: usize,
}
#[derive(Default, Clone, Copy)]
struct Evidence {
    mask: u16,
    excess: [f32; Q],
}
#[derive(Default, Clone, Copy)]
struct Metrics {
    coverage: f64,
    overlap: f64,
    recall: f64,
    oracle_overlap: f64,
    oracle_recall: f64,
    unique: f64,
}
fn evaluate(
    workers: &[Local],
    limit: usize,
    q: &super::super::input::Query,
    oracle: &Oracle,
) -> Vec<Metrics> {
    let p = workers.len();
    let mut observed = BTreeMap::<i64, Evidence>::new();
    for (w, worker) in workers.iter().enumerate() {
        let cutoff = worker.0[limit - 1].score;
        for h in &worker.0[..limit] {
            let e = observed.entry(h.id).or_default();
            e.mask |= 1 << w;
            e.excess[w] = h.score - cutoff;
        }
    }
    // Scenario zero is healthy; scenarios 1..p drop precisely one worker.
    let mut top = vec![Vec::new(); p + 1];
    let mut truth = vec![Vec::new(); p + 1];
    let mut covered = vec![0usize; p + 1];
    let mut unique = vec![0usize; p + 1];
    for (id, e) in observed {
        let exact = oracle.scores[oracle.scores.binary_search_by_key(&id, |r| r.0).unwrap()].1;
        for f in 0..=p {
            let mask = if f == 0 { 0 } else { 1 << (f - 1) };
            if e.mask & !mask == 0 {
                continue;
            }
            let score = e.excess[..p]
                .iter()
                .enumerate()
                .filter(|(w, _)| f == 0 || *w != f - 1)
                .map(|(_, x)| x)
                .sum::<f32>();
            insert(&mut top[f], Hit { id, score });
            insert(&mut truth[f], Hit { id, score: exact });
            covered[f] += usize::from(q.exact[..K].contains(&id));
            unique[f] += 1;
        }
    }
    (0..=p)
        .map(|f| {
            let overlap = |h: &[Hit]| {
                h.iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64 / K as f64
            };
            let recall = |h: &[Hit]| {
                h.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                    / q.relevant.len() as f64
            };
            Metrics {
                coverage: covered[f] as f64 / K as f64,
                overlap: overlap(&top[f]),
                recall: recall(&top[f]),
                oracle_overlap: overlap(&truth[f]),
                oracle_recall: recall(&truth[f]),
                unique: unique[f] as f64,
            }
        })
        .collect()
}
pub(crate) fn run(data: &Path, input: &Input) -> Result<()> {
    let layouts: Vec<_> = balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
        .collect();
    for t in layouts {
        let mut states: Vec<_> = input
            .queries
            .iter()
            .map(|q| query_parts(t.apply(&q.vector)))
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!("{} parity block {}", t.name, start / crate::full::BLOCK + 1);
            }
            let transformed: Vec<_>;
            let matrix = if t.name == "contiguous" {
                rows.as_chunks::<D>().0
            } else {
                transformed = rows.par_chunks(D).map(|r| t.apply(r)).collect();
                &transformed
            };
            let norms: Vec<[f32; P]> = matrix
                .par_iter()
                .map(|r| {
                    std::array::from_fn(|w| {
                        let v = &r.as_chunks::<W>().0[w];
                        dot(v, v)
                    })
                })
                .collect();
            let mut lists = vec![vec![]; input.counts.len()];
            for (r, &j) in labels.iter().enumerate() {
                lists[j].push(r);
            }
            let tiles: Vec<Vec<_>> = lists
                .iter()
                .map(|ids| {
                    ids.chunks(TILE)
                        .map(|chunk| (Tile::new(matrix, chunk), parity_tile(matrix, chunk)))
                        .collect()
                })
                .collect();
            states
                .par_iter_mut()
                .zip(&input.queries)
                .for_each(|(s, q)| {
                    let qparts = s.query.as_chunks::<W>().0;
                    let shifted = s.shifted.as_chunks::<W>().0;
                    for &j in &q.lists {
                        for (chunk, (tile, parity)) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for w in 0..P {
                                let original = tile.scores(w * W, &qparts[w]);
                                let adjusted = tile.scores(w * W, &shifted[w]);
                                for ((&r, a), b) in chunk.iter().zip(original).zip(adjusted) {
                                    let id = (start + r) as i64;
                                    s.regular[w].push_limit(
                                        Hit {
                                            id,
                                            score: a - 0.5 * (s.norm[w] + norms[r][w]),
                                        },
                                        CAP,
                                    );
                                    s.parity[w].push_limit(
                                        Hit {
                                            id,
                                            score: b - 0.5 * (s.shifted_norm[w] + norms[r][w]),
                                        },
                                        CAP,
                                    );
                                }
                            }
                            for (&r, score) in chunk.iter().zip(parity.scores(0, &s.mean)) {
                                s.parity[P].push_limit(
                                    Hit {
                                        id: (start + r) as i64,
                                        score,
                                    },
                                    CAP,
                                );
                            }
                        }
                    }
                });
        })?;
        let mut oracle: Vec<_> = states
            .par_iter_mut()
            .map(|s| {
                let mut scores = Vec::new();
                for w in s.regular.iter_mut().chain(&mut s.parity) {
                    w.finish_limit(CAP);
                    scores.extend(w.0.iter().map(|h| (h.id, 0.)));
                }
                scores.sort_unstable_by_key(|r| r.0);
                scores.dedup_by_key(|r| r.0);
                Oracle { scores, cursor: 0 }
            })
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!(
                    "{} parity oracle block {}",
                    t.name,
                    start / crate::full::BLOCK + 1
                );
            }
            oracle
                .par_iter_mut()
                .zip(&input.queries)
                .for_each(|(o, q)| {
                    let end = o.cursor
                        + o.scores[o.cursor..]
                            .partition_point(|(id, _)| (*id as usize) < start + labels.len());
                    for (id, score) in &mut o.scores[o.cursor..end] {
                        let row = &rows.as_chunks::<D>().0[*id as usize - start];
                        *score =
                            dot(&q.vector, row) - 0.5 * (dot(&q.vector, &q.vector) + dot(row, row));
                    }
                    o.cursor = end;
                });
        })?;
        ensure!(
            oracle.iter().all(|o| o.cursor == o.scores.len()),
            "Incomplete oracle"
        );
        for (scheme, p) in [("euclidean", P), ("parity_mean", Q)] {
            for limit in DEPTHS {
                let rows: Vec<_> = states
                    .par_iter()
                    .zip(input.queries.par_iter().zip(&oracle))
                    .map(|(s, (q, o))| {
                        let w: &[Local] = if p == P { &s.regular } else { &s.parity };
                        evaluate(w, limit, q, o)
                    })
                    .collect();
                for f in 0..=p {
                    let n = rows.len() as f64;
                    let avg =
                        |v: fn(&Metrics) -> f64| rows.iter().map(|r| v(&r[f])).sum::<f64>() / n;
                    let active = p - usize::from(f > 0);
                    println!(
                        "{}",
                        json!({"layout":t.name,"scheme":scheme,"limit":limit,"workers":p,"active":active,"queries":rows.len(),"probes":64,
                        "failed":if f==0{"none".to_string()}else if f==Q{"parity".to_string()}else{format!("worker_{}",f-1)},
                        "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),
                        "oracle_overlap":avg(|r|r.oracle_overlap),"oracle_recall":avg(|r|r.oracle_recall),"unique":avg(|r|r.unique),
                        "modeled_bytes":active*(52+4*W+4*64+crate::wire::HIT_BYTES*limit)})
                    );
                }
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mean_split_preserves_full_euclidean_ranking_up_to_query_constant() {
        let q = std::array::from_fn(|i| (i % 23) as f32 / 100.);
        let d: [f32; D] = std::array::from_fn(|i| (i % 17) as f32 / 100.);
        let s = query_parts(q);
        let sum_d: [f32; W] =
            std::array::from_fn(|i| d.as_chunks::<W>().0.iter().map(|p| p[i]).sum());
        let coded = s
            .shifted
            .as_chunks::<W>()
            .0
            .iter()
            .zip(d.as_chunks::<W>().0)
            .map(|(q, d)| dot(q, d) - 0.5 * (dot(q, q) + dot(d, d)))
            .sum::<f32>()
            + dot(&s.mean, &sum_d);
        let original = dot(&q, &d) - 0.5 * (dot(&q, &q) + dot(&d, &d));
        let correction = 0.5 * (dot(&q, &q) - dot(&s.shifted, &s.shifted));
        assert!((coded - original - correction).abs() < 1e-5);
    }
}

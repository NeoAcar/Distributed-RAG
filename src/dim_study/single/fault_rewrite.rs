//! Fault-aware query rewrite with an already known missing primary shard.
use super::*;
use crate::index::dot;
const P: usize = 8;
const W: usize = D / P;
const FAILED: usize = 0;
const L: usize = 150;
struct State {
    qf: [f32; W],
    shifted: [[f32; W]; P],
    norms: [f32; P],
    dot: [Local; P],
    distance: [Local; P],
}
fn prepare(q: [f32; D]) -> State {
    let parts = q.as_chunks::<W>().0;
    let qf = parts[FAILED];
    let shifted = std::array::from_fn(|w| std::array::from_fn(|i| parts[w][i] - qf[i]));
    let norms = std::array::from_fn(|w| dot(&shifted[w], &shifted[w]));
    State {
        qf,
        shifted,
        norms,
        dot: Default::default(),
        distance: Default::default(),
    }
}
pub(crate) fn run(data: &Path, input: &Input) -> Result<()> {
    for t in balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
    {
        let mut states: Vec<_> = input
            .queries
            .iter()
            .map(|q| prepare(t.apply(&q.vector)))
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!("{} q-f block {}", t.name, start / crate::full::BLOCK + 1);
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
                        .map(|chunk| {
                            (
                                Tile::new(matrix, chunk),
                                super::parity::parity_tile(matrix, chunk),
                            )
                        })
                        .collect()
                })
                .collect();
            states
                .par_iter_mut()
                .zip(&input.queries)
                .for_each(|(s, q)| {
                    for &j in &q.lists {
                        for (chunk, (tile, parity)) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for w in 0..P {
                                if w == FAILED {
                                    continue;
                                }
                                let slot = w - 1;
                                for (&r, score) in
                                    chunk.iter().zip(tile.scores(w * W, &s.shifted[w]))
                                {
                                    let id = (start + r) as i64;
                                    s.dot[slot].push_limit(Hit { id, score }, L);
                                    s.distance[slot].push_limit(
                                        Hit {
                                            id,
                                            score: score - 0.5 * (s.norms[w] + norms[r][w]),
                                        },
                                        L,
                                    );
                                }
                            }
                            for (&r, score) in chunk.iter().zip(parity.scores(0, &s.qf)) {
                                let id = (start + r) as i64;
                                s.dot[P - 1].push_limit(Hit { id, score }, L);
                                s.distance[P - 1].push_limit(
                                    Hit {
                                        id,
                                        score: score - 0.5 * norms[r][FAILED],
                                    },
                                    L,
                                );
                            }
                        }
                    }
                });
        })?;
        let mut oracle: Vec<_> = states
            .par_iter_mut()
            .map(|s| {
                let mut ids = BTreeMap::<i64, [u16; 2]>::new();
                for (m, workers) in [&mut s.dot, &mut s.distance].into_iter().enumerate() {
                    for w in workers {
                        w.finish_limit(L);
                        for (i, h) in w.0.iter().enumerate() {
                            let rank = ids.entry(h.id).or_insert([u16::MAX; 2]);
                            rank[m] = rank[m].min((i + 1) as u16);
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
                    "{} q-f oracle block {}",
                    t.name,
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
                        c.score = dot(&q.vector, &rows.as_chunks::<D>().0[c.id as usize - start]);
                    }
                    o.cursor = end;
                });
        })?;
        ensure!(
            oracle.iter().all(|o| o.cursor == o.candidates.len()),
            "Incomplete oracle"
        );
        for (m, name) in ["qf_dot_cutoff", "qf_euclidean_cutoff"]
            .into_iter()
            .enumerate()
        {
            let rows: Vec<_> = states
                .par_iter()
                .zip(&input.queries)
                .zip(&oracle)
                .map(|((s, q), o)| {
                    let workers = if m == 0 { &s.dot } else { &s.distance };
                    let (h, union) = merge(workers, L);
                    let mut exact = Vec::new();
                    for c in &o.candidates {
                        if c.first_rank[m] as usize <= L {
                            insert(
                                &mut exact,
                                Hit {
                                    id: c.id,
                                    score: c.score,
                                },
                            );
                        }
                    }
                    let coverage = q.exact[..K]
                        .iter()
                        .filter(|id| union.contains_key(id))
                        .count() as f64
                        / K as f64;
                    let overlap = |h: &[Hit]| {
                        h.iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64 / K as f64
                    };
                    let recall = |h: &[Hit]| {
                        h.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                            / q.relevant.len() as f64
                    };
                    (
                        coverage,
                        overlap(&h),
                        recall(&h),
                        overlap(&exact),
                        recall(&exact),
                    )
                })
                .collect();
            let n = rows.len() as f64;
            println!(
                "{}",
                json!({"layout":t.name,"method":name,"failed":FAILED,"limit":L,"workers":P,"queries":rows.len(),"probes":64,
                "coverage":rows.iter().map(|r|r.0).sum::<f64>()/n,"overlap":rows.iter().map(|r|r.1).sum::<f64>()/n,"recall":rows.iter().map(|r|r.2).sum::<f64>()/n,
                "oracle_overlap":rows.iter().map(|r|r.3).sum::<f64>()/n,"oracle_recall":rows.iter().map(|r|r.4).sum::<f64>()/n,
                "modeled_bytes":P*(52+4*W+4*64+crate::wire::HIT_BYTES*L)})
            );
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrected_parity_distance_preserves_score_when_one_worker_is_missing() {
        let q = std::array::from_fn(|i| (i % 13) as f32 / 100.);
        let d: [f32; D] = std::array::from_fn(|i| (i % 17) as f32 / 100.);
        let s = prepare(q);
        let parts = d.as_chunks::<W>().0;
        let p: [f32; W] = std::array::from_fn(|i| parts.iter().map(|v| v[i]).sum());
        let mut coded = dot(&s.qf, &p) - 0.5 * dot(&parts[FAILED], &parts[FAILED]);
        for w in 0..P {
            if w != FAILED {
                coded +=
                    dot(&s.shifted[w], &parts[w]) - 0.5 * (s.norms[w] + dot(&parts[w], &parts[w]));
            }
        }
        let full = dot(&q, &d) - 0.5 * (dot(&q, &q) + dot(&d, &d));
        let constant = 0.5 * (dot(&q, &q) - s.norms.iter().sum::<f32>());
        assert!((coded - full - constant).abs() < 1e-5);
    }
}

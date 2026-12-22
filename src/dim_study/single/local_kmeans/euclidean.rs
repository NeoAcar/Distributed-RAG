//! Candidate selection by additive negative half squared Euclidean distances.
use super::*;
const METHODS: [&str; 9] = [
    "cutoff",
    "centroid_distance",
    "expected_distance",
    "document_norm_distance",
    "cluster_radius",
    "document_radius",
    "midpoint",
    "remaining_mean",
    "oracle",
];
struct Candidate {
    id: i64,
    rank: u16,
    score: f32,
}
struct Oracle {
    candidates: Vec<Candidate>,
    cursor: usize,
}
fn score(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b) - 0.5 * (dot(a, a) + dot(b, b))
}
fn build_oracle(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    squared: bool,
) -> Result<Vec<Oracle>> {
    let mut oracle: Vec<_> = states
        .par_iter_mut()
        .map(|s| {
            let mut ids = BTreeMap::<i64, u16>::new();
            for w in &mut s.workers {
                w.finish();
                for (i, h) in w.0.iter().enumerate() {
                    let rank = ids.entry(h.id).or_insert(u16::MAX);
                    *rank = (*rank).min((i + 1) as u16);
                }
            }
            Oracle {
                candidates: ids
                    .into_iter()
                    .map(|(id, rank)| Candidate {
                        id,
                        rank,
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
                "{} Euclidean oracle block {}",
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
                    let row = &rows.as_chunks::<D>().0[c.id as usize - start];
                    c.score = if squared {
                        score(&q.vector, row)
                    } else {
                        dot(&q.vector, row)
                    };
                }
                o.cursor = end;
            });
    })?;
    ensure!(
        oracle.iter().all(|o| o.cursor == o.candidates.len()),
        "Missing Euclidean oracle scores"
    );
    Ok(oracle)
}
pub(super) fn dot_oracle(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
) -> Result<()> {
    let oracle = build_oracle(data, input, t, states, false)?;
    for limit in LIMITS {
        let rows: Vec<_> = oracle
            .par_iter()
            .zip(&input.queries)
            .map(|(o, q)| {
                let mut exact = Vec::new();
                let mut count = 0;
                let mut coverage = 0;
                for c in &o.candidates {
                    if c.rank as usize <= limit {
                        insert(
                            &mut exact,
                            Hit {
                                id: c.id,
                                score: c.score,
                            },
                        );
                        count += 1;
                        coverage += usize::from(q.exact[..K].contains(&c.id));
                    }
                }
                let mut m = quality(&exact, q, coverage as f64 / K as f64);
                m.unique = count as f64;
                m
            })
            .collect();
        let avg = |f: fn(&Quality) -> f64| rows.iter().map(f).sum::<f64>() / rows.len() as f64;
        println!(
            "{}",
            json!({"layout":t.name,"scoring":"dot","stage":"oracle","method":"oracle","local_k":256,"limit":limit,"workers":P,"probes":64,"queries":rows.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"unique":avg(|r|r.unique)})
        );
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(super) fn report<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
    residuals: &[[f32; P]],
    radii: &[Vec<f32>],
    counts: &[Vec<usize>],
) -> Result<()> {
    let k = centers[0].len();
    let population_norms: Vec<Vec<f32>> = (0..P)
        .into_par_iter()
        .map(|w| {
            let mut sums = vec![0f64; k];
            let mut n = vec![0usize; k];
            for (tag, norm) in tags.iter().zip(norms) {
                let c = tag[w].index();
                sums[c] += norm[w] as f64;
                n[c] += 1;
            }
            sums.into_iter()
                .zip(n)
                .map(|(s, n)| if n > 0 { (s / n as f64) as f32 } else { 0. })
                .collect()
        })
        .collect();
    let oracle = build_oracle(data, input, t, states, true)?;
    let rows: Vec<Vec<Quality>> = states
        .par_iter()
        .zip(&input.queries)
        .zip(&oracle)
        .map(|((s, q), oracle)| {
            let parts = s.q.as_chunks::<W>().0;
            let qnorm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]));
            let cs: Vec<Vec<f32>> = centers
                .iter()
                .enumerate()
                .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
                .collect();
            let dists: Vec<Vec<f32>> = centers
                .iter()
                .enumerate()
                .map(|(w, c)| {
                    c.iter()
                        .map(|x| {
                            parts[w]
                                .iter()
                                .zip(x)
                                .map(|(a, b)| (a - b).powi(2))
                                .sum::<f32>()
                        })
                        .collect()
                })
                .collect();
            let selected: [Vec<usize>; P] = std::array::from_fn(|w| {
                let mut pop = vec![0; k];
                for &j in &q.lists {
                    for (a, &b) in pop.iter_mut().zip(&counts[w][j * k..(j + 1) * k]) {
                        *a += b;
                    }
                }
                pop
            });
            let mut out = Vec::new();
            for limit in LIMITS {
                let (original, union) = merge(&s.workers, limit);
                let coverage = q.exact[..K]
                    .iter()
                    .filter(|id| union.contains_key(id))
                    .count() as f64
                    / K as f64;
                out.push(quality(&original, q, coverage));
                let cutoff: [f32; P] = std::array::from_fn(|w| s.workers[w].0[limit - 1].score);
                let mut seen = BTreeMap::<i64, [Option<f32>; P]>::new();
                let mut remaining = selected.clone();
                let mut totals = s.totals.clone();
                for (w, worker) in s.workers.iter().enumerate() {
                    for h in &worker.0[..limit] {
                        seen.entry(h.id).or_default()[w] = Some(h.score);
                        let c = tags[h.id as usize][w].index();
                        remaining[w][c] -= 1;
                        totals[w][c] -= h.score as f64;
                    }
                }
                let mut hits: [Vec<Hit>; 7] = Default::default();
                for (id, scores) in seen {
                    let r = id as usize;
                    let mut sum = [0.; 7];
                    for w in 0..P {
                        let c = tags[r][w].index();
                        let dist = dists[w][c];
                        let expected = cs[w][c] - 0.5 * (qnorm[w] + population_norms[w][c]);
                        let values = [
                            -0.5 * dist,
                            expected,
                            cs[w][c] - 0.5 * (qnorm[w] + norms[r][w]),
                            -0.5 * (dist.sqrt() - radii[w][c]).max(0.).powi(2) + 0.00001,
                            -0.5 * (dist.sqrt() - residuals[r][w]).max(0.).powi(2) + 0.00001,
                            (expected.min(cutoff[w]) + cutoff[w]) * 0.5,
                            (totals[w][c] / remaining[w][c].max(1) as f64) as f32,
                        ];
                        for (a, v) in sum.iter_mut().zip(values) {
                            *a += scores[w].unwrap_or(v.min(cutoff[w]));
                        }
                    }
                    for (h, score) in hits.iter_mut().zip(sum) {
                        insert(h, Hit { id, score });
                    }
                }
                out.extend(hits.iter().map(|h| quality(h, q, coverage)));
                let mut exact = Vec::new();
                for c in &oracle.candidates {
                    if c.rank as usize <= limit {
                        insert(
                            &mut exact,
                            Hit {
                                id: c.id,
                                score: c.score,
                            },
                        );
                    }
                }
                out.push(quality(&exact, q, coverage));
            }
            out
        })
        .collect();
    let cols: Vec<Vec<Quality>> = (0..LIMITS.len() * METHODS.len())
        .map(|i| rows.iter().map(|r| r[i]).collect())
        .collect();
    for (i, col) in cols.iter().enumerate() {
        let l = i / METHODS.len();
        let m = i % METHODS.len();
        let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
        let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
        println!(
            "{}",
            json!({"layout":t.name,"scoring":"euclidean","stage":"distance","method":METHODS[m],"local_k":k,"limit":LIMITS[l],"workers":P,"probes":64,"queries":col.len(),
            "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":diff(&cols[l*METHODS.len()])})
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn negative_squared_distance_is_additive_and_penalizes_norm() {
        let q = [0.6, 0.8];
        let x = [0.8, 0.6];
        assert!((score(&q, &x) - (dot(&q, &x) - 1.)).abs() < 1e-6);
        assert!((score(&q, &x) - score(&q[..1], &x[..1]) - score(&q[1..], &x[1..])).abs() < 1e-6);
        assert!(score(&[0.5], &[0.5]) > score(&[0.5], &[1.]));
    }
}

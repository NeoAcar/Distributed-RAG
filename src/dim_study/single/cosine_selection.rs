//! Select by true local cosine, return unnormalized partial dot products.
use super::local_kmeans::ClusterId;
use super::*;
use crate::{full::N, index::dot};
const P: usize = 8;
const W: usize = D / P;
const METHODS: [&str; 10] = [
    "last_dot_heuristic",
    "cosine_cutoff_bound",
    "oracle",
    "local_centroid",
    "expected_distance_as_dot",
    "centroid_midpoint",
    "expected_midpoint",
    "cluster_count",
    "cluster_rank",
    "cluster_excess",
];
const DEFAULT_LOCAL_K: usize = 256;
#[derive(Clone, Copy)]
struct CosHit {
    id: i64,
    cosine: f32,
    score: f32,
}
fn compare_cos(a: &CosHit, b: &CosHit) -> Ordering {
    b.cosine
        .partial_cmp(&a.cosine)
        .unwrap()
        .then(a.id.cmp(&b.id))
}
#[derive(Default)]
struct CosLocal(Vec<CosHit>);
impl CosLocal {
    fn push(&mut self, h: CosHit, limit: usize) {
        if self.0.len() >= limit && compare_cos(&h, &self.0[limit - 1]) != Ordering::Less {
            return;
        }
        self.0.push(h);
        if self.0.len() == limit {
            self.0.select_nth_unstable_by(limit - 1, compare_cos);
        }
        if self.0.len() == 2 * limit {
            self.0.select_nth_unstable_by(limit - 1, compare_cos);
            self.0.truncate(limit);
        }
    }
    fn finish(&mut self, limit: usize) {
        self.0.sort_unstable_by(compare_cos);
        self.0.truncate(limit);
    }
}
fn cosine(score: f32, qnorm: f32, dnorm: f32) -> f32 {
    let n = qnorm * dnorm;
    if n > 0. {
        score / n
    } else {
        0.
    }
}
struct State {
    vectors: [[f32; D]; 2],
    workers: [[CosLocal; P]; 2],
    euclidean: Option<[[Local; P]; 2]>,
}
fn quality(h: &[Hit], q: &super::super::input::Query, coverage: f64, unique: f64) -> Quality {
    Quality {
        coverage,
        overlap: h.iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64 / K as f64,
        recall: h.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
            / q.relevant.len() as f64,
        unique,
        ..Default::default()
    }
}
struct Candidate {
    id: i64,
    first_rank: [u16; 4],
    score: f32,
    distance_score: f32,
}
struct QueryOracle {
    candidates: Vec<Candidate>,
    cursor: usize,
}

#[derive(Clone, Copy)]
enum Budget {
    None,
    ScoreBoth,
    ClusterVariance,
}

pub(crate) fn run(data: &Path, input: &Input, enhance: bool, evidence: bool) -> Result<()> {
    run_experiment::<u8>(
        data,
        input,
        enhance,
        evidence,
        Budget::None,
        &LIMITS,
        DEFAULT_LOCAL_K,
    )
}
pub(crate) fn run_budget(data: &Path, input: &Input) -> Result<()> {
    run_experiment::<u8>(
        data,
        input,
        true,
        false,
        Budget::ScoreBoth,
        &[150],
        DEFAULT_LOCAL_K,
    )
}
pub(crate) fn run_best(data: &Path, input: &Input) -> Result<()> {
    run_experiment::<u8>(
        data,
        input,
        true,
        false,
        Budget::ScoreBoth,
        &[10, 25, 50, 100, 122, 150, 200, 500, 1000],
        DEFAULT_LOCAL_K,
    )
}
pub(crate) fn run_local_k(data: &Path, input: &Input, local_k: usize) -> Result<()> {
    ensure!(local_k <= 256, "Local K must fit in uint8");
    run_experiment::<u8>(
        data,
        input,
        local_k > 0,
        false,
        Budget::ScoreBoth,
        &[10, 50, 100, 150],
        local_k,
    )
}
pub(crate) fn run_local_variance(data: &Path, input: &Input, local_k: usize) -> Result<()> {
    ensure!((1..=1024).contains(&local_k), "Expected local K up to 1024");
    if local_k <= 256 {
        run_experiment::<u8>(
            data,
            input,
            true,
            false,
            Budget::ClusterVariance,
            &[10, 50, 100, 150],
            local_k,
        )
    } else {
        run_experiment::<u16>(
            data,
            input,
            true,
            false,
            Budget::ClusterVariance,
            &[10, 50, 100, 150],
            local_k,
        )
    }
}
fn run_experiment<T: ClusterId>(
    data: &Path,
    input: &Input,
    enhance: bool,
    evidence: bool,
    mode: Budget,
    limits: &[usize],
    local_k: usize,
) -> Result<()> {
    let budget = !matches!(mode, Budget::None);
    let probes = input.queries[0].lists.len();
    let global_k = input.counts.len();
    let max = *limits.iter().max().unwrap();
    let methods = &METHODS[..if evidence {
        10
    } else if enhance {
        7
    } else {
        3
    }];
    let layouts: Vec<_> = balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
        .collect();
    ensure!(layouts.len() == 2, "Expected two layouts");
    let mut centers: Vec<Vec<Vec<[f32; W]>>> = Vec::new();
    let mut center_norms: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut tags: Vec<Vec<[T; P]>> = Vec::new();
    if enhance {
        let sample = sample(data)?;
        for t in &layouts {
            let fit_rows: Vec<_> = sample.par_chunks(D).map(|r| t.apply(r)).collect();
            let c: Vec<_> = (0..P)
                .map(|w| super::local_kmeans::fit(&fit_rows, w, local_k))
                .collect();
            center_norms.push(
                c.iter()
                    .map(|v| v.iter().map(|x| dot(x, x)).collect())
                    .collect(),
            );
            centers.push(c);
            tags.push(vec![[T::default(); P]; N]);
        }
    }
    let mut norms = [vec![[0f32; P]; N], vec![[0f32; P]; N]];
    let mut squared_norms: Vec<Vec<[f32; P]>> = if budget {
        vec![vec![[0.; P]; N]; 2]
    } else {
        Vec::new()
    };
    let mut states: Vec<_> = input
        .queries
        .iter()
        .map(|q| State {
            vectors: std::array::from_fn(|l| layouts[l].apply(&q.vector)),
            workers: Default::default(),
            euclidean: budget.then(Default::default),
        })
        .collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!("Cosine selection block {}", start / crate::full::BLOCK + 1);
        }
        let mut lists = vec![vec![]; input.counts.len()];
        for (r, &j) in labels.iter().enumerate() {
            lists[j].push(r);
        }
        for (l, t) in layouts.iter().enumerate() {
            let transformed: Vec<_>;
            let matrix = if l == 0 {
                rows.as_chunks::<D>().0
            } else {
                transformed = rows.par_chunks(D).map(|r| t.apply(r)).collect();
                &transformed
            };
            if enhance {
                tags[l][start..start + labels.len()]
                    .par_chunks_mut(256)
                    .zip(matrix.par_chunks(256))
                    .for_each(|(out, rows)| {
                        for w in 0..P {
                            for (tag, c) in out.iter_mut().zip(super::local_kmeans::assign(
                                rows,
                                w,
                                &centers[l][w],
                                &center_norms[l][w],
                            )) {
                                tag[w] = T::from_id(c);
                            }
                        }
                    });
            }
            let squared: &[[f32; P]] = if budget {
                let b = &mut squared_norms[l][start..start + labels.len()];
                b.par_iter_mut().zip(matrix).for_each(|(out, row)| {
                    for (w, x) in row.as_chunks::<W>().0.iter().enumerate() {
                        out[w] = dot(x, x);
                    }
                });
                b
            } else {
                &[]
            };
            let block = &mut norms[l][start..start + labels.len()];
            block.par_iter_mut().zip(matrix).for_each(|(out, row)| {
                for (w, x) in row.as_chunks::<W>().0.iter().enumerate() {
                    out[w] = dot(x, x).sqrt();
                }
            });
            let tiles: Vec<Vec<_>> = lists
                .iter()
                .map(|ids| {
                    ids.chunks(TILE)
                        .map(|chunk| Tile::new(matrix, chunk))
                        .collect()
                })
                .collect();
            states
                .par_iter_mut()
                .zip(&input.queries)
                .for_each(|(s, q)| {
                    let parts = s.vectors[l].as_chunks::<W>().0;
                    let qnorm2: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]));
                    let qnorm = qnorm2.map(f32::sqrt);
                    for &j in &q.lists {
                        for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for (w, v) in parts.iter().enumerate() {
                                let scores = tile.scores(w * W, v);
                                for (&r, score) in chunk.iter().zip(scores) {
                                    s.workers[l][w].push(
                                        CosHit {
                                            id: (start + r) as i64,
                                            cosine: cosine(score, qnorm[w], block[r][w]),
                                            score,
                                        },
                                        max,
                                    );
                                    if let Some(workers) = s.euclidean.as_mut() {
                                        workers[l][w].push_limit(
                                            Hit {
                                                id: (start + r) as i64,
                                                score: score - 0.5 * (qnorm2[w] + squared[r][w]),
                                            },
                                            max,
                                        );
                                    }
                                }
                            }
                        }
                    }
                });
        }
    })?;
    let mut oracle: Vec<_> = states
        .par_iter_mut()
        .map(|s| {
            let mut ids = BTreeMap::<i64, [u16; 4]>::new();
            for (l, workers) in s.workers.iter_mut().enumerate() {
                for w in workers {
                    w.finish(max);
                    for (i, h) in w.0.iter().enumerate() {
                        let rank = ids.entry(h.id).or_insert([u16::MAX; 4]);
                        rank[l] = rank[l].min((i + 1) as u16);
                    }
                }
            }
            if let Some(e) = s.euclidean.as_mut() {
                for (l, workers) in e.iter_mut().enumerate() {
                    for w in workers {
                        w.finish_limit(max);
                        for (i, h) in w.0.iter().enumerate() {
                            let rank = ids.entry(h.id).or_insert([u16::MAX; 4]);
                            rank[l + 2] = rank[l + 2].min((i + 1) as u16);
                        }
                    }
                }
            }
            QueryOracle {
                candidates: ids
                    .into_iter()
                    .map(|(id, first_rank)| Candidate {
                        id,
                        first_rank,
                        score: 0.,
                        distance_score: 0.,
                    })
                    .collect(),
                cursor: 0,
            }
        })
        .collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!("Cosine oracle block {}", start / crate::full::BLOCK + 1);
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
                    c.score = dot(&q.vector, row);
                    if budget {
                        c.distance_score =
                            c.score - 0.5 * (dot(&q.vector, &q.vector) + dot(row, row));
                    }
                }
                o.cursor = end;
            });
    })?;
    ensure!(
        oracle.iter().all(|o| o.cursor == o.candidates.len()),
        "Missing oracle score"
    );
    for (l, t) in layouts.iter().enumerate() {
        let population: Vec<Vec<f32>> = if enhance {
            (0..P)
                .into_par_iter()
                .map(|w| {
                    let mut sums = vec![0f64; local_k];
                    let mut n = vec![0usize; local_k];
                    for (tag, norm) in tags[l].iter().zip(&norms[l]) {
                        let c = tag[w].index();
                        sums[c] += (norm[w] as f64).powi(2);
                        n[c] += 1;
                    }
                    sums.into_iter()
                        .zip(n)
                        .map(|(s, n)| if n > 0 { (s / n as f64) as f32 } else { 0. })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let cluster_counts: Vec<Vec<usize>> = if evidence {
            (0..P)
                .into_par_iter()
                .map(|w| {
                    let mut counts = vec![0usize; input.counts.len() * local_k];
                    for (&g, tag) in input.assignments.iter().zip(&tags[l]) {
                        counts[g * local_k + tag[w].index()] += 1;
                    }
                    counts
                })
                .collect()
        } else {
            Vec::new()
        };
        let rows: Vec<Vec<Quality>> = states
            .par_iter()
            .zip(&input.queries)
            .zip(&oracle)
            .map(|((s, q), oracle)| {
                let parts = s.vectors[l].as_chunks::<W>().0;
                let qnorm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]).sqrt());
                let cs: Vec<Vec<f32>> = if enhance {
                    centers[l]
                        .iter()
                        .enumerate()
                        .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
                        .collect()
                } else {
                    Vec::new()
                };
                let routed: Vec<Vec<usize>> = if evidence {
                    cluster_counts
                        .iter()
                        .map(|counts| {
                            let mut n = vec![0usize; local_k];
                            for &g in &q.lists {
                                for (a, &b) in
                                    n.iter_mut().zip(&counts[g * local_k..(g + 1) * local_k])
                                {
                                    *a += b;
                                }
                            }
                            n
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let scanned = q.lists.iter().map(|&g| input.counts[g]).sum::<usize>() as f64;
                let mut out = Vec::new();
                for &limit in limits {
                    let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                    let mut dot_cutoff = [0.; P];
                    let mut cos_cutoff = [0.; P];
                    let mut cluster_evidence = vec![vec![[0f64; 3]; local_k]; P];
                    let mut totals = [[0f64; 3]; P];
                    for (w, worker) in s.workers[l].iter().enumerate() {
                        let last = worker.0[limit - 1];
                        dot_cutoff[w] = last.score;
                        // The last ID and its true dot score are already transmitted.
                        // Reconstruct its ranking cutoff using stored document norms.
                        cos_cutoff[w] = cosine(last.score, qnorm[w], norms[l][last.id as usize][w]);
                        assert_eq!(cos_cutoff[w], last.cosine);
                        for (rank, h) in worker.0[..limit].iter().enumerate() {
                            observed.entry(h.id).or_default()[w] = Some(h.score);
                            if evidence {
                                let c = tags[l][h.id as usize][w].index();
                                let score = [
                                    1.,
                                    (limit - rank) as f64,
                                    (h.cosine - cos_cutoff[w]).max(0.) as f64,
                                ];
                                for ((a, b), v) in cluster_evidence[w][c]
                                    .iter_mut()
                                    .zip(&mut totals[w])
                                    .zip(score)
                                {
                                    *a += v;
                                    *b += v;
                                }
                            }
                        }
                    }
                    let coverage = q.exact[..K]
                        .iter()
                        .filter(|id| observed.contains_key(id))
                        .count() as f64
                        / K as f64;
                    let unique = observed.len() as f64;
                    let mut heuristic = Vec::new();
                    let mut bound = Vec::new();
                    let mut advanced: [Vec<Hit>; 7] = Default::default();
                    for (id, scores) in observed {
                        let mut h = 0.;
                        let mut b = 0.;
                        let mut extra = [0.; 7];
                        for w in 0..P {
                            h += scores[w].unwrap_or(dot_cutoff[w]);
                            let upper = cos_cutoff[w] * qnorm[w] * norms[l][id as usize][w];
                            b += scores[w].unwrap_or(upper);
                            if enhance {
                                let c = tags[l][id as usize][w].index();
                                let mean = cs[w][c].min(upper);
                                // Expected Euclidean distance converted back to dot using
                                // the document-specific squared norm.
                                let expected = (cs[w][c]
                                    + 0.5 * (norms[l][id as usize][w].powi(2) - population[w][c]))
                                    .min(upper);
                                for (a, v) in extra.iter_mut().zip([
                                    mean,
                                    expected,
                                    (mean + upper) * 0.5,
                                    (expected + upper) * 0.5,
                                ]) {
                                    *a += scores[w].unwrap_or(v);
                                }
                                if evidence {
                                    let prevalence = routed[w][c] as f64 / scanned;
                                    for (i, a) in extra[4..].iter_mut().enumerate() {
                                        let seen = cluster_evidence[w][c][i];
                                        let expected_evidence = totals[w][i] * prevalence;
                                        let weight = if seen + expected_evidence > 0. {
                                            seen / (seen + expected_evidence)
                                        } else {
                                            0.5
                                        };
                                        let prediction =
                                            expected + weight as f32 * (upper - expected);
                                        *a += scores[w].unwrap_or(prediction.min(upper));
                                    }
                                }
                            }
                        }
                        insert(&mut heuristic, Hit { id, score: h });
                        insert(&mut bound, Hit { id, score: b });
                        if enhance {
                            for (h, score) in advanced.iter_mut().zip(extra) {
                                insert(h, Hit { id, score });
                            }
                        }
                    }
                    let mut exact = Vec::new();
                    for c in &oracle.candidates {
                        if c.first_rank[l] as usize <= limit {
                            insert(
                                &mut exact,
                                Hit {
                                    id: c.id,
                                    score: c.score,
                                },
                            );
                        }
                    }
                    out.push(quality(&heuristic, q, coverage, unique));
                    out.push(quality(&bound, q, coverage, unique));
                    out.push(quality(&exact, q, coverage, unique));
                    if enhance {
                        out.extend(
                            advanced[..if evidence { 7 } else { 4 }]
                                .iter()
                                .map(|h| quality(h, q, coverage, unique)),
                        );
                    }
                }
                out
            })
            .collect();
        let cols: Vec<Vec<Quality>> = (0..limits.len() * methods.len())
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect();
        for (i, col) in cols.iter().enumerate() {
            let m = i % methods.len();
            let limit = limits[i / methods.len()];
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
            println!(
                "{}",
                json!({"layout":t.name,"scoring":"cosine_selection","method":methods[m],"limit":limit,"workers":P,"probes":probes,"global_k":global_k,"local_k":local_k,"queries":col.len(),
                "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"unique":avg(|r|r.unique)})
            );
        }
        if budget {
            for &limit in limits {
                let rows: Vec<_> = oracle
                    .par_iter()
                    .zip(&input.queries)
                    .map(|(oracle, q)| {
                        let mut hits = Vec::new();
                        let mut coverage = 0;
                        let mut unique = 0;
                        for c in &oracle.candidates {
                            if c.first_rank[l + 2] as usize <= limit {
                                insert(
                                    &mut hits,
                                    Hit {
                                        id: c.id,
                                        score: c.distance_score,
                                    },
                                );
                                unique += 1;
                                coverage += usize::from(q.exact[..K].contains(&c.id));
                            }
                        }
                        quality(&hits, q, coverage as f64 / K as f64, unique as f64)
                    })
                    .collect();
                let avg =
                    |f: fn(&Quality) -> f64| rows.iter().map(f).sum::<f64>() / rows.len() as f64;
                println!(
                    "{}",
                    json!({"layout":t.name,"scoring":"euclidean","method":"oracle","limit":limit,"workers":P,"queries":rows.len(),"probes":probes,"global_k":global_k,"local_k":local_k,
                    "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"unique":avg(|r|r.unique)})
                );
            }
            let mut es: Vec<_> = states
                .iter_mut()
                .map(|s| {
                    super::local_kmeans::State::from_workers(
                        s.vectors[l],
                        std::mem::take(&mut s.euclidean.as_mut().unwrap()[l]),
                    )
                })
                .collect();
            if matches!(mode, Budget::ClusterVariance) {
                super::local_kmeans::report_cluster_variance(
                    data,
                    input,
                    t,
                    &mut es,
                    &centers[l],
                    &tags[l],
                    limits,
                )?;
            } else if enhance {
                super::local_kmeans::report_budget(
                    data,
                    input,
                    t,
                    &mut es,
                    &centers[l],
                    &tags[l],
                    &squared_norms[l],
                    limits,
                )?;
            } else {
                super::local_kmeans::report_without_centroids(data, input, t, &mut es, limits)?;
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cosine_ranking_and_dot_score_are_distinct() {
        let a = CosHit {
            id: 0,
            cosine: cosine(0.3, 0.5, 0.8),
            score: 0.3,
        };
        let b = CosHit {
            id: 1,
            cosine: cosine(0.2, 0.5, 0.4),
            score: 0.2,
        };
        assert_eq!(compare_cos(&b, &a), Ordering::Less);
        assert!(a.score > b.score);
        assert!((b.cosine * 0.5 * 0.4 - b.score).abs() < 1e-6);
    }
}

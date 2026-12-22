//! Independent document-only K-means in each worker's 48-dimensional space.
use super::*;
use crate::{full::N, index::dot};
const P: usize = 8;
mod errors;
mod euclidean;
pub(crate) mod geometry;
mod predict;
pub(in crate::dim_study) use predict::euclidean::{
    anchored_estimates, common_estimates, worker_scales,
};
mod spherical;
const W: usize = D / P;
type Part = [f32; W];
const METHODS: [&str; 5] = [
    "cutoff",
    "local_centroid",
    "local_radius",
    "local_residual",
    "local_remaining_mean",
];

pub(super) fn assign(rows: &[[f32; D]], w: usize, centers: &[Part], norms: &[f32]) -> Vec<u16> {
    let n = centers.len();
    let mut scores = vec![0.; rows.len() * n];
    // SAFETY: rows are contiguous D-wide arrays, centers contiguous W-wide arrays,
    // and the output contains rows.len() * n floats. Worker offset is within each row.
    unsafe {
        matrixmultiply::sgemm(
            rows.len(),
            W,
            n,
            -2.,
            rows.as_ptr().cast::<f32>().add(w * W),
            D as isize,
            1,
            centers.as_ptr().cast(),
            1,
            W as isize,
            0.,
            scores.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    scores
        .chunks_exact(n)
        .map(|r| {
            r.iter()
                .zip(norms)
                .enumerate()
                .min_by(|(i, (a, b)), (j, (c, d))| (*a + *b).total_cmp(&(*c + *d)).then(i.cmp(j)))
                .unwrap()
                .0 as u16
        })
        .collect()
}
pub(super) fn fit(rows: &[[f32; D]], w: usize, k: usize) -> Vec<Part> {
    // Deterministic sample initialization, independent of global labels.
    let mut centers: Vec<_> = rows[..k].iter().map(|r| r.as_chunks::<W>().0[w]).collect();
    for i in 0..10 {
        let norms: Vec<_> = centers.iter().map(|c| dot(c, c)).collect();
        let ids: Vec<_> = rows
            .par_chunks(256)
            .flat_map_iter(|r| assign(r, w, &centers, &norms))
            .collect();
        let mut sums = vec![[0f64; W]; k];
        let mut counts = vec![0usize; k];
        for (r, c) in rows.iter().zip(ids) {
            let c = c as usize;
            counts[c] += 1;
            for (a, &b) in sums[c].iter_mut().zip(&r.as_chunks::<W>().0[w]) {
                *a += b as f64;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for (a, &b) in centers[c].iter_mut().zip(&sums[c]) {
                    *a = (b / counts[c] as f64) as f32;
                }
            } else {
                centers[c] = rows[(c + i * k) % rows.len()].as_chunks::<W>().0[w];
            }
        }
    }
    centers
}

pub(super) struct State {
    pub(super) q: [f32; D],
    pub(super) workers: [Local; P],
    totals: [Vec<f64>; P],
}
impl State {
    pub(super) fn from_workers(q: [f32; D], workers: [Local; P]) -> Self {
        Self {
            q,
            workers,
            totals: Default::default(),
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn report_budget<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
    limits: &[usize],
) -> Result<()> {
    predict::euclidean::run_limits(data, input, t, states, centers, tags, norms, false, limits)
}
pub(super) fn report_without_centroids(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    limits: &[usize],
) -> Result<()> {
    predict::euclidean::run_without_centroids(data, input, t, states, limits)
}

pub(super) fn report_cluster_variance<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    limits: &[usize],
) -> Result<()> {
    predict::euclidean::run_cluster_variance(data, input, t, states, centers, tags, limits)
}

fn agreement(table: &[usize], k: usize) -> (f64, f64) {
    let n = table.iter().sum::<usize>() as f64;
    let row: Vec<_> = table
        .chunks_exact(k)
        .map(|r| r.iter().sum::<usize>() as f64)
        .collect();
    let col: Vec<_> = (0..k)
        .map(|c| table.iter().skip(c).step_by(k).sum::<usize>() as f64)
        .collect();
    let entropy = |v: &[f64]| {
        v.iter()
            .filter(|&&x| x > 0.)
            .map(|&x| -(x / n) * (x / n).ln())
            .sum::<f64>()
    };
    let mi = table
        .iter()
        .enumerate()
        .filter(|(_, x)| **x > 0)
        .map(|(i, &x)| {
            let x = x as f64;
            x / n * (x * n / (row[i / k] * col[i % k])).ln()
        })
        .sum::<f64>();
    let pair = |x: f64| x * (x - 1.) / 2.;
    let a = row.iter().map(|&x| pair(x)).sum::<f64>();
    let b = col.iter().map(|&x| pair(x)).sum::<f64>();
    let both = table.iter().map(|&x| pair(x as f64)).sum::<f64>();
    let expected = a * b / pair(n);
    (
        2. * mi / (entropy(&row) + entropy(&col)),
        (both - expected) / ((a + b) / 2. - expected),
    )
}
fn quality(h: &[Hit], q: &super::super::input::Query, coverage: f64) -> Quality {
    Quality {
        coverage,
        overlap: h.iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64 / K as f64,
        recall: h.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
            / q.relevant.len() as f64,
        ..Default::default()
    }
}
pub(super) trait ClusterId: Copy + Default + Send + Sync {
    fn from_id(id: u16) -> Self;
    fn index(self) -> usize;
}
impl ClusterId for u8 {
    fn from_id(id: u16) -> Self {
        u8::try_from(id).expect("K=256")
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}
impl ClusterId for u16 {
    fn from_id(id: u16) -> Self {
        id
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}

pub(crate) fn run(data: &Path, input: &Input, k: usize, mode: &str) -> Result<()> {
    if k <= 256 {
        run_typed::<u8>(data, input, k, mode)
    } else {
        run_typed::<u16>(data, input, k, mode)
    }
}
fn run_typed<T: ClusterId>(data: &Path, input: &Input, k: usize, mode: &str) -> Result<()> {
    let mut baseline = Vec::new();
    let spherical_mode = matches!(mode, "spherical" | "euclidean-spherical-predict");
    let dual = mode == "global-suite";
    let parity_observation = mode == "parity-predict";
    let euclidean_mode = mode.starts_with("euclidean") || dual || parity_observation;
    for t in balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
    {
        let fit_rows: Vec<_> = sample(data)?.par_chunks(D).map(|r| t.apply(r)).collect();
        let mut centers = Vec::new();
        let mut assignment_centers = Vec::new();
        let mut directions = Vec::new();
        for w in 0..P {
            eprintln!("{} k={} fitting worker {}", t.name, k, w + 1);
            if spherical_mode {
                let (unit, raw, direction) = spherical::fit(&fit_rows, w, k);
                assignment_centers.push(unit);
                centers.push(raw);
                directions.push(direction);
            } else {
                let c = fit(&fit_rows, w, k);
                assignment_centers.push(c.clone());
                centers.push(c);
            }
        }
        drop(fit_rows);
        let norms: Vec<Vec<f32>> = assignment_centers
            .iter()
            .map(|c| {
                if spherical_mode {
                    vec![1.; k]
                } else {
                    c.iter().map(|x| dot(x, x)).collect()
                }
            })
            .collect();
        let mut part_norms = if spherical_mode || euclidean_mode {
            vec![[0f32; P]; N]
        } else {
            Vec::new()
        };
        let mut tags = vec![[T::default(); P]; N];
        let mut residuals = vec![[0f32; P]; N];
        let mut radii = vec![vec![0f32; k]; P];
        let mut counts = vec![vec![0usize; input.counts.len() * k]; P];
        let mut states: Vec<_> = input
            .queries
            .iter()
            .map(|q| State {
                q: t.apply(&q.vector),
                workers: Default::default(),
                totals: std::array::from_fn(|_| vec![0.; k]),
            })
            .collect();
        let mut dot_states: Vec<Option<State>> = states
            .iter()
            .map(|s| {
                dual.then(|| State {
                    q: s.q,
                    workers: Default::default(),
                    totals: Default::default(),
                })
            })
            .collect();
        let mut parity_states: Vec<Option<Local>> = states
            .iter()
            .map(|_| parity_observation.then(Local::default))
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!(
                    "{} k={} block {}",
                    t.name,
                    k,
                    start / crate::full::BLOCK + 1
                );
            }
            let matrix: Vec<_> = rows.par_chunks(D).map(|r| t.apply(r)).collect();
            let block_tags = &mut tags[start..start + labels.len()];
            block_tags
                .par_chunks_mut(256)
                .zip(matrix.par_chunks(256))
                .for_each(|(out, rows)| {
                    for w in 0..P {
                        for (ids, c) in
                            out.iter_mut()
                                .zip(assign(rows, w, &assignment_centers[w], &norms[w]))
                        {
                            ids[w] = T::from_id(c);
                        }
                    }
                });
            if spherical_mode || euclidean_mode {
                part_norms[start..start + labels.len()]
                    .par_iter_mut()
                    .zip(&matrix)
                    .for_each(|(out, row)| {
                        for (w, x) in row.as_chunks::<W>().0.iter().enumerate() {
                            let n = dot(x, x);
                            out[w] = if euclidean_mode { n } else { n.sqrt() };
                        }
                    });
            }
            let block_res = &mut residuals[start..start + labels.len()];
            block_res
                .par_iter_mut()
                .zip(matrix.par_iter().zip(block_tags.par_iter()))
                .for_each(|(out, (r, tag))| {
                    for w in 0..P {
                        let c = &centers[w][tag[w].index()];
                        out[w] = r.as_chunks::<W>().0[w]
                            .iter()
                            .zip(c)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f32>()
                            .sqrt()
                            + 0.00001;
                    }
                });
            let mut lists = vec![vec![]; input.counts.len()];
            for (i, &j) in labels.iter().enumerate() {
                lists[j].push(i);
                for w in 0..P {
                    let c = block_tags[i][w].index();
                    counts[w][j * k + c] += 1;
                    radii[w][c] = radii[w][c].max(block_res[i][w]);
                }
            }
            let tiles: Vec<Vec<_>> = lists
                .iter()
                .map(|ids| {
                    ids.chunks(TILE)
                        .map(|chunk| Tile::new(&matrix, chunk))
                        .collect()
                })
                .collect();
            let parity_tiles: Vec<Vec<Tile>> = if parity_observation {
                lists
                    .iter()
                    .map(|ids| {
                        ids.chunks(TILE)
                            .map(|chunk| super::parity::parity_tile(&matrix, chunk))
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            states
                .par_iter_mut()
                .zip(dot_states.par_iter_mut())
                .zip(parity_states.par_iter_mut())
                .zip(&input.queries)
                .for_each(|(((s, dot_state), parity), q)| {
                    let qnorm: [f32; P] = if euclidean_mode {
                        std::array::from_fn(|w| {
                            let v = &s.q.as_chunks::<W>().0[w];
                            dot(v, v)
                        })
                    } else {
                        [0.; P]
                    };
                    let qmean: Part = std::array::from_fn(|i| {
                        s.q.as_chunks::<W>().0.iter().map(|p| p[i]).sum::<f32>() / P as f32
                    });
                    for &j in &q.lists {
                        if let Some(p) = parity.as_mut() {
                            for (chunk, tile) in lists[j].chunks(TILE).zip(&parity_tiles[j]) {
                                for (&r, score) in chunk.iter().zip(tile.scores(0, &qmean)) {
                                    p.push_limit(
                                        Hit {
                                            id: (start + r) as i64,
                                            score,
                                        },
                                        150,
                                    );
                                }
                            }
                        }
                        for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for (w, v) in s.q.as_chunks::<W>().0.iter().enumerate() {
                                let scores = tile.scores(w * W, v);
                                for (&r, mut score) in chunk.iter().zip(scores) {
                                    if let Some(ds) = dot_state.as_mut() {
                                        ds.workers[w].push(Hit {
                                            id: (start + r) as i64,
                                            score,
                                        });
                                    }
                                    if euclidean_mode {
                                        score -= 0.5 * (qnorm[w] + part_norms[start + r][w]);
                                    }
                                    s.workers[w].push_limit(
                                        Hit {
                                            id: (start + r) as i64,
                                            score,
                                        },
                                        if parity_observation { 150 } else { MAX },
                                    );
                                    // Equivalent to dot(q, offline vector sum for each selected
                                    // global/local intersection), up to FP32 rounding.
                                    s.totals[w][block_tags[r][w].index()] += score as f64;
                                }
                            }
                        }
                    }
                });
        })?;
        if parity_observation {
            let mut parity: Vec<_> = parity_states.into_iter().map(Option::unwrap).collect();
            predict::euclidean::parity_observation::run(
                data,
                input,
                &t,
                &mut states,
                &mut parity,
                &centers,
                &tags,
                &part_norms,
            )?;
            continue;
        }
        if dual {
            let mut ds: Vec<_> = dot_states.into_iter().map(Option::unwrap).collect();
            predict::run(data, input, &t, &mut ds, &centers, &tags)?;
            euclidean::dot_oracle(data, input, &t, &mut ds)?;
            drop(ds);
            euclidean::report(
                data,
                input,
                &t,
                &mut states,
                &centers,
                &tags,
                &part_norms,
                &residuals,
                &radii,
                &counts,
            )?;
            predict::euclidean::run(
                data,
                input,
                &t,
                &mut states,
                &centers,
                &tags,
                &part_norms,
                false,
            )?;
            continue;
        }
        if matches!(mode, "euclidean-predict" | "euclidean-spherical-predict") {
            predict::euclidean::run(
                data,
                input,
                &t,
                &mut states,
                &centers,
                &tags,
                &part_norms,
                spherical_mode,
            )?;
            continue;
        }
        if mode == "euclidean" {
            euclidean::report(
                data,
                input,
                &t,
                &mut states,
                &centers,
                &tags,
                &part_norms,
                &residuals,
                &radii,
                &counts,
            )?;
            continue;
        }
        if mode == "score-errors" {
            errors::run(
                data,
                input,
                &t,
                &mut states,
                &centers,
                &tags,
                &residuals,
                &radii,
                &counts,
            )?;
            continue;
        }
        if mode == "spherical" {
            spherical::report(
                input,
                &t,
                &mut states,
                &centers,
                &directions,
                &tags,
                &part_norms,
                &counts,
            )?;
            continue;
        }
        if mode == "predict" {
            predict::run(data, input, &t, &mut states, &centers, &tags)?;
            continue;
        }
        let agreements: Vec<_> = counts.iter().map(|c| agreement(c, k)).collect();
        let rows: Vec<Vec<Quality>> = states
            .par_iter_mut()
            .zip(&input.queries)
            .map(|(s, q)| {
                for w in &mut s.workers {
                    w.finish();
                }
                let parts = s.q.as_chunks::<W>().0;
                let qnorm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]).sqrt());
                let cs: Vec<Vec<f32>> = centers
                    .iter()
                    .enumerate()
                    .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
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
                    let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                    let mut remaining = selected.clone();
                    let mut totals = s.totals.clone();
                    for (w, worker) in s.workers.iter().enumerate() {
                        for h in &worker.0[..limit] {
                            observed.entry(h.id).or_default()[w] = Some(h.score);
                            let c = tags[h.id as usize][w].index();
                            remaining[w][c] -= 1;
                            totals[w][c] -= h.score as f64;
                        }
                    }
                    let mut hits: [Vec<Hit>; 4] = Default::default();
                    for (id, score) in observed {
                        let r = id as usize;
                        let mut sum = [0.; 4];
                        for w in 0..P {
                            let c = tags[r][w].index();
                            let mean = cs[w][c];
                            let values = [
                                mean,
                                mean + qnorm[w] * radii[w][c] + 0.00001,
                                mean + qnorm[w] * residuals[r][w] + 0.00001,
                                if remaining[w][c] > 0 {
                                    (totals[w][c] / remaining[w][c] as f64) as f32
                                } else {
                                    cutoff[w]
                                },
                            ];
                            for (a, b) in sum.iter_mut().zip(values) {
                                *a += score[w].unwrap_or(b.min(cutoff[w]));
                            }
                        }
                        for (h, score) in hits.iter_mut().zip(sum) {
                            insert(h, Hit { id, score });
                        }
                    }
                    out.extend(hits.iter().map(|h| quality(h, q, coverage)));
                }
                out
            })
            .collect();
        let cols: Vec<Vec<Quality>> = (0..LIMITS.len() * METHODS.len())
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect();
        if t.name == "contiguous" {
            baseline = cols.clone();
        }
        for (i, col) in cols.iter().enumerate() {
            let l = i / METHODS.len();
            let m = i % METHODS.len();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
            let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
            println!(
                "{}",
                json!({"layout":t.name,"local_k":k,"method":METHODS[m],"limit":LIMITS[l],"workers":P,"probes":64,"queries":col.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":diff(&cols[l*METHODS.len()]),"vs_contiguous_cutoff":diff(&baseline[l*METHODS.len()]),"nmi":agreements.iter().map(|v|v.0).collect::<Vec<_>>(),"ari":agreements.iter().map(|v|v.1).collect::<Vec<_>>(),"nonempty_intersections":counts.iter().map(|c|c.iter().filter(|&&n|n>0).count()).sum::<usize>()})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn assignment_uses_only_requested_worker_coordinates() {
        let mut rows = [[0.; D]; 3];
        rows[0][W..2 * W].fill(2.);
        rows[1][W..2 * W].fill(-2.);
        rows[2][..W].fill(100.);
        let centers = [[-2.; W], [2.; W], [0.; W]];
        let norms = centers.map(|c| dot(&c, &c));
        assert_eq!(assign(&rows, 1, &centers, &norms), vec![1, 0, 2]);
        assert_eq!(assign(&rows, 0, &centers, &norms), vec![2, 2, 1]);
    }
    #[test]
    fn cluster_agreement_is_label_permutation_invariant() {
        assert_eq!(agreement(&[0, 10, 0, 10, 0, 0, 0, 0, 10], 3), (1., 1.));
        let (nmi, ari) = agreement(&[10, 10, 10, 10], 2);
        assert!(nmi.abs() < 1e-10);
        assert!(ari < 0.);
    }
}

#[cfg(test)]
#[test]
fn cluster_id_storage_matches_supported_cluster_counts() {
    assert_eq!(size_of::<[u8; P]>(), 8);
    assert_eq!(size_of::<[u16; P]>(), 16);
    assert_eq!(<u8 as ClusterId>::from_id(255).index(), 255);
    assert_eq!(<u16 as ClusterId>::from_id(1023).index(), 1023);
}

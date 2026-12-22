//! Censored conditional estimation for additive Euclidean scores.
use super::*;
pub(crate) mod parity_observation;
const E: usize = D + P;
const METHODS: [&str; 9] = [
    "cutoff",
    "expected_distance",
    "midpoint",
    "observed_fraction",
    "conditional_linear",
    "conditional_censored",
    "common_censored",
    "norm_common_censored",
    "common_midpoint",
];
struct ExtendedMoments {
    mean: [f32; E],
    covariance: Vec<f32>,
}
fn population_norms<T: ClusterId>(
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
) -> Vec<Vec<f32>> {
    let k = centers[0].len();
    (0..P)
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
        .collect()
}
fn fit_moments<T: ClusterId>(
    data: &Path,
    t: &Transform,
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
    population: &[Vec<f32>],
) -> Result<ExtendedMoments> {
    let s = sample(data)?;
    let n = s.len() / D;
    let ids: Vec<_> = rand::seq::index::sample(&mut StdRng::seed_from_u64(411), N, n)
        .iter()
        .collect();
    let residuals: Vec<[f32; E]> = s
        .par_chunks(D)
        .zip(ids.par_iter())
        .map(|(r, &id)| {
            let x = t.apply(r);
            let mut out = [0.; E];
            for w in 0..P {
                let c = tags[id][w].index();
                for (i, &v) in x.as_chunks::<W>().0[w].iter().enumerate() {
                    out[w * W + i] = v - centers[w][c][i];
                }
                out[D + w] = norms[id][w] - population[w][c];
            }
            out
        })
        .collect();
    Ok(feature_moments(residuals))
}
fn feature_moments(mut residuals: Vec<[f32; E]>) -> ExtendedMoments {
    let n = residuals.len();
    let mut mean = [0f64; E];
    for r in &residuals {
        for (a, &b) in mean.iter_mut().zip(r) {
            *a += b as f64;
        }
    }
    let mean = mean.map(|v| (v / n as f64) as f32);
    residuals.par_iter_mut().for_each(|r| {
        for (x, m) in r.iter_mut().zip(mean) {
            *x -= m;
        }
    });
    let mut covariance = vec![0.; E * E];
    // SAFETY: X is n-by-E, and output is a separate E-by-E matrix.
    unsafe {
        matrixmultiply::sgemm(
            E,
            n,
            E,
            1. / (n - 1) as f32,
            residuals.as_ptr().cast(),
            1,
            E as isize,
            residuals.as_ptr().cast(),
            E as isize,
            1,
            0.,
            covariance.as_mut_ptr(),
            E as isize,
            1,
        );
    }
    ExtendedMoments { mean, covariance }
}
fn covariance(q: &[f32; D], m: &ExtendedMoments, norm_coefficient: f64) -> Matrix {
    let parts = q.as_chunks::<W>().0;
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let mut s = 0.;
            for i in 0..W {
                for j in 0..W {
                    s += parts[a][i] as f64
                        * m.covariance[(a * W + i) * E + b * W + j] as f64
                        * parts[b][j] as f64;
                }
                s += norm_coefficient
                    * (parts[a][i] as f64 * m.covariance[(a * W + i) * E + D + b] as f64
                        + parts[b][i] as f64 * m.covariance[(D + a) * E + b * W + i] as f64);
            }
            s + norm_coefficient * norm_coefficient * m.covariance[(D + a) * E + D + b] as f64
        })
    })
}
fn standardized<const B: usize>(
    mask: usize,
    scores: &[Option<f32>; B],
    base: &[f64; B],
    sigma: &[f64; B],
    cutoff: &[f32; B],
) -> ([f64; B], [f64; B], f64) {
    let z = std::array::from_fn(|w| scores[w].map_or(0., |s| (s as f64 - base[w]) / sigma[w]));
    let threshold = std::array::from_fn(|w| (cutoff[w] as f64 - base[w]) / sigma[w]);
    let theta = common_shift(mask, &z, &threshold);
    (z, threshold, theta)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn run<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
    spherical: bool,
) -> Result<()> {
    run_limits(
        data, input, t, states, centers, tags, norms, spherical, &LIMITS,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_limits<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
    spherical: bool,
    limits: &[usize],
) -> Result<()> {
    let population = population_norms(centers, tags, norms);
    eprintln!("{} Euclidean residual covariance", t.name);
    let moments = fit_moments(data, t, centers, tags, norms, &population)?;
    eprintln!("{} Euclidean conditional ranking", t.name);
    let rows: Vec<Vec<Quality>> = states
        .par_iter_mut()
        .zip(&input.queries)
        .map(|(s, q)| {
            for w in &mut s.workers {
                w.finish();
            }
            let parts = s.q.as_chunks::<W>().0;
            let qnorm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]));
            let cov = covariance(&s.q, &moments, -0.5);
            let cov_norm = covariance(&s.q, &moments, 0.);
            let sigma: [f64; P] = std::array::from_fn(|w| cov[w][w].max(1e-12).sqrt());
            let sigma_norm: [f64; P] = std::array::from_fn(|w| cov_norm[w][w].max(1e-12).sqrt());
            let residual_dot: [f64; P] = std::array::from_fn(|w| {
                dot(&parts[w], &moments.mean[..D].as_chunks::<W>().0[w]) as f64
            });
            let residual_mean: [f64; P] =
                std::array::from_fn(|w| residual_dot[w] - 0.5 * moments.mean[D + w] as f64);
            let cs: Vec<Vec<f32>> = centers
                .iter()
                .enumerate()
                .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
                .collect();
            let mut conditionals = vec![None; 1 << P];
            let mut out = Vec::new();
            for &limit in limits {
                let (original, union) = merge(&s.workers, limit);
                let coverage = q.exact[..K]
                    .iter()
                    .filter(|id| union.contains_key(id))
                    .count() as f64
                    / K as f64;
                out.push(quality(&original, q, coverage));
                let cutoff: [f32; P] = std::array::from_fn(|w| s.workers[w].0[limit - 1].score);
                let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                for (w, worker) in s.workers.iter().enumerate() {
                    for h in &worker.0[..limit] {
                        observed.entry(h.id).or_default()[w] = Some(h.score);
                    }
                }
                let mut hits: [Vec<Hit>; 8] = Default::default();
                for (id, scores) in observed {
                    let r = id as usize;
                    let tag = tags[r];
                    let center: [f64; P] = std::array::from_fn(|w| {
                        (cs[w][tag[w].index()] - 0.5 * (qnorm[w] + population[w][tag[w].index()]))
                            as f64
                    });
                    let base: [f64; P] = std::array::from_fn(|w| center[w] + residual_mean[w]);
                    let norm_base: [f64; P] = std::array::from_fn(|w| {
                        (cs[w][tag[w].index()] - 0.5 * (qnorm[w] + norms[r][w])) as f64
                            + residual_dot[w]
                    });
                    let mask = (0..P).fold(0, |m, w| m | (usize::from(scores[w].is_some()) << w));
                    let n = mask.count_ones() as f64;
                    let residual: [f64; P] =
                        std::array::from_fn(|w| scores[w].map_or(0., |s| s as f64 - base[w]));
                    let (_, cut_z, theta) = standardized(mask, &scores, &base, &sigma, &cutoff);
                    let (_, cut_norm, theta_norm) =
                        standardized(mask, &scores, &norm_base, &sigma_norm, &cutoff);
                    let model = conditionals[mask].get_or_insert_with(|| conditional(&cov, mask));
                    let mut sums = [0.; 8];
                    for w in 0..P {
                        if let Some(s) = scores[w] {
                            for a in &mut sums {
                                *a += s;
                            }
                            continue;
                        }
                        let upper = cutoff[w] as f64;
                        let c = center[w].min(upper);
                        let linear = base[w]
                            + model.weights[w]
                                .iter()
                                .zip(residual)
                                .map(|(a, b)| a * b)
                                .sum::<f64>();
                        let std = model.sigma[w];
                        let common =
                            (base[w] + sigma[w] * (theta - mills(cut_z[w] - theta))).min(upper);
                        let values = [
                            c,
                            (c + upper) * 0.5,
                            c + n / P as f64 * (upper - c),
                            linear,
                            linear - std * mills((upper - linear) / std),
                            common,
                            norm_base[w]
                                + sigma_norm[w] * (theta_norm - mills(cut_norm[w] - theta_norm)),
                            (common + upper) * 0.5,
                        ];
                        for (a, v) in sums.iter_mut().zip(values) {
                            *a += v.min(upper) as f32;
                        }
                    }
                    for (h, score) in hits.iter_mut().zip(sums) {
                        insert(h, Hit { id, score });
                    }
                }
                out.extend(hits.iter().map(|h| quality(h, q, coverage)));
            }
            out
        })
        .collect();
    let cols: Vec<Vec<Quality>> = (0..limits.len() * METHODS.len())
        .map(|i| rows.iter().map(|r| r[i]).collect())
        .collect();
    for (i, col) in cols.iter().enumerate() {
        let l = i / METHODS.len();
        let m = i % METHODS.len();
        let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
        let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
        println!(
            "{}",
            json!({"layout":t.name,"scoring":"euclidean","stage":"prediction","clustering":if spherical{"spherical"}else{"euclidean"},"method":METHODS[m],"local_k":centers[0].len(),"limit":limits[l],"workers":P,"probes":input.queries[0].lists.len(),"global_k":input.counts.len(),"queries":col.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":diff(&cols[l*METHODS.len()]),"vs_expected":diff(&cols[l*METHODS.len()+1])})
        );
    }
    Ok(())
}

const NO_CENTROID_METHODS: [&str; 9] = [
    "cutoff",
    "raw_mean",
    "raw_mean_midpoint",
    "zero_base_common_midpoint",
    "cutoff_base_common_midpoint",
    "reply_scale_common_midpoint",
    "document_raw_scale_midpoint",
    "document_excess_scale_midpoint",
    "document_normalized_scale_midpoint",
];

// Sample variance across the workers that actually returned this document.
fn observed_std(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut count = 0;
    let mut mean = 0.;
    let mut squared_deviation = 0.;
    for value in values {
        count += 1;
        let delta = value - mean;
        mean += delta / count as f64;
        squared_deviation += delta * (value - mean);
    }
    if count < 2 {
        return None;
    }
    let variance = squared_deviation / (count - 1) as f64;
    (variance > 1e-12).then(|| variance.sqrt())
}

pub(crate) fn worker_scales(
    data: &Path,
    t: &Transform,
) -> Result<impl Fn(&[f32; D]) -> [f64; P] + Sync> {
    // The sample is used only to estimate score variance. No mean vector,
    // cluster assignments or document norms enter any candidate prediction.
    let features = sample(data)?
        .par_chunks(D)
        .map(|row| {
            let x = t.apply(row);
            let mut v = [0.; E];
            v[..D].copy_from_slice(&x);
            for (w, part) in x.as_chunks::<W>().0.iter().enumerate() {
                v[D + w] = dot(part, part);
            }
            v
        })
        .collect();
    let moments = feature_moments(features);
    Ok(move |q: &[f32; D]| {
        let cov = covariance(q, &moments, -0.5);
        std::array::from_fn(|w| cov[w][w].max(1e-12).sqrt())
    })
}

pub(crate) fn common_estimates<const B: usize>(
    scores: &[Option<f32>; B],
    cutoff: &[f32; B],
    sigma: &[f64; B],
) -> [f64; B] {
    anchored_estimates(scores, cutoff, sigma, &cutoff.map(f64::from))
}
pub(crate) fn anchored_estimates<const B: usize>(
    scores: &[Option<f32>; B],
    cutoff: &[f32; B],
    sigma: &[f64; B],
    base: &[f64; B],
) -> [f64; B] {
    let mask = (0..B).fold(0, |m, w| m | (usize::from(scores[w].is_some()) << w));
    let (_, threshold, theta) = standardized(mask, scores, base, sigma, cutoff);
    std::array::from_fn(|w| {
        (base[w] + sigma[w] * (theta - mills(threshold[w] - theta))).min(cutoff[w] as f64)
    })
}

pub(crate) fn run_without_centroids(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    limits: &[usize],
) -> Result<()> {
    let scales = worker_scales(data, t)?;
    let rows: Vec<Vec<Quality>> = states
        .par_iter_mut()
        .zip(&input.queries)
        .map(|(s, q)| {
            for w in &mut s.workers {
                w.finish();
            }
            let sigma = scales(&s.q);
            let mut out = Vec::new();
            for &limit in limits {
                let (cutoff_hits, union) = merge(&s.workers, limit);
                let coverage = q.exact[..K]
                    .iter()
                    .filter(|id| union.contains_key(id))
                    .count() as f64
                    / K as f64;
                out.push(quality(&cutoff_hits, q, coverage));
                let cutoff = std::array::from_fn(|w| s.workers[w].0[limit - 1].score);
                let cutoff_base = cutoff.map(f64::from);
                let reply_sigma = std::array::from_fn(|w| {
                    let hits = &s.workers[w].0[..limit];
                    let mean = hits.iter().map(|h| h.score as f64).sum::<f64>() / limit as f64;
                    (hits
                        .iter()
                        .map(|h| (h.score as f64 - mean).powi(2))
                        .sum::<f64>()
                        / limit as f64)
                        .max(1e-12)
                        .sqrt()
                });
                let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                for (w, worker) in s.workers.iter().enumerate() {
                    for h in &worker.0[..limit] {
                        observed.entry(h.id).or_default()[w] = Some(h.score);
                    }
                }
                let mut hits: [Vec<Hit>; NO_CENTROID_METHODS.len() - 1] = Default::default();
                for (id, scores) in observed {
                    let mask = (0..P).fold(0, |m, w| m | (usize::from(scores[w].is_some()) << w));
                    let mean = scores.iter().flatten().map(|&s| s as f64).sum::<f64>()
                        / mask.count_ones() as f64;
                    let raw_scale = observed_std(scores.iter().flatten().map(|&s| s as f64))
                        .map_or(reply_sigma, |std| [std; P]);
                    let excess_scale = observed_std(
                        scores
                            .iter()
                            .enumerate()
                            .filter_map(|(w, s)| s.map(|v| v as f64 - cutoff_base[w])),
                    )
                    .map_or(reply_sigma, |std| [std; P]);
                    let relative_scale =
                        observed_std(scores.iter().enumerate().filter_map(|(w, s)| {
                            s.map(|v| (v as f64 - cutoff_base[w]) / sigma[w])
                        }))
                        .map_or(sigma, |std| sigma.map(|v| v * std));
                    let bases = [
                        [0.; P],
                        cutoff_base,
                        cutoff_base,
                        cutoff_base,
                        cutoff_base,
                        cutoff_base,
                    ];
                    let scales = [
                        sigma,
                        sigma,
                        reply_sigma,
                        raw_scale,
                        excess_scale,
                        relative_scale,
                    ];
                    let shifts = std::array::from_fn::<_, 6, _>(|i| {
                        let (_, threshold, theta) =
                            standardized(mask, &scores, &bases[i], &scales[i], &cutoff);
                        (threshold, theta)
                    });
                    let mut sums = [0.; NO_CENTROID_METHODS.len() - 1];
                    for w in 0..P {
                        if let Some(s) = scores[w] {
                            for sum in &mut sums {
                                *sum += s;
                            }
                            continue;
                        }
                        let upper = cutoff[w] as f64;
                        let clipped = mean.min(upper);
                        sums[0] += clipped as f32;
                        sums[1] += ((clipped + upper) * 0.5) as f32;
                        for (i, (threshold, theta)) in shifts.iter().enumerate() {
                            let common = (bases[i][w]
                                + scales[i][w] * (theta - mills(threshold[w] - theta)))
                            .min(upper);
                            sums[i + 2] += ((common + upper) * 0.5) as f32;
                        }
                    }
                    for (h, score) in hits.iter_mut().zip(sums) {
                        insert(h, Hit { id, score });
                    }
                }
                out.extend(hits.iter().map(|h| quality(h, q, coverage)));
            }
            out
        })
        .collect();
    for (l, &limit) in limits.iter().enumerate() {
        let start = l * NO_CENTROID_METHODS.len();
        let control: Vec<_> = rows.iter().map(|r| r[start]).collect();
        for (m, method) in NO_CENTROID_METHODS.iter().enumerate() {
            let col: Vec<_> = rows.iter().map(|r| r[start + m]).collect();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
            println!(
                "{}",
                json!({"layout":t.name,"scoring":"euclidean","stage":"prediction","clustering":"none","local_k":0,"method":method,"limit":limit,"workers":P,"probes":input.queries[0].lists.len(),"global_k":input.counts.len(),"queries":col.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":{"overlap":paired(&col,&control,|r|r.overlap),"recall":paired(&col,&control,|r|r.recall)}})
            );
        }
    }
    Ok(())
}

const LOCAL_FEATURES: usize = W + 1;
const CLUSTER_VARIANCE_METHODS: [&str; 4] = [
    "cutoff",
    "global_scale_common_midpoint",
    "cluster_scale_common_midpoint",
    "pooled_scale_common_midpoint",
];

// Covariance of the local embedding coordinates and squared local norm.
// The mean is removed only when fitting the covariance, never used for ranking.
fn local_covariance(mut rows: Vec<[f32; LOCAL_FEATURES]>) -> Option<Vec<f32>> {
    let n = rows.len();
    if n < 2 {
        return None;
    }
    let mut sums = [0f64; LOCAL_FEATURES];
    for row in &rows {
        for (sum, &v) in sums.iter_mut().zip(row) {
            *sum += v as f64;
        }
    }
    let mean = sums.map(|s| (s / n as f64) as f32);
    for row in &mut rows {
        for (v, m) in row.iter_mut().zip(mean) {
            *v -= m;
        }
    }
    let mut covariance = vec![0.; LOCAL_FEATURES * LOCAL_FEATURES];
    // SAFETY: rows is n-by-LOCAL_FEATURES and covariance has disjoint storage.
    unsafe {
        matrixmultiply::sgemm(
            LOCAL_FEATURES,
            n,
            LOCAL_FEATURES,
            1. / (n - 1) as f32,
            rows.as_ptr().cast(),
            1,
            LOCAL_FEATURES as isize,
            rows.as_ptr().cast(),
            LOCAL_FEATURES as isize,
            1,
            0.,
            covariance.as_mut_ptr(),
            LOCAL_FEATURES as isize,
            1,
        );
    }
    Some(covariance)
}
fn local_score_variance(query: &[f32], covariance: &[f32]) -> f64 {
    let mut weights = [0f64; LOCAL_FEATURES];
    for (v, &q) in weights[..W].iter_mut().zip(query) {
        *v = q as f64;
    }
    weights[W] = -0.5;
    weights
        .iter()
        .enumerate()
        .map(|(a, x)| {
            weights
                .iter()
                .enumerate()
                .map(|(b, y)| x * y * covariance[a * LOCAL_FEATURES + b] as f64)
                .sum::<f64>()
        })
        .sum::<f64>()
        .max(1e-12)
}

pub(crate) fn run_cluster_variance<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    limits: &[usize],
) -> Result<()> {
    let k = centers[0].len();
    let sample_rows: Vec<_> = sample(data)?
        .par_chunks(D)
        .map(|row| t.apply(row))
        .collect();
    let global = feature_moments(
        sample_rows
            .par_iter()
            .map(|x| {
                let mut v = [0.; E];
                v[..D].copy_from_slice(x);
                for (w, part) in x.as_chunks::<W>().0.iter().enumerate() {
                    v[D + w] = dot(part, part);
                }
                v
            })
            .collect(),
    );
    eprintln!("{} fitting local feature covariance K={k}", t.name);
    let local: Vec<Vec<Option<Vec<f32>>>> = (0..P)
        .into_par_iter()
        .map(|w| {
            let center_norms: Vec<_> = centers[w].iter().map(|c| dot(c, c)).collect();
            let ids = sample_rows
                .chunks(256)
                .flat_map(|rows| super::super::assign(rows, w, &centers[w], &center_norms));
            let mut groups = vec![Vec::new(); k];
            for (x, id) in sample_rows.iter().zip(ids) {
                let part = x.as_chunks::<W>().0[w];
                let mut row = [0.; LOCAL_FEATURES];
                row[..W].copy_from_slice(&part);
                row[W] = dot(&part, &part);
                groups[id as usize].push(row);
            }
            groups.into_iter().map(local_covariance).collect()
        })
        .collect();
    drop(sample_rows);
    eprintln!("{} cluster variance ranking", t.name);
    let rows: Vec<Vec<Quality>> = states
        .par_iter_mut()
        .zip(&input.queries)
        .map(|(s, q)| {
            for w in &mut s.workers {
                w.finish();
            }
            let cov = covariance(&s.q, &global, -0.5);
            let sigma: [f64; P] = std::array::from_fn(|w| cov[w][w].max(1e-12).sqrt());
            let local_sigma: Vec<Vec<f64>> = (0..P)
                .map(|w| {
                    let q = &s.q.as_chunks::<W>().0[w];
                    local[w]
                        .iter()
                        .map(|c| {
                            c.as_ref()
                                .map_or(sigma[w], |c| local_score_variance(q, c).sqrt())
                        })
                        .collect()
                })
                .collect();
            let mut out = Vec::new();
            for &limit in limits {
                let (cutoff_hits, union) = merge(&s.workers, limit);
                let coverage = q.exact[..K]
                    .iter()
                    .filter(|id| union.contains_key(id))
                    .count() as f64
                    / K as f64;
                out.push(quality(&cutoff_hits, q, coverage));
                let cutoff: [f32; P] = std::array::from_fn(|w| s.workers[w].0[limit - 1].score);
                let base = cutoff.map(f64::from);
                let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                for (w, worker) in s.workers.iter().enumerate() {
                    for h in &worker.0[..limit] {
                        observed.entry(h.id).or_default()[w] = Some(h.score);
                    }
                }
                let mut hits: [Vec<Hit>; 3] = Default::default();
                for (id, scores) in observed {
                    let mask = (0..P).fold(0, |m, w| m | (usize::from(scores[w].is_some()) << w));
                    let document_sigma: [f64; P] =
                        std::array::from_fn(|w| local_sigma[w][tags[id as usize][w].index()]);
                    let pooled_sigma = std::array::from_fn(|w| {
                        ((sigma[w].powi(2) + document_sigma[w].powi(2)) * 0.5).sqrt()
                    });
                    let scales = [sigma, document_sigma, pooled_sigma];
                    let shifts = std::array::from_fn::<_, 3, _>(|i| {
                        let (_, threshold, theta) =
                            standardized(mask, &scores, &base, &scales[i], &cutoff);
                        (threshold, theta)
                    });
                    let mut sums = [0.; 3];
                    for w in 0..P {
                        if let Some(score) = scores[w] {
                            for s in &mut sums {
                                *s += score;
                            }
                            continue;
                        }
                        let upper = cutoff[w] as f64;
                        for (i, (threshold, theta)) in shifts.iter().enumerate() {
                            let common = (base[w]
                                + scales[i][w] * (theta - mills(threshold[w] - theta)))
                            .min(upper);
                            sums[i] += ((common + upper) * 0.5) as f32;
                        }
                    }
                    for (h, score) in hits.iter_mut().zip(sums) {
                        insert(h, Hit { id, score });
                    }
                }
                out.extend(hits.iter().map(|h| quality(h, q, coverage)));
            }
            out
        })
        .collect();
    for (l, &limit) in limits.iter().enumerate() {
        let start = l * CLUSTER_VARIANCE_METHODS.len();
        let control: Vec<_> = rows.iter().map(|r| r[start + 1]).collect();
        for (m, method) in CLUSTER_VARIANCE_METHODS.iter().enumerate() {
            let col: Vec<_> = rows.iter().map(|r| r[start + m]).collect();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
            println!(
                "{}",
                json!({"layout":t.name,"scoring":"euclidean","stage":"cluster_variance","clustering":"euclidean","local_k":k,"method":method,"limit":limit,"workers":P,"probes":input.queries[0].lists.len(),"global_k":input.counts.len(),"queries":col.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_global_scale":{"overlap":paired(&col,&control,|r|r.overlap),"recall":paired(&col,&control,|r|r.recall)}})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cluster_variance_matches_direct_score_variance() {
        let a = [0.; LOCAL_FEATURES];
        let mut b = a;
        b[0] = 2.;
        b[W] = 4.;
        let covariance = local_covariance(vec![a, b]).unwrap();
        let mut query = [0.; W];
        query[0] = 2.;
        // Scores differ by 2: 2*2 - 0.5*4. The unbiased variance is 2.
        assert!((local_score_variance(&query, &covariance) - 2.).abs() < 1e-6);
        assert!(local_covariance(vec![a]).is_none());
    }
    #[test]
    fn distance_covariance_includes_squared_norm_residual() {
        let mut q = [0.; D];
        q[0] = 1.;
        let mut c = vec![0.; E * E];
        c[0] = 4.;
        c[D * E + D] = 9.;
        c[D] = 2.;
        c[D * E] = 2.;
        let m = ExtendedMoments {
            mean: [0.; E],
            covariance: c,
        };
        assert_eq!(covariance(&q, &m, 0.)[0][0], 4.);
        assert_eq!(covariance(&q, &m, -0.5)[0][0], 4. + 9. / 4. - 2.);
    }
}

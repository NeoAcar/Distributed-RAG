//! Document-only residual moments and censoring-aware score estimates.
use super::*;
pub(crate) mod euclidean;
use rand::{rngs::StdRng, SeedableRng};

const METHODS: [&str; 8] = [
    "cutoff",
    "local_centroid",
    "midpoint",
    "observed_fraction",
    "residual_transfer",
    "conditional_linear",
    "conditional_censored",
    "common_censored",
];

struct Moments {
    mean: [f32; D],
    covariance: Vec<f32>,
}
fn residual_moments<T: ClusterId>(
    data: &Path,
    t: &Transform,
    centers: &[Vec<Part>],
    tags: &[[T; P]],
) -> Result<Moments> {
    let s = sample(data)?;
    let n = s.len() / D;
    let ids: Vec<_> = rand::seq::index::sample(&mut StdRng::seed_from_u64(411), N, n)
        .iter()
        .collect();
    let mut residuals: Vec<[f32; D]> = s
        .par_chunks(D)
        .zip(ids.par_iter())
        .map(|(r, &id)| {
            let mut x = t.apply(r);
            for (w, part) in x.as_chunks_mut::<W>().0.iter_mut().enumerate() {
                for (a, &c) in part.iter_mut().zip(&centers[w][tags[id][w].index()]) {
                    *a -= c;
                }
            }
            x
        })
        .collect();
    let mut mean = [0f64; D];
    for r in &residuals {
        for (a, &b) in mean.iter_mut().zip(r) {
            *a += b as f64;
        }
    }
    let mean = mean.map(|x| (x / n as f64) as f32);
    residuals.par_iter_mut().for_each(|r| {
        for (x, m) in r.iter_mut().zip(mean) {
            *x -= m;
        }
    });
    let mut covariance = vec![0.; D * D];
    // SAFETY: X is n-by-D, and output is a separate D-by-D matrix.
    unsafe {
        matrixmultiply::sgemm(
            D,
            n,
            D,
            1. / (n - 1) as f32,
            residuals.as_ptr().cast(),
            1,
            D as isize,
            residuals.as_ptr().cast(),
            D as isize,
            1,
            0.,
            covariance.as_mut_ptr(),
            D as isize,
            1,
        );
    }
    Ok(Moments { mean, covariance })
}
type Matrix = [[f64; P]; P];
fn query_covariance(q: &[f32; D], m: &Moments) -> Matrix {
    let parts = q.as_chunks::<W>().0;
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let mut s = 0f64;
            for i in 0..W {
                for j in 0..W {
                    s += parts[a][i] as f64
                        * m.covariance[(a * W + i) * D + b * W + j] as f64
                        * parts[b][j] as f64;
                }
            }
            s
        })
    })
}
#[derive(Clone, Copy)]
struct Conditional {
    weights: Matrix,
    sigma: [f64; P],
}
fn conditional(cov: &Matrix, mask: usize) -> Conditional {
    let observed: Vec<_> = (0..P).filter(|w| mask & (1 << w) != 0).collect();
    let n = observed.len();
    let mut weights = [[0.; P]; P];
    let mut sigma = [0.; P];
    // Solve the observed block for each missing coordinate with Cholesky.
    let mut l = [[0.; P]; P];
    let ridge = observed.iter().map(|&w| cov[w][w]).sum::<f64>() / n as f64 * 1e-6 + 1e-12;
    for i in 0..n {
        for j in 0..=i {
            let v = cov[observed[i]][observed[j]] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j {
                (v + ridge).max(ridge).sqrt()
            } else {
                v / l[j][j]
            };
        }
    }
    for w in 0..P {
        if mask & (1 << w) != 0 {
            continue;
        }
        let mut y = [0.; P];
        for i in 0..n {
            y[i] = (cov[observed[i]][w] - (0..i).map(|j| l[i][j] * y[j]).sum::<f64>()) / l[i][i];
        }
        let mut beta = [0.; P];
        for i in (0..n).rev() {
            beta[i] = (y[i] - (i + 1..n).map(|j| l[j][i] * beta[j]).sum::<f64>()) / l[i][i];
            weights[w][observed[i]] = beta[i];
        }
        let variance = cov[w][w] - (0..n).map(|i| beta[i] * cov[observed[i]][w]).sum::<f64>();
        sigma[w] = variance.max(1e-12).sqrt();
    }
    Conditional { weights, sigma }
}

// phi(x) / Phi(x), with a stable lower-tail approximation.
fn mills(x: f64) -> f64 {
    if x < -8. {
        let a = -x;
        return a + 1. / a - 2. / (a * a * a);
    }
    if x > 8. {
        return 0.;
    }
    let z = x.abs();
    let t = 1. / (1. + 0.2316419 * z);
    let phi = (-0.5 * z * z).exp() * 0.3989422804014327;
    let tail = phi
        * t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    phi / if x < 0. { tail } else { 1. - tail }
}

// A shared standardized residual shift fitted analytically to known scores
// and the constraints that every absent score is below its worker cutoff.
fn common_shift<const B: usize>(mask: usize, z: &[f64; B], threshold: &[f64; B]) -> f64 {
    let n = mask.count_ones() as f64;
    let sum = (0..B)
        .filter(|w| mask & (1 << w) != 0)
        .map(|w| z[w])
        .sum::<f64>();
    let mut theta = sum / n;
    for _ in 0..6 {
        let mut gradient = sum - n * theta;
        let mut curvature = n;
        for (w, &cut) in threshold.iter().enumerate() {
            if mask & (1 << w) == 0 {
                let a = cut - theta;
                let r = mills(a);
                gradient -= r;
                curvature += r * (a + r);
            }
        }
        let delta = gradient / curvature.max(n);
        theta += delta;
        if delta.abs() < 1e-5 {
            break;
        }
    }
    theta
}

pub(super) fn run<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
) -> Result<()> {
    eprintln!("{} residual covariance", t.name);
    let moments = residual_moments(data, t, centers, tags)?;
    eprintln!("{} conditional ranking", t.name);
    let rows: Vec<Vec<Quality>> = states
        .par_iter_mut()
        .zip(&input.queries)
        .map(|(s, q)| {
            for w in &mut s.workers {
                w.finish();
            }
            let parts = s.q.as_chunks::<W>().0;
            let cov = query_covariance(&s.q, &moments);
            let sigma: [f64; P] = std::array::from_fn(|w| cov[w][w].max(1e-12).sqrt());
            let residual_mean: [f64; P] =
                std::array::from_fn(|w| dot(&parts[w], &moments.mean.as_chunks::<W>().0[w]) as f64);
            let cs: Vec<Vec<f32>> = centers
                .iter()
                .enumerate()
                .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
                .collect();
            let mut conditionals = vec![None; 1 << P];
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
                for (w, worker) in s.workers.iter().enumerate() {
                    for h in &worker.0[..limit] {
                        seen.entry(h.id).or_default()[w] = Some(h.score);
                    }
                }
                let mut hits: [Vec<Hit>; 7] = Default::default();
                for (id, scores) in seen {
                    let tag = tags[id as usize];
                    let center: [f64; P] = std::array::from_fn(|w| cs[w][tag[w].index()] as f64);
                    let base: [f64; P] = std::array::from_fn(|w| center[w] + residual_mean[w]);
                    let mask = (0..P).fold(0, |m, w| m | (usize::from(scores[w].is_some()) << w));
                    let n = mask.count_ones() as f64;
                    let residual: [f64; P] =
                        std::array::from_fn(|w| scores[w].map_or(0., |s| s as f64 - base[w]));
                    let z: [f64; P] = std::array::from_fn(|w| residual[w] / sigma[w]);
                    let cut_z: [f64; P] =
                        std::array::from_fn(|w| (cutoff[w] as f64 - base[w]) / sigma[w]);
                    let avg_z = z.iter().sum::<f64>() / n;
                    let model = conditionals[mask].get_or_insert_with(|| conditional(&cov, mask));
                    let theta = common_shift(mask, &z, &cut_z);
                    let mut sum = [0.; 7];
                    for w in 0..P {
                        if let Some(s) = scores[w] {
                            for a in &mut sum {
                                *a += s;
                            }
                            continue;
                        }
                        let c = center[w].min(cutoff[w] as f64);
                        let upper = cutoff[w] as f64;
                        let linear = base[w]
                            + model.weights[w]
                                .iter()
                                .zip(residual)
                                .map(|(a, b)| a * b)
                                .sum::<f64>();
                        let std = model.sigma[w];
                        let values = [
                            c,
                            (c + upper) / 2.,
                            c + n / P as f64 * (upper - c),
                            base[w] + avg_z * sigma[w],
                            linear,
                            linear - std * mills((upper - linear) / std),
                            base[w] + sigma[w] * (theta - mills(cut_z[w] - theta)),
                        ];
                        for (a, v) in sum.iter_mut().zip(values) {
                            *a += v.min(upper) as f32;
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
    for (i, col) in cols.iter().enumerate() {
        let l = i / METHODS.len();
        let m = i % METHODS.len();
        let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
        let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
        println!(
            "{}",
            json!({"layout":t.name,"scoring":"dot","stage":"prediction","method":METHODS[m],"local_k":centers[0].len(),"limit":LIMITS[l],"workers":P,"probes":64,"queries":col.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":diff(&cols[l*METHODS.len()]),"vs_local_centroid":diff(&cols[l*METHODS.len()+1])})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditioning_uses_covariance_and_censoring() {
        let mut c = [[0.; P]; P];
        for (i, r) in c.iter_mut().enumerate() {
            r[i] = 1.;
        }
        c[0][1] = 0.5;
        c[1][0] = 0.5;
        let m = conditional(&c, 1);
        assert!((m.weights[1][0] - 0.5).abs() < 1e-5);
        assert!((m.sigma[1] - 0.75f64.sqrt()).abs() < 1e-5);
        assert!((mills(0.) - 0.79788456).abs() < 1e-5);
        let mut z = [0.; P];
        z[0] = 4.;
        let theta = common_shift(1, &z, &[1.; P]);
        assert!(theta < 4. && theta.is_finite());
    }
}

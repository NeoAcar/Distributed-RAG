//! Auxiliary parity score as a noisy observation of the common residual shift.
use super::*;
const L: usize = 150;
const METHODS: [&str; 6] = [
    "cutoff_ignore",
    "common_ignore",
    "common_estimate_failed",
    "parity_observed",
    "parity_censored",
    "parity_union",
];
const Q: usize = P + 1;
#[derive(Clone, Copy)]
struct ParityModel {
    coefficient: f64,
    noise: f64,
    prior_variance: f64,
    sigma: f64,
    residual_mean: f64,
}
fn parity_model(
    q: &[f32; D],
    moments: &ExtendedMoments,
    cov: &Matrix,
    sigma: &[f64; P],
) -> (Part, ParityModel) {
    let parts = q.as_chunks::<W>().0;
    let mean: Part = std::array::from_fn(|i| parts.iter().map(|p| p[i]).sum::<f32>() / P as f32);
    let coeff: [f64; E] = std::array::from_fn(|i| if i < D { mean[i % W] as f64 } else { 0. });
    let projected: [f64; E] = std::array::from_fn(|i| {
        moments.covariance[i * E..(i + 1) * E]
            .iter()
            .zip(coeff)
            .map(|(c, v)| *c as f64 * v)
            .sum()
    });
    let variance = coeff
        .iter()
        .zip(projected)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .max(1e-12);
    let sigma_p = variance.sqrt();
    let mut cov_avg = 0.;
    let mut cross_avg = 0.;
    for w in 0..P {
        for v in 0..P {
            cov_avg += cov[w][v] / (sigma[w] * sigma[v]);
        }
        let cross = parts[w]
            .iter()
            .zip(&projected[w * W..(w + 1) * W])
            .map(|(q, c)| *q as f64 * c)
            .sum::<f64>()
            - 0.5 * projected[D + w];
        cross_avg += cross / (sigma_p * sigma[w]);
    }
    let prior_variance = (cov_avg / (P * P) as f64).max(1e-8);
    let cross_avg = cross_avg / P as f64;
    let coefficient = cross_avg / prior_variance;
    let noise = (1. - coefficient * coefficient * prior_variance)
        .max(1e-6)
        .sqrt();
    let residual_mean = coeff
        .iter()
        .zip(moments.mean)
        .map(|(a, b)| a * b as f64)
        .sum();
    (
        mean,
        ParityModel {
            coefficient,
            noise,
            prior_variance,
            sigma: sigma_p,
            residual_mean,
        },
    )
}

#[derive(Clone, Copy)]
enum Observation {
    None,
    Exact(f64),
    Censored(f64),
}
// Primary standardized observations follow z_i = theta + unit noise.
// The parity residual has a document-only regression on the mean primary
// standardized residual, with the remaining variance as measurement noise.
fn infer(
    mask: usize,
    z: &[f64; P],
    threshold: &[f64; P],
    failed: Option<usize>,
    parity: Observation,
    model: ParityModel,
) -> f64 {
    let n = mask.count_ones() as f64;
    let sum = (0..P)
        .filter(|w| mask & (1 << w) != 0)
        .map(|w| z[w])
        .sum::<f64>();
    // With no regular observation, the prior prevents an unidentifiable
    // censored-only location from diverging to negative infinity.
    let prior = if n == 0. {
        1. / model.prior_variance
    } else {
        0.
    };
    let mut theta = if n > 0. { sum / n } else { 0. };
    for _ in 0..6 {
        let mut gradient = sum - (n + prior) * theta;
        let mut curvature = n + prior;
        for (w, &cut) in threshold.iter().enumerate() {
            if Some(w) != failed && mask & (1 << w) == 0 {
                let a = cut - theta;
                let m = mills(a);
                gradient -= m;
                curvature += m * (a + m);
            }
        }
        let a = model.coefficient;
        let b = model.noise;
        match parity {
            Observation::None => {}
            Observation::Exact(value) => {
                gradient += a * (value - a * theta) / (b * b);
                curvature += a * a / (b * b);
            }
            Observation::Censored(cut) => {
                let t = (cut - a * theta) / b;
                let m = mills(t);
                gradient -= a / b * m;
                curvature += a * a / (b * b) * m * (t + m);
            }
        }
        let delta = gradient / curvature.max(n + prior);
        theta += delta;
        if delta.abs() < 1e-5 {
            break;
        }
    }
    theta
}

#[derive(Default, Clone, Copy)]
struct Evidence {
    normal: [Option<f32>; P],
    parity: Option<f32>,
}
#[derive(Default, Clone, Copy)]
struct ResultRow {
    coverage: f64,
    overlap: f64,
    recall: f64,
    unique: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    parity: &mut [Local],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
) -> Result<()> {
    let population = population_norms(centers, tags, norms);
    eprintln!("{} parity observation covariance", t.name);
    let moments = fit_moments(data, t, centers, tags, norms, &population)?;
    eprintln!("{} parity observation ranking", t.name);
    let rows: Vec<Vec<ResultRow>> = states
        .par_iter_mut()
        .zip(parity.par_iter_mut())
        .zip(&input.queries)
        .map(|((s, p), q)| {
            for w in &mut s.workers {
                w.finish_limit(L);
            }
            p.finish_limit(L);
            let parts = s.q.as_chunks::<W>().0;
            let cov = covariance(&s.q, &moments, -0.5);
            let sigma: [f64; P] = std::array::from_fn(|w| cov[w][w].max(1e-12).sqrt());
            let (mean, model) = parity_model(&s.q, &moments, &cov, &sigma);
            let qnorm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]));
            let residual_mean: [f64; P] = std::array::from_fn(|w| {
                dot(&parts[w], &moments.mean[..D].as_chunks::<W>().0[w]) as f64
                    - 0.5 * moments.mean[D + w] as f64
            });
            let cs: Vec<Vec<f32>> = centers
                .iter()
                .enumerate()
                .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
                .collect();
            let ps: Vec<Vec<f32>> = centers
                .iter()
                .map(|c| c.iter().map(|x| dot(&mean, x)).collect())
                .collect();
            let cutoff: [f32; P] = std::array::from_fn(|w| s.workers[w].0[L - 1].score);
            let cutoff_p = p.0[L - 1].score;
            let mut observed = BTreeMap::<i64, Evidence>::new();
            for (w, worker) in s.workers.iter().enumerate() {
                for h in &worker.0[..L] {
                    observed.entry(h.id).or_default().normal[w] = Some(h.score);
                }
            }
            for h in &p.0[..L] {
                observed.entry(h.id).or_default().parity = Some(h.score);
            }
            let mut top = vec![
                [
                    Vec::<Hit>::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new()
                ];
                Q
            ];
            let mut coverage = vec![[0usize; METHODS.len()]; Q];
            let mut count = vec![[0usize; METHODS.len()]; Q];
            for (id, e) in observed {
                let tag = tags[id as usize];
                let center: [f64; P] = std::array::from_fn(|w| {
                    (cs[w][tag[w].index()] - 0.5 * (qnorm[w] + population[w][tag[w].index()]))
                        as f64
                });
                let base: [f64; P] = std::array::from_fn(|w| center[w] + residual_mean[w]);
                let base_p = ps
                    .iter()
                    .enumerate()
                    .map(|(w, c)| c[tag[w].index()] as f64)
                    .sum::<f64>()
                    + model.residual_mean;
                let obs_p = e
                    .parity
                    .map(|v| Observation::Exact((v as f64 - base_p) / model.sigma));
                let censor = Observation::Censored((cutoff_p as f64 - base_p) / model.sigma);
                let threshold: [f64; P] =
                    std::array::from_fn(|w| (cutoff[w] as f64 - base[w]) / sigma[w]);
                for f in 0..Q {
                    let failed = f.checked_sub(1);
                    let mut seen = e.normal;
                    if let Some(w) = failed {
                        seen[w] = None;
                    }
                    let mask = (0..P).fold(0, |m, w| m | (usize::from(seen[w].is_some()) << w));
                    if mask == 0 && e.parity.is_none() {
                        continue;
                    }
                    let z: [f64; P] = std::array::from_fn(|w| {
                        seen[w].map_or(0., |v| (v as f64 - base[w]) / sigma[w])
                    });
                    let theta0 = if mask != 0 {
                        infer(mask, &z, &threshold, failed, Observation::None, model)
                    } else {
                        0.
                    };
                    let theta1 = if mask != 0 {
                        obs_p.map_or(theta0, |v| infer(mask, &z, &threshold, failed, v, model))
                    } else {
                        0.
                    };
                    let theta2 =
                        infer(mask, &z, &threshold, failed, obs_p.unwrap_or(censor), model);
                    let mut sums = [0.; METHODS.len()];
                    for w in 0..P {
                        if let Some(v) = seen[w] {
                            sums[0] += v - cutoff[w];
                            for a in &mut sums[1..] {
                                *a += v;
                            }
                            continue;
                        }
                        let predict = |theta: f64| {
                            if Some(w) == failed {
                                (base[w] + sigma[w] * theta).min(0.) as f32
                            } else {
                                let upper = cutoff[w] as f64;
                                let score = (base[w]
                                    + sigma[w] * (theta - mills(threshold[w] - theta)))
                                .min(upper);
                                ((score + upper) * 0.5) as f32
                            }
                        };
                        if Some(w) != failed {
                            sums[1] += predict(theta0);
                        }
                        sums[2] += predict(theta0);
                        sums[3] += predict(theta1);
                        sums[4] += predict(theta2);
                        sums[5] += predict(theta2);
                    }
                    for m in 0..METHODS.len() {
                        if m < 5 && mask == 0 {
                            continue;
                        }
                        insert(&mut top[f][m], Hit { id, score: sums[m] });
                        coverage[f][m] += usize::from(q.exact[..K].contains(&id));
                        count[f][m] += 1;
                    }
                }
            }
            let mut results = Vec::new();
            for f in 0..Q {
                for m in 0..METHODS.len() {
                    let hits = &top[f][m];
                    results.push(ResultRow {
                        coverage: coverage[f][m] as f64 / K as f64,
                        overlap: hits.iter().filter(|h| q.exact[..K].contains(&h.id)).count()
                            as f64
                            / K as f64,
                        recall: hits.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                            / q.relevant.len() as f64,
                        unique: count[f][m] as f64,
                    });
                }
            }
            results
        })
        .collect();
    for f in 0..Q {
        for (m, &method) in METHODS.iter().enumerate() {
            let avg = |v: fn(&ResultRow) -> f64| {
                rows.iter()
                    .map(|r| v(&r[f * METHODS.len() + m]))
                    .sum::<f64>()
                    / rows.len() as f64
            };
            let workers = P + usize::from(m >= 3) - usize::from(f > 0);
            println!(
                "{}",
                json!({"layout":t.name,"method":method,"limit":L,"workers":workers,"queries":rows.len(),"probes":64,
                "failed":if f==0{"none".into()}else{format!("worker_{}",f-1)},
                "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"unique":avg(|r|r.unique),
                "modeled_bytes":workers*(52+4*W+4*64+crate::wire::HIT_BYTES*L)})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity_observation_moves_the_latent_shift_without_changing_known_scores() {
        let model = ParityModel {
            coefficient: 1.,
            noise: 1.,
            prior_variance: 1.,
            sigma: 1.,
            residual_mean: 0.,
        };
        let mut z = [0.; P];
        z[0] = 1.;
        let cut = [100.; P];
        let baseline = infer(1, &z, &cut, None, Observation::None, model);
        let observed = infer(1, &z, &cut, None, Observation::Exact(3.), model);
        let censored = infer(1, &z, &cut, None, Observation::Censored(-1.), model);
        assert!((baseline - 1.).abs() < 1e-6);
        assert!((observed - 2.).abs() < 1e-6);
        assert!(censored < baseline);
    }
}

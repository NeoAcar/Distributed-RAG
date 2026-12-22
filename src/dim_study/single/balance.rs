//! Fit on documents only. Evaluate signed contributions on fixed exhaustive pairs.
use super::{moments, partition, sample, Input};
use crate::{
    full::{D, N},
    index::dot,
};
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

struct Rotation {
    i: usize,
    j: usize,
    c: f32,
    s: f32,
}

pub(in crate::dim_study) struct Transform {
    pub name: &'static str,
    axes: Vec<usize>,
    signs: Option<[f32; D]>,
    rotations: Vec<Rotation>,
}

impl Transform {
    pub fn permutation(name: &'static str, axes: Vec<usize>) -> Self {
        Self {
            name,
            axes,
            signs: None,
            rotations: vec![],
        }
    }
    pub(in crate::dim_study) fn apply(&self, row: &[f32]) -> [f32; D] {
        let mut out: [f32; D] = std::array::from_fn(|i| row[self.axes[i]]);
        if let Some(signs) = &self.signs {
            for (v, s) in out.iter_mut().zip(signs) {
                *v *= s;
            }
            // 384 = 3 x 128. Interleave outputs so every worker receives
            // the same number of coefficients from each orthogonal block.
            for block in out.as_chunks_mut::<128>().0 {
                for stride in [1, 2, 4, 8, 16, 32, 64] {
                    for pair in block.chunks_exact_mut(2 * stride) {
                        let (left, right) = pair.split_at_mut(stride);
                        for (a, b) in left.iter_mut().zip(right) {
                            (*a, *b) = (*a + *b, *a - *b);
                        }
                    }
                }
            }
            return std::array::from_fn(|i| out[(i % 3) * 128 + i / 3] / 128f32.sqrt());
        }
        for &Rotation { i, j, c, s } in &self.rotations {
            let (a, b) = (out[i], out[j]);
            out[i] = c * a + s * b;
            out[j] = c * b - s * a;
        }
        out
    }
}

fn energy(moment: &[f64], p: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..D).collect();
    let weight = |i: usize| moment[i * D + i];
    order.sort_by(|&i, &j| weight(j).total_cmp(&weight(i)));
    let mut groups = vec![vec![]; p];
    let mut loads = vec![0f64; p];
    for i in order {
        let w = (0..p)
            .filter(|&w| groups[w].len() < D / p)
            .min_by(|&a, &b| loads[a].total_cmp(&loads[b]))
            .unwrap();
        groups[w].push(i);
        loads[w] += weight(i);
    }
    groups.concat()
}

// Estimate E[C_list^2] elementwise, weighting lists by sample population.
fn within_lists(docs: &[f32], assignments: &[usize], lists: usize) -> Vec<f64> {
    let n = docs.len() / D;
    let ids = rand::seq::index::sample(&mut StdRng::seed_from_u64(411), N, n);
    let mut groups = vec![Vec::new(); lists];
    for (r, id) in ids.iter().enumerate() {
        groups[assignments[id]].push(r);
    }
    let rows = docs.as_chunks::<D>().0;
    let mut cost = vec![0.; D * D];
    cost.par_chunks_mut(D * 8)
        .enumerate()
        .for_each(|(tile, out)| {
            let mut buf = vec![0f64; D * 8];
            for group in groups.iter().filter(|g| !g.is_empty()) {
                buf.fill(0.);
                for &r in group {
                    let doc = &rows[r];
                    for (i, row) in buf.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                        let a = doc[tile * 8 + i] as f64;
                        for (x, &b) in row.iter_mut().zip(doc) {
                            *x += a * b as f64;
                        }
                    }
                }
                for (x, y) in out.iter_mut().zip(&buf) {
                    *x += y * y / group.len() as f64;
                }
            }
        });
    cost
}

// Minimize the squared within-worker moment entries by Givens rotations.
// Only two diagonal terms and their within-group cross terms change.
fn optimize(moment: &[f64], axes: Vec<usize>, p: usize) -> Transform {
    let mut m = vec![0.; D * D];
    for i in 0..D {
        for j in 0..D {
            m[i * D + j] = moment[axes[i] * D + axes[j]];
        }
    }
    let mut t = Transform::permutation("rotation", axes);
    let mut rng = StdRng::seed_from_u64(411);
    let d = D / p;
    let mut order: Vec<_> = (0..D).collect();
    for _ in 0..4 {
        order.shuffle(&mut rng);
        for &[i, j] in order.as_chunks::<2>().0 {
            if i / d == j / d {
                continue;
            }
            let (a, b, h) = (m[i * D + i], m[j * D + j], m[i * D + j]);
            let loss = |c: f64, s: f64| {
                let delta = (b - a) * s * s + 2. * c * s * h;
                let mut sum = (a + delta).powi(2) + (b - delta).powi(2);
                for k in i / d * d..i / d * d + d {
                    if k != i {
                        sum += 2. * (c * m[i * D + k] + s * m[j * D + k]).powi(2);
                    }
                }
                for k in j / d * d..j / d * d + d {
                    if k != j {
                        sum += 2. * (c * m[j * D + k] - s * m[i * D + k]).powi(2);
                    }
                }
                sum
            };
            let mut best = (loss(1., 0.), 1., 0.);
            for angle in 1..32 {
                let (s, c) = (angle as f64 * std::f64::consts::PI / 32.).sin_cos();
                let v = loss(c, s);
                if v < best.0 {
                    best = (v, c, s);
                }
            }
            let (_, c, s) = best;
            if s == 0. {
                continue;
            }
            for (u, v, stride) in [(i * D, j * D, 1), (i, j, D)] {
                for k in 0..D {
                    let (x, y) = (u + k * stride, v + k * stride);
                    (m[x], m[y]) = (c * m[x] + s * m[y], c * m[y] - s * m[x]);
                }
            }
            t.rotations.push(Rotation {
                i,
                j,
                c: c as f32,
                s: s as f32,
            });
        }
    }
    t
}

pub(in crate::dim_study) fn rotation_transform(data: &Path, p: usize) -> Result<Transform> {
    ensure!(p >= 1 && D.is_multiple_of(p), "Workers {p} must divide {D}");
    if p == 1 {
        return Ok(Transform::permutation("identity", (0..D).collect()));
    }
    let docs = sample(data)?;
    let m = moments(&docs);
    let cost = m.iter().map(|v| v * v).collect::<Vec<_>>();
    let axes = partition(&cost, p);
    Ok(optimize(&m, axes, p))
}

pub(super) fn layouts(data: &Path, input: &Input, p: usize) -> Result<Vec<Transform>> {
    let docs = sample(data)?;
    let m = moments(&docs);
    let cost = m.iter().map(|v| v * v).collect::<Vec<_>>();
    let axes = partition(&cost, p);
    let mut rng = StdRng::seed_from_u64(411);
    let mut random: Vec<_> = (0..D).collect();
    random.shuffle(&mut rng);
    let mut had = Transform::permutation("hadamard", random.clone());
    had.signs = Some(std::array::from_fn(|_| if rng.gen() { 1. } else { -1. }));
    Ok(vec![
        Transform::permutation("contiguous", (0..D).collect()),
        Transform::permutation("random", random),
        Transform::permutation("energy", energy(&m, p)),
        Transform::permutation("document", axes.clone()),
        Transform::permutation(
            "ivf",
            partition(
                &within_lists(&docs, &input.assignments, input.counts.len()),
                p,
            ),
        ),
        had,
        optimize(&m, axes, p),
    ])
}

fn balance(parts: &[f64]) -> f64 {
    let sum = parts.iter().sum::<f64>();
    let squares = parts.iter().map(|s| s * s).sum::<f64>();
    if squares == 0. {
        return 0.;
    }
    100. * sum * sum / (parts.len() as f64 * squares)
}

pub(super) fn evaluate(
    t: &Transform,
    input: &Input,
    truth: &[Vec<[f32; D]>],
    p: usize,
    neighbors: usize,
) -> Result<Value> {
    let mut scores = vec![];
    let mut max_error = 0f64;
    let mut negative = 0;
    let mut query_energy = 0.;
    let mut neighbor_energy = 0.;
    let mut deltas = Vec::new();
    let energy_index = |x: &[f32]| {
        balance(
            &x.chunks_exact(D / p)
                .map(|a| dot(a, a) as f64)
                .collect::<Vec<_>>(),
        )
    };
    for (q, docs) in input.queries.iter().zip(truth) {
        let v = t.apply(&q.vector);
        query_energy += energy_index(&v);
        let mut delta = 0.;
        for doc in &docs[..neighbors] {
            ensure!(dot(doc, doc) > 0., "Missing reference document");
            let x = t.apply(doc);
            let parts: Vec<_> = x
                .chunks_exact(D / p)
                .zip(v.chunks_exact(D / p))
                .map(|(a, b)| dot(a, b) as f64)
                .collect();
            let error = (parts.iter().sum::<f64>() - dot(doc, &q.vector) as f64).abs();
            ensure!(error < 1e-5, "Score changed under {}", t.name);
            max_error = max_error.max(error);
            negative += parts.iter().filter(|&&v| v < 0.).count();
            let original: Vec<_> = doc
                .chunks_exact(D / p)
                .zip(q.vector.chunks_exact(D / p))
                .map(|(a, b)| dot(a, b) as f64)
                .collect();
            delta += balance(&parts) - balance(&original);
            neighbor_energy += energy_index(&x);
            scores.push(balance(&parts));
        }
        deltas.push(delta / neighbors as f64);
    }
    // Treat a query and its correlated neighbors as one observation.
    let n = deltas.len() as f64;
    let mean_delta = deltas.iter().sum::<f64>() / n;
    let se = (n > 1.).then(|| {
        (deltas.iter().map(|v| (v - mean_delta).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt()
    });
    scores.sort_by(f64::total_cmp);
    Ok(
        json!({"pairs":scores.len(),"query_energy":query_energy/n,"neighbor_energy":neighbor_energy/scores.len() as f64,
        "delta_vs_contiguous":mean_delta,"paired_se":se,"wins":deltas.iter().filter(|&&d|d>0.).count(),"mean":scores.iter().sum::<f64>()/scores.len() as f64,
        "p10":scores[(scores.len()*10).div_ceil(100)-1],"negative_fraction":negative as f64/(scores.len()*p) as f64,"max_score_error":max_error}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_balance_is_scale_invariant_and_penalizes_cancellation() {
        assert_eq!(balance(&[1., 1., 1., 1.]), 100.);
        assert_eq!(balance(&[0., 0., 0., 4.]), 25.);
        assert_eq!(balance(&[1., -1.]), 0.);
        assert_eq!(balance(&[0., 0.]), 0.);
        assert!((balance(&[26., 24., 27., 23.]) - 99.60159).abs() < 0.00001);
        assert!((balance(&[70., 15., 10., 5.]) - 47.61905).abs() < 0.00001);
        assert_eq!(balance(&[1., 3.]), balance(&[-2., -6.]));
    }

    #[test]
    fn orthogonal_mixing_preserves_dot_products_and_reduces_anisotropy() {
        let mut m = vec![0.; D * D];
        m[0] = 1.;
        let rotation = optimize(&m, (0..D).collect(), 8);
        let mut had = Transform::permutation("hadamard", (0..D).collect());
        had.signs = Some(std::array::from_fn(|i| if i % 2 == 0 { 1. } else { -1. }));
        let mut x = [0.; D];
        x[0] = 1.;
        let y: Vec<_> = (0..D).map(|i| ((i * 7) as f32).cos()).collect();
        for t in [rotation, had] {
            let z = t.apply(&x);
            assert!((dot(&z, &t.apply(&y)) - dot(&x, &y)).abs() < 1e-5);
            let energy: Vec<_> = z
                .as_chunks::<48>()
                .0
                .iter()
                .map(|b| dot(b, b) as f64)
                .collect();
            assert!(balance(&energy) > 12.5);
        }
    }
}

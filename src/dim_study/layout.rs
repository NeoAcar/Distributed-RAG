//! A layout lists signed source coordinates in worker-major order.
use crate::full::D;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde_json::json;

#[derive(Clone, Copy)]
pub(super) struct Axis {
    pub index: usize,
    pub sign: i16,
}

pub(super) type Layout = Vec<Axis>;
pub(super) const NAMES: [&str; 4] = ["contiguous", "random", "magnitude", "learned"];

fn affinity(c: &[f64], i: usize, group: &[Axis]) -> f64 {
    group
        .iter()
        .map(|a| c[i * D + a.index] * f64::from(a.sign))
        .sum()
}

fn aligned(i: usize, affinity: f64) -> Axis {
    Axis {
        index: i,
        sign: if affinity < 0. { -1 } else { 1 },
    }
}

fn learn(train: &[f32], p: usize) -> Layout {
    let mut c = vec![0.; D * D];
    for q in train.as_chunks::<D>().0 {
        for (row, &v) in c.as_chunks_mut::<D>().0.iter_mut().zip(q) {
            for (cell, &x) in row.iter_mut().zip(q) {
                *cell += f64::from(v) * f64::from(x);
            }
        }
    }
    // The common factor 1/n has no effect on the maximizer.
    let mut unused: Vec<_> = (0..D).collect();
    let mut groups = Vec::new();
    while !unused.is_empty() {
        let mut group = Vec::new();
        while group.len() < p {
            let merit = |i: usize| {
                if group.is_empty() {
                    c[i * D + i]
                } else {
                    affinity(&c, i, &group).abs()
                }
            };
            let pos = (0..unused.len())
                .max_by(|&a, &b| merit(unused[a]).total_cmp(&merit(unused[b])))
                .unwrap();
            let i = unused.swap_remove(pos);
            group.push(aligned(i, affinity(&c, i, &group)));
        }
        groups.push(group);
    }

    // Removing a coordinate leaves a group whose cross terms with a
    // replacement determine both the best sign and the exact swap gain.
    loop {
        let mut improved = false;
        for g in 0..groups.len() {
            for a in 0..p {
                let mut x = groups[g].swap_remove(a);
                let mut old = affinity(&c, x.index, &groups[g]) * f64::from(x.sign);
                if old < -1e-10 {
                    x.sign *= -1;
                    old = -old;
                    improved = true;
                }
                for h in g + 1..groups.len() {
                    for b in 0..p {
                        let mut y = groups[h].swap_remove(b);
                        let before = old + affinity(&c, y.index, &groups[h]) * f64::from(y.sign);
                        let left = affinity(&c, y.index, &groups[g]);
                        let right = affinity(&c, x.index, &groups[h]);
                        if left.abs() + right.abs() > before + 1e-10 {
                            (x, y) = (aligned(y.index, left), aligned(x.index, right));
                            old = left.abs();
                            improved = true;
                        }
                        groups[h].push(y);
                        groups[h].swap(b, p - 1);
                    }
                }
                groups[g].push(x);
                groups[g].swap(a, p - 1);
            }
        }
        if !improved {
            break;
        }
    }
    (0..p)
        .flat_map(|w| groups.iter().map(move |group| group[w]))
        .collect()
}

pub(super) fn build(train: &[f32], p: usize, name: &str) -> Layout {
    let mut axes: Layout = (0..D).map(|index| Axis { index, sign: 1 }).collect();
    match name {
        "contiguous" => (),
        "random" => axes.shuffle(&mut StdRng::seed_from_u64(411)),
        "magnitude" => {
            let mut magnitude = [0.; D];
            for q in train.as_chunks::<D>().0 {
                for (sum, x) in magnitude.iter_mut().zip(q) {
                    *sum += f64::from(x.abs())
                }
            }
            axes.sort_by(|a, b| magnitude[b.index].total_cmp(&magnitude[a.index]));
        }
        "learned" => return learn(train, p),
        _ => unreachable!(),
    }
    axes
}

fn rho(q: &[f32], axes: &[Axis], p: usize) -> f64 {
    let mut sums = [0.; D];
    for (i, a) in axes.iter().enumerate() {
        sums[i % (D / p)] += f64::from(q[a.index]) * f64::from(a.sign);
    }
    sums[..D / p].iter().map(|s| s * s).sum::<f64>() / p as f64
}

pub(super) fn report(train: &[f32], eval: &[f32], p: usize) {
    for name in NAMES {
        let axes = build(train, p, name);
        let mean = |q: &[f32]| {
            q.as_chunks::<D>()
                .0
                .iter()
                .map(|v| rho(v, &axes, p))
                .sum::<f64>()
                / (q.len() / D) as f64
        };
        let test = mean(eval);
        let n = (eval.len() / D) as f64;
        let se = (eval
            .as_chunks::<D>()
            .0
            .iter()
            .map(|v| (rho(v, &axes, p) - test).powi(2))
            .sum::<f64>()
            / (n * (n - 1.)))
            .sqrt();
        println!(
            "{}",
            json!({"workers":p,"permutation":name,"validation":train.len()/D,"evaluation":eval.len()/D,
            "rho_validation":mean(train),"rho_evaluation":test,"evaluation_se":se,"independent_baseline":1./p as f64})
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signs_and_groups_recover_correlated_coordinates() {
        let mut train = vec![0.; D * D / 8];
        for (i, q) in train.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            for j in 0..8 {
                q[i * 8 + j] = if j % 2 == 0 { 1. } else { -1. };
            }
        }
        let axes = learn(&train, 8);
        let mut indices: Vec<_> = axes.iter().map(|a| a.index).collect();
        indices.sort_unstable();
        assert_eq!(indices, (0..D).collect::<Vec<_>>());
        for q in train.as_chunks::<D>().0 {
            assert_eq!(rho(q, &axes, 8), 8.);
        }
    }
}

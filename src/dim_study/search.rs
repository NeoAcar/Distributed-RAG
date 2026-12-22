use super::{input::List, interval, layout::Axis, Config, Method, Parity, Pruning};
use crate::{
    full::D,
    index::{dot, K},
};
use rayon::prelude::*;
use std::{
    mem::size_of,
    ops::{AddAssign, Sub, SubAssign},
};

pub(super) trait Scalar:
    Copy + Default + Send + Sync + AddAssign + Sub<Output = Self>
{
    type Score: Copy + Default + PartialOrd + Send + Sync + AddAssign + SubAssign;
    const NAME: &'static str;
    fn convert(x: f32) -> Self;
    fn dot(x: &[Self], q: &[Self]) -> Self::Score;
    fn mean(sum: Self, p: usize) -> Self;
    fn norm(x: &[Self]) -> u32;
}

impl Scalar for i16 {
    type Score = i64;
    const NAME: &'static str = "int16";
    fn convert(x: f32) -> Self {
        assert!(x.abs() <= 1.00001, "Coordinate outside parity-safe range");
        (x * 4095.).round() as i16
    }
    fn dot(x: &[Self], q: &[Self]) -> i64 {
        debug_assert_eq!(x.len(), q.len());
        x.iter()
            .zip(q)
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum()
    }
    fn mean(sum: Self, p: usize) -> Self {
        (f32::from(sum) / p as f32).round() as i16
    }
    fn norm(x: &[Self]) -> u32 {
        let n = Self::dot(x, x) as u64;
        let r = n.isqrt();
        (r + u64::from(r * r < n)) as u32
    }
}

impl Scalar for f32 {
    type Score = f32;
    const NAME: &'static str = "fp32";
    fn convert(x: f32) -> Self {
        x
    }
    fn dot(x: &[Self], q: &[Self]) -> f32 {
        dot(x, q)
    }
    fn mean(sum: Self, p: usize) -> Self {
        sum / p as f32
    }
    fn norm(_: &[Self]) -> u32 {
        unreachable!("only integer norms are certified")
    }
}

pub(super) type Hits<S> = Vec<(i64, S)>;

fn insert<S: Copy + PartialOrd>(hits: &mut Hits<S>, id: i64, score: S) {
    let ahead = |&(other, s): &(i64, S)| s > score || (s == score && other < id);
    if hits.len() == K {
        if ahead(&hits[K - 1]) {
            return;
        }
        hits.pop();
    }
    hits.insert(hits.partition_point(ahead), (id, score));
}

#[derive(Default)]
pub(super) struct Stats {
    pub request: usize,
    pub initial: usize,
    pub refinement: usize,
    pub refined: usize,
    pub rounds: usize,
    pub scans: Vec<usize>,
    pub coordinator_macs: usize,
}

pub(super) fn reference<T: Scalar>(lists: &[&List<T>], q: &[T]) -> Hits<T::Score> {
    let mut hits = Vec::with_capacity(K);
    for list in lists {
        for (&id, row) in list.ids.iter().zip(list.rows.as_chunks::<D>().0) {
            insert(&mut hits, id, T::dot(row, q));
        }
    }
    hits
}

// One parity row for each stripe of p consecutive documents in a list.
// A short tail has implicit zero rows. Recovery operates on scalar scores.
pub(super) fn stripe_parity<T: Scalar>(list: &mut List<T>, p: usize) {
    list.parity = vec![T::default(); list.ids.len().div_ceil(p) * D];
    for (stripe, sum) in list
        .rows
        .chunks(p * D)
        .zip(list.parity.as_chunks_mut::<D>().0)
    {
        for row in stripe.as_chunks::<D>().0 {
            for (dst, &x) in sum.iter_mut().zip(row) {
                *dst += x;
            }
        }
    }
}

pub(super) fn documents<T: Scalar>(
    lists: &[&List<T>],
    q: &[T],
    p: usize,
    method: Method,
    failed: Option<usize>,
) -> (Hits<T::Score>, Stats) {
    let striped = method != Method::Documents;
    let lost = failed.filter(|&f| f < p && method == Method::Protected);
    let mut stats = Stats {
        rounds: 1,
        scans: vec![0; p],
        ..Stats::default()
    };
    let mut recovered = Vec::new();
    if let Some(f) = lost {
        for list in lists {
            for (&id, row) in list
                .ids
                .iter()
                .skip(f)
                .step_by(p)
                .zip(list.parity.as_chunks::<D>().0)
            {
                recovered.push((id, T::dot(row, q)));
            }
        }
        stats.coordinator_macs = recovered.len() * D;
    }
    let replies: Vec<_> = (0..p)
        .into_par_iter()
        .filter(|&w| Some(w) != failed)
        .map(|w| {
            let mut hits = Vec::with_capacity(K);
            let mut partial = Vec::new();
            let (mut scans, mut routes) = (0, 0);
            for list in lists {
                if !striped && list.owner != w {
                    continue;
                }
                routes += 1;
                let mut scan = |i: usize| {
                    let score = T::dot(&list.rows[i * D..(i + 1) * D], q);
                    insert(&mut hits, list.ids[i], score);
                    scans += 1;
                    score
                };
                if striped {
                    for start in (0..list.ids.len()).step_by(p) {
                        let score = if start + w < list.ids.len() {
                            scan(start + w)
                        } else {
                            T::Score::default()
                        };
                        if lost.is_some_and(|f| start + f < list.ids.len()) {
                            partial.push(score)
                        }
                    }
                } else {
                    for i in 0..list.ids.len() {
                        scan(i);
                    }
                }
            }
            (w, hits, scans, routes, partial)
        })
        .collect();
    let mut best = Vec::with_capacity(K);
    for (w, hits, scans, routes, partial) in replies {
        stats.scans[w] = scans;
        if routes > 0 {
            stats.request += 40 + D * size_of::<T>() + 4 * routes;
            stats.initial += 12
                + hits.len() * (crate::wire::ID_BYTES + size_of::<T::Score>())
                + partial.len() * size_of::<T::Score>();
        }
        for (id, s) in hits {
            insert(&mut best, id, s)
        }
        for ((_, s), x) in recovered.iter_mut().zip(partial) {
            *s -= x;
        }
    }
    for (id, s) in recovered {
        insert(&mut best, id, s)
    }
    (best, stats)
}

fn signed<T: Scalar>(x: T, a: Axis) -> T {
    if a.sign == 1 {
        x
    } else {
        T::default() - x
    }
}

// Repack one list at a time, so even an exhaustive run needs only one
// resident copy of the primary vectors. 'from' describes the previous layout.
pub(super) fn split<T: Scalar>(
    list: &mut List<T>,
    p: usize,
    from: Option<&[Axis]>,
    axes: &[Axis],
    norms: bool,
) {
    let n = list.ids.len();
    if n == 0 {
        return;
    }
    let d = D / p;
    let mut rows = vec![T::default(); n * D];
    list.parity.clear();
    list.parity.resize(n * d, T::default());
    list.norms = if norms { vec![0; n * p] } else { vec![] };
    let mut source: Vec<_> = (0..D).map(|i| (i, D, 1)).collect();
    if let Some(old) = from {
        for (i, a) in old.iter().enumerate() {
            source[a.index] = ((i / d) * n * d + i % d, d, a.sign);
        }
    }
    for w in 0..p {
        for r in 0..n {
            let pos = (w * n + r) * d;
            let row = &mut rows[pos..pos + d];
            for (k, &a) in axes[w * d..(w + 1) * d].iter().enumerate() {
                let (off, stride, sign) = source[a.index];
                let x = list.rows[off + r * stride];
                row[k] = if sign == a.sign { x } else { T::default() - x };
                list.parity[r * d + k] += row[k];
            }
            if norms {
                list.norms[w * n + r] = T::norm(row);
            }
        }
    }
    // Keep the original allocation. Replacing it from a Rayon thread
    // can leave a corpus-sized set of freed buffers in another arena.
    list.rows.copy_from_slice(&rows);
}

pub(super) struct Plan<T> {
    common: Option<Vec<T>>,
    residuals: Vec<(usize, Vec<T>)>,
}

fn plan<T: Scalar>(
    q: &[T],
    axes: &[Axis],
    p: usize,
    mode: Parity,
    failed: Option<usize>,
) -> Plan<T> {
    let d = D / p;
    let v: Vec<_> = axes.iter().map(|&a| signed(q[a.index], a)).collect();
    let common = match (mode, failed) {
        (Parity::Off, _) => None,
        (_, Some(w)) if w == p => None, // parity alone is offline
        (_, Some(w)) => Some(v[w * d..(w + 1) * d].to_vec()),
        (Parity::Mean, None) => {
            let mut sum = vec![T::default(); d];
            for row in v.chunks_exact(d) {
                for (s, &x) in sum.iter_mut().zip(row) {
                    *s += x;
                }
            }
            Some(sum.into_iter().map(|s| T::mean(s, p)).collect())
        }
        _ => None,
    };
    let residuals = v
        .chunks_exact(d)
        .enumerate()
        .filter(|(w, _)| Some(*w) != failed)
        .map(|(w, row)| {
            (
                w,
                match &common {
                    Some(a) => row.iter().zip(a).map(|(&x, &y)| x - y).collect(),
                    None => row.to_vec(),
                },
            )
        })
        .collect();
    Plan { common, residuals }
}

fn norm_candidates<T: Scalar>(lists: &[&List<T>], plan: &Plan<T>, base: &[i64]) -> Vec<usize> {
    let mut bounds: Vec<_> = base.iter().map(|&x| (x, x)).collect();
    for (w, q) in &plan.residuals {
        let norm = i64::from(T::norm(q));
        let mut offset = 0;
        for list in lists {
            let n = list.ids.len();
            for ((l, u), &r) in bounds[offset..offset + n]
                .iter_mut()
                .zip(&list.norms[w * n..(w + 1) * n])
            {
                let delta = i64::from(r) * norm;
                *l -= delta;
                *u += delta;
            }
            offset += n;
        }
    }
    interval::survivors(&bounds)
}

// Only the integer implementation admits a pruning certificate.
pub(super) trait Certificate: Scalar {
    fn shortlist(
        lists: &[&List<Self>],
        plan: &Plan<Self>,
        base: &[Self::Score],
        parts: &[Vec<Self::Score>],
        pruning: Pruning,
    ) -> (Vec<usize>, usize);
}
impl Certificate for i16 {
    fn shortlist(
        lists: &[&List<Self>],
        plan: &Plan<Self>,
        base: &[i64],
        parts: &[Vec<i64>],
        pruning: Pruning,
    ) -> (Vec<usize>, usize) {
        match pruning {
            Pruning::Norm => (norm_candidates(lists, plan, base), 0),
            Pruning::Bits(b) => interval::compressed(base, parts, b),
            Pruning::Off => unreachable!(),
        }
    }
}
impl Certificate for f32 {
    fn shortlist(
        _: &[&List<Self>],
        _: &Plan<Self>,
        _: &[f32],
        _: &[Vec<f32>],
        _: Pruning,
    ) -> (Vec<usize>, usize) {
        unreachable!()
    }
}

pub(super) fn dimensions<T: Certificate>(
    lists: &[&List<T>],
    q: &[T],
    p: usize,
    axes: &[Axis],
    cfg: &Config,
    failed: Option<usize>,
) -> (Hits<T::Score>, Stats) {
    let d = D / p;
    let plan = plan(q, axes, p, cfg.parity, failed);
    let ids: Vec<_> = lists.iter().flat_map(|l| l.ids.iter().copied()).collect();
    let n = ids.len();
    let active = plan.residuals.len();
    let mut stats = Stats {
        rounds: 1,
        scans: vec![0; p],
        request: active * (40 + d * size_of::<T>() + 4 * lists.len()),
        initial: 12 * active,
        ..Stats::default()
    };
    let mut base = vec![T::Score::default(); n];
    if let Some(a) = &plan.common {
        stats.coordinator_macs = n * d;
        for (s, row) in base
            .iter_mut()
            .zip(lists.iter().flat_map(|l| l.parity.chunks_exact(d)))
        {
            *s = T::dot(row, a);
        }
    }
    let norm = cfg.pruning == Pruning::Norm;
    let scan = |&(w, ref v): &(usize, Vec<T>)| {
        lists
            .iter()
            .flat_map(|l| {
                let len = l.ids.len() * d;
                l.rows[w * len..(w + 1) * len].chunks_exact(d)
            })
            .map(|row| T::dot(row, v))
            .collect::<Vec<_>>()
    };
    let parts = if norm {
        vec![]
    } else {
        plan.residuals.par_iter().map(scan).collect::<Vec<_>>()
    };
    let mut best = Vec::with_capacity(K);
    if cfg.pruning == Pruning::Off {
        stats.initial += n * active * size_of::<T::Score>();
        for worker in parts {
            for (s, x) in base.iter_mut().zip(worker) {
                *s += x;
            }
        }
        for (id, s) in ids.into_iter().zip(base) {
            insert(&mut best, id, s)
        }
    } else {
        let (keep, bytes) = T::shortlist(lists, &plan, &base, &parts, cfg.pruning);
        stats.initial += bytes;
        stats.refined = keep.len();
        stats.rounds = if norm { 1 } else { 2 };
        // u32 positions in the shared scan order, then one exact score per worker.
        stats.refinement =
            active * (keep.len() * (4 + size_of::<T::Score>()) + if norm { 0 } else { 52 });
        let mut exact: Vec<_> = keep.iter().map(|&i| base[i]).collect();
        for (j, (w, v)) in plan.residuals.iter().enumerate() {
            let (mut start, mut li) = (0, 0);
            for (&i, s) in keep.iter().zip(&mut exact) {
                if norm {
                    while i >= start + lists[li].ids.len() {
                        start += lists[li].ids.len();
                        li += 1;
                    }
                    let list = lists[li];
                    let pos = (w * list.ids.len() + i - start) * d;
                    *s += T::dot(&list.rows[pos..pos + d], v);
                } else {
                    *s += parts[j][i];
                }
            }
        }
        for (i, s) in keep.into_iter().zip(exact) {
            insert(&mut best, ids[i], s);
        }
    }
    for (w, _) in plan.residuals {
        stats.scans[w] = if norm { stats.refined } else { n };
    }
    (best, stats)
}

#[cfg(test)]
mod tests {
    use super::super::layout;
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn fixture() -> (Vec<List<i16>>, Vec<i16>) {
        let mut rng = StdRng::seed_from_u64(9);
        let mut random = || rng.gen_range(-4095..=4095);
        let lists = [19, 23, 3]
            .into_iter()
            .enumerate()
            .map(|(j, n)| List {
                owner: j % 2,
                ids: (0..n as i64).rev().map(|i| j as i64 * 100 + i).collect(),
                rows: (0..n * D).map(|_| random()).collect(),
                parity: vec![],
                norms: vec![],
            })
            .collect();
        (lists, (0..D).map(|_| random()).collect())
    }

    #[test]
    fn document_stripes_including_short_tails_recover_each_failure() {
        for p in [2, 4, 8] {
            let (mut data, q) = fixture();
            for l in &mut data {
                stripe_parity(l, p);
            }
            let lists = data.iter().collect::<Vec<_>>();
            let expected = reference(&lists, &q);
            for method in [Method::Documents, Method::Striped, Method::Protected] {
                let (top, s) = documents(&lists, &q, p, method, None);
                assert_eq!(top, expected);
                assert_eq!(s.scans.iter().sum::<usize>(), 45);
            }
            for failed in 0..=p {
                let (top, s) = documents(&lists, &q, p, Method::Protected, Some(failed));
                assert_eq!(top, expected);
                if failed < p {
                    assert_eq!(s.scans[failed], 0);
                }
            }
            let (top, _) = documents(&lists, &q, p, Method::Documents, Some(0));
            assert!(top.iter().all(|&(id, _)| (100..200).contains(&id)));
        }
    }

    #[test]
    fn certificates_and_signed_repacking_match_full_scores_after_each_failure() {
        for p in [2, 4, 8] {
            let (mut data, q) = fixture();
            let expected = reference(&data.iter().collect::<Vec<_>>(), &q);
            let from = layout::build(&[], p, "contiguous");
            let mut axes = layout::build(&[], p, "random");
            for a in axes.iter_mut().step_by(3) {
                a.sign = -1;
            }
            for l in &mut data {
                split(l, p, None, &from, false);
                split(l, p, Some(&from), &axes, true);
            }
            let lists = data.iter().collect::<Vec<_>>();
            for mode in [Parity::Recovery, Parity::Mean] {
                for pruning in [
                    Pruning::Off,
                    Pruning::Norm,
                    Pruning::Bits(2),
                    Pruning::Bits(4),
                    Pruning::Bits(8),
                ] {
                    let cfg = Config::dimension("random", mode, pruning);
                    for failed in std::iter::once(None).chain((0..=p).map(Some)) {
                        let (top, s) = dimensions(&lists, &q, p, &axes, &cfg, failed);
                        assert_eq!(top, expected);
                        if let Some(w) = failed.filter(|&f| f < p) {
                            assert_eq!(s.scans[w], 0);
                        }
                        if failed == Some(p) {
                            assert_eq!(s.coordinator_macs, 0);
                        }
                        if matches!(pruning, Pruning::Bits(_)) {
                            assert_eq!(s.rounds, 2);
                            assert_eq!(
                                s.refinement,
                                (p - usize::from(failed.is_some_and(|f| f < p)))
                                    * (52 + 12 * s.refined)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unprotected_loss_and_wide_integer_accumulation() {
        let p = 8;
        let axes = layout::build(&[], p, "contiguous");
        let mut list = List {
            owner: 0,
            ids: (0..12).rev().collect(),
            rows: vec![4095i16; 12 * D],
            parity: vec![],
            norms: vec![],
        };
        let q = vec![4095i16; D];
        let expected = reference(&[&list], &q);
        assert_eq!(expected[0], (0, 4095i64.pow(2) * D as i64));
        split(&mut list, p, None, &axes, true);
        assert!(list.parity.iter().all(|&x| x == 32760));
        let cfg = Config::dimension("contiguous", Parity::Off, Pruning::Off);
        let (incomplete, _) = dimensions(&[&list], &q, p, &axes, &cfg, Some(0));
        assert_eq!(incomplete[0].1, expected[0].1 * 7 / 8);
        let cfg = Config::dimension("contiguous", Parity::Mean, Pruning::Bits(2));
        let (hits, s) = dimensions(&[&list], &q, p, &axes, &cfg, Some(0));
        assert_eq!(hits, expected);
        assert_eq!(s.refined, 12);
    }
}

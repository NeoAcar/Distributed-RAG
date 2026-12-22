//! Projection bounds and query-local calibration for eight 48D workers.
use super::*;
const LIMIT: usize = 150;
const HIDE: usize = 100;
type Vector = [f32; D];
type Parts = [f32; P];
type Projected = [[f32; 2]; P];
type Query = super::super::super::input::Query;
#[derive(Clone, Copy, Default)]
struct Candidate {
    score: [Option<f32>; P],
    prefix: [Option<f32>; P],
}
struct Replies {
    docs: BTreeMap<i64, Candidate>,
    cut: Parts,
    early: Parts,
}
fn load(input: &Input) -> Result<Vec<Replies>> {
    let raw = fs::read("artifacts/replies-rotation.bin")?;
    let stride = 8 * DEPTH * P;
    ensure!(
        raw.len() == input.queries.len() * stride,
        "Wrong rotation file size"
    );
    Ok(raw
        .par_chunks_exact(stride)
        .map(|row| {
            let mut docs = BTreeMap::<i64, Candidate>::new();
            let mut cut = [0.; P];
            let mut early = [0.; P];
            for (w, worker) in row.as_chunks::<{ DEPTH * 8 }>().0.iter().enumerate() {
                for (i, pair) in worker.as_chunks::<8>().0[..LIMIT].iter().enumerate() {
                    let id = u32::from_le_bytes(pair[..4].try_into().unwrap()) as i64;
                    let score = f32::from_le_bytes(pair[4..].try_into().unwrap());
                    let doc = docs.entry(id).or_default();
                    assert!(score <= cut[w] && doc.score[w].is_none());
                    doc.score[w] = Some(score);
                    cut[w] = score;
                    if i < HIDE {
                        doc.prefix[w] = Some(score);
                        early[w] = score;
                    }
                }
            }
            Replies { docs, cut, early }
        })
        .collect())
}
fn project(x: &Vector, center: &Vector) -> Projected {
    let slices = x.as_chunks::<W>().0;
    let axes = center.as_chunks::<W>().0;
    std::array::from_fn(|w| {
        let v = &slices[w];
        let axis = &axes[w];
        let length = dot(axis, axis).sqrt();
        let a = if length > 0. {
            dot(v, axis) / length
        } else {
            v[0]
        };
        [a, (dot(v, v) - a * a).max(0.).sqrt()]
    })
}
fn prepare(data: &Path, input: &Input) -> Result<(Vec<Vector>, Vec<Vector>, Transform)> {
    let t = rotation(data, input)?;
    let router = crate::index::Router::load(Path::new("artifacts/spherical-ivf"))?;
    let centers = router
        .centers
        .par_chunks_exact(D)
        .map(|r| t.apply(r))
        .collect();
    let queries = input
        .queries
        .par_iter()
        .map(|q| t.apply(&q.vector))
        .collect();
    Ok((centers, queries, t))
}
// Only materialize metadata for evaluated candidates in this offline cache.
// Store exact partial scores separately for post-ranking error measurement.
pub(crate) fn scan(data: &Path, input: &Input) -> Result<()> {
    let replies = load(input)?;
    let (axes, queries, t) = prepare(data, input)?;
    let mut jobs: Vec<_> = replies
        .iter()
        .enumerate()
        .flat_map(|(i, r)| r.docs.keys().map(move |&id| (id as usize, i)))
        .collect();
    jobs.par_sort_unstable();
    let mut cache = vec![([[0.; 2]; P], [0.; P]); jobs.len()];
    let mut cursor = 0;
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 50) {
            eprintln!("Projection block {}", start / crate::full::BLOCK + 1);
        }
        let end = cursor + jobs[cursor..].partition_point(|&(id, _)| id < start + labels.len());
        cache[cursor..end]
            .par_iter_mut()
            .zip(&jobs[cursor..end])
            .for_each(|(entry, &(id, i))| {
                let row = id - start;
                let x = t.apply(&rows.as_chunks::<D>().0[row]);
                entry.0 = project(&x, &axes[labels[row]]);
                entry.1 = std::array::from_fn(|w| {
                    let d = &x.as_chunks::<W>().0[w];
                    let q = &queries[i].as_chunks::<W>().0[w];
                    dot(q, d) - 0.5 * (dot(d, d) + dot(q, q))
                });
            });
        cursor = end;
    })?;
    ensure!(cursor == jobs.len(), "Invalid document IDs");
    let mut order: Vec<_> = (0..jobs.len()).collect();
    order.par_sort_unstable_by_key(|&k| (jobs[k].1, jobs[k].0));
    let mut out = BufWriter::new(io::stdout().lock());
    for k in order {
        let (id, i) = jobs[k];
        out.write_all(&(i as u32).to_le_bytes())?;
        out.write_all(&(id as u32).to_le_bytes())?;
        for x in cache[k].0.iter().flatten().chain(&cache[k].1) {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

type Values = [f64; P];
type Observed = [Option<f32>; P];
const MODELS: usize = 3;
const METHODS: [&str; 13] = [
    "distance_censored",
    "distance_bias",
    "distance_exposure",
    "distance_band",
    "projection",
    "projection_bias",
    "projection_exposure",
    "projection_band",
    "projection_shift",
    "projection_shift_bias",
    "projection_shift_exposure",
    "projection_shift_band",
    "distance_clipped",
];
#[derive(Clone, Copy)]
struct Axis {
    center: Values,
    radius: Values,
}
impl Axis {
    fn new(query: Projected, doc: Projected) -> Self {
        let mut center = [0.; P];
        let mut radius = [0.; P];
        for i in 0..P {
            let [a, b] = query[i].map(f64::from);
            let [x, y] = doc[i].map(f64::from);
            center[i] = -0.5 * ((a - x).powi(2) + b * b + y * y);
            radius[i] = b * y;
        }
        Self { center, radius }
    }
    fn bounds(&self, w: usize, cut: f32) -> (f64, f64) {
        let hi = (self.center[w] + self.radius[w]).min(cut as f64);
        ((self.center[w] - self.radius[w]).min(hi), hi)
    }
}
// The cosine of two independent isotropic 47D residuals has (z+1)/2
// distributed as Beta(23,23). Divide the incomplete first moment by the
// CDF using its positive binomial expansion, avoiding cancellation at -1.
fn cap_mean(t: f64) -> f64 {
    if t <= -1. {
        return -1.;
    }
    if t >= 1. {
        return 0.;
    }
    let x = (1. + t) * 0.5;
    let odds = x / (1. - x);
    let mut ratio = 1.;
    for j in (24..=45).rev() {
        ratio = 1. + ratio * (46 - j) as f64 / j as f64 * odds;
    }
    -(1. - x) / ratio
}
struct Caps(Vec<f64>);
impl Caps {
    fn new() -> Self {
        Self(
            (0..=16384)
                .map(|i| cap_mean(i as f64 / 8192. - 1.))
                .collect(),
        )
    }
    fn mean(&self, t: f64) -> f64 {
        if t <= -1. {
            return -1.;
        }
        if t >= 1. {
            return 0.;
        }
        let pos = (1. + t) * 8192.;
        let i = (pos as usize).min(16383);
        self.0[i] + (pos - i as f64) * (self.0[i + 1] - self.0[i])
    }
}
fn predict(s: &Observed, cut: &Parts, a: &Axis, caps: &Caps) -> [Values; MODELS] {
    let dist_scale = cut.map(|x| f64::from(x).abs().max(1e-8) * (2. / W as f64).sqrt());
    let distance = local_kmeans::common_estimates(s, cut, &dist_scale);
    let projection = std::array::from_fn(|w| {
        let (lo, hi) = a.bounds(w, cut[w]);
        let b = a.radius[w];
        let t = (hi - a.center[w]) / b.max(1e-12);
        (a.center[w] + b * caps.mean(t)).clamp(lo, hi)
    });
    // Condition a normal approximation to the angular model on the other
    // observed blocks of this document via the existing censored shift.
    let sigma = a.radius.map(|b| b.max(1e-8) / ((W - 1) as f64).sqrt());
    let mut shift = local_kmeans::anchored_estimates(s, cut, &sigma, &a.center);
    for w in 0..P {
        let (lo, hi) = a.bounds(w, cut[w]);
        shift[w] = shift[w].clamp(lo, hi);
    }
    [distance, projection, shift]
}
#[derive(Default)]
struct Correction {
    bias: [Values; MODELS],
    exposure: [Values; MODELS],
    band: [Values; MODELS],
    revealed: [usize; P],
}
impl Correction {
    fn observe(&mut self, doc: &Candidate, early: &Parts, cut: &Parts, a: &Axis, caps: &Caps) {
        if doc.prefix.iter().all(Option::is_none) {
            return;
        }
        let estimates = predict(&doc.prefix, early, a, caps);
        for w in 0..P {
            if doc.prefix[w].is_some() {
                continue;
            }
            let actual = doc.score[w];
            self.revealed[w] += usize::from(actual.is_some());
            let gap = f64::from(early[w]) - f64::from(actual.unwrap_or(cut[w]));
            for (m, estimate) in estimates.iter().enumerate() {
                if let Some(value) = actual {
                    self.bias[m][w] += f64::from(value) - estimate[w];
                }
                // A still-missing score reveals only a lower bound on the
                // gap. Count that exposure in the censored exponential MLE.
                let mean = (f64::from(early[w]) - estimate[w]).max(1e-10);
                self.exposure[m][w] += gap / mean;
                if actual.is_some() {
                    // For an exponential gap with mean d, the mean conditional
                    // on observing the gap inside [0,h] is d-h/expm1(h/d).
                    let h = f64::from(early[w]) - f64::from(cut[w]);
                    let conditional = if h == 0. {
                        0.
                    } else {
                        mean - h / (h / mean).exp_m1()
                    };
                    self.band[m][w] += conditional - gap;
                }
            }
        }
    }
    fn apply(&self, m: usize, w: usize, x: f64, lo: f64, hi: f64) -> [f64; 4] {
        let n = self.revealed[w] as f64;
        if n == 0. {
            return [x; 4];
        }
        [
            x,
            (x + self.bias[m][w] / n).clamp(lo, hi),
            (hi - (hi - x) * self.exposure[m][w] / n).clamp(lo, hi),
            (x + self.band[m][w] / n).clamp(lo, hi),
        ]
    }
}
const RECORD: usize = 8 + P * 12;
fn unpack(record: &[u8], i: usize, id: i64) -> (Projected, Parts) {
    let u = |a: usize| u32::from_le_bytes(record[4 * a..4 * a + 4].try_into().unwrap());
    assert_eq!(u(0) as usize, i);
    assert_eq!(i64::from(u(1)), id);
    let f = |a| f32::from_bits(u(a));
    (
        std::array::from_fn(|w| [f(2 + 2 * w), f(3 + 2 * w)]),
        std::array::from_fn(|w| f(2 + 2 * P + w)),
    )
}

#[derive(Default)]
struct Audit {
    bias: [f64; METHODS.len()],
    absolute: [f64; METHODS.len()],
    count: usize,
    tighter: usize,
}
impl Audit {
    fn add(&mut self, truth: f32, values: &[f64; METHODS.len()], tighter: bool) {
        self.count += 1;
        self.tighter += usize::from(tighter);
        for (m, v) in values.iter().enumerate() {
            let error = v - f64::from(truth);
            self.bias[m] += error;
            self.absolute[m] += error.abs();
        }
    }
}
struct Row {
    metrics: [Quality; METHODS.len()],
    all: Audit,
    top: Audit,
    revealed: usize,
    fallback: usize,
}
struct Example<'a> {
    id: i64,
    doc: &'a Candidate,
    axis: Axis,
    truth: Parts,
}
fn rank_query(replies: &Replies, candidates: &[Example], caps: &Caps, q: &Query) -> Row {
    let mut correction = Correction::default();
    for x in candidates {
        correction.observe(x.doc, &replies.early, &replies.cut, &x.axis, caps);
    }
    let mut lists: [Vec<Hit>; METHODS.len()] = Default::default();
    let mut all = Audit::default();
    let mut top = Audit::default();
    let exact = &q.exact[..K];
    let mut covered = 0;
    for x in candidates {
        let is_top = exact.contains(&x.id);
        covered += usize::from(is_top);
        let s = &x.doc.score;
        let a = &x.axis;
        let mut sums = [0f32; METHODS.len()];
        let predictions = predict(s, &replies.cut, a, caps);
        for w in 0..P {
            let cutoff = replies.cut[w];
            let truth = x.truth[w];
            assert!((truth as f64 - a.center[w]).abs() <= a.radius[w] + 1e-6);
            if let Some(v) = s[w] {
                assert!((truth - v).abs() < 1e-6);
                for sum in &mut sums {
                    *sum += v;
                }
                continue;
            }
            assert!(truth <= cutoff + 1e-6);
            let (lo, hi) = a.bounds(w, cutoff);
            let mut values = [0.; METHODS.len()];
            for (m, row) in predictions.iter().enumerate() {
                let bounds = if m == 0 {
                    (-2., f64::from(cutoff))
                } else {
                    (lo, hi)
                };
                values[m * 4..m * 4 + 4]
                    .copy_from_slice(&correction.apply(m, w, row[w], bounds.0, bounds.1));
            }
            values[4 * MODELS] = predictions[0][w].clamp(lo, hi);
            for (sum, v) in sums.iter_mut().zip(values) {
                assert!(v.is_finite() && v <= cutoff as f64 + 1e-8);
                *sum += v as f32;
            }
            let tighter = hi < cutoff as f64 - 1e-7;
            all.add(truth, &values, tighter);
            if is_top {
                top.add(truth, &values, tighter);
            }
        }
        for (list, score) in lists.iter_mut().zip(sums) {
            insert(list, Hit { id: x.id, score });
        }
    }
    Row {
        all,
        top,
        revealed: correction.revealed.iter().sum(),
        fallback: correction.revealed.iter().filter(|&&n| n == 0).count(),
        metrics: lists.map(|l| Quality {
            coverage: covered as f64 / K as f64,
            overlap: l.iter().filter(|h| exact.contains(&h.id)).count() as f64 / K as f64,
            recall: l.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                / q.relevant.len() as f64,
            ..Default::default()
        }),
    }
}

pub(crate) fn study(data: &Path, input: &Input) -> Result<()> {
    let replies = load(input)?;
    let (axes, queries, _) = prepare(data, input)?;
    let cache = fs::read("artifacts/score-projection.bin")?;
    let mut offsets = vec![0];
    for r in &replies {
        offsets.push(offsets.last().unwrap() + r.docs.len() * RECORD);
    }
    ensure!(
        cache.len() == *offsets.last().unwrap(),
        "Wrong projection cache size"
    );
    let caps = Caps::new();
    let rows: Vec<_> = replies
        .par_iter()
        .enumerate()
        .map(|(i, r)| {
            let q = &input.queries[i];
            let mut qp = vec![None; axes.len()];
            for &j in &q.lists {
                qp[j] = Some(project(&queries[i], &axes[j]));
            }
            let candidates: Vec<_> = r
                .docs
                .iter()
                .zip(cache[offsets[i]..offsets[i + 1]].as_chunks::<RECORD>().0)
                .map(|((&id, doc), record)| {
                    let (metadata, truth) = unpack(record, i, id);
                    let query = qp[input.assignments[id as usize]].expect("Incorrect route");
                    Example {
                        id,
                        doc,
                        axis: Axis::new(query, metadata),
                        truth,
                    }
                })
                .collect();
            rank_query(r, &candidates, &caps, q)
        })
        .collect();
    let n = rows.len() as f64;
    let base: Vec<_> = rows.iter().map(|r| r.metrics[0]).collect();
    for (m, method) in METHODS.iter().enumerate() {
        let col: Vec<_> = rows.iter().map(|r| r.metrics[m]).collect();
        let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / n;
        let audit = |f: fn(&Row) -> &Audit| {
            let count = rows.iter().map(|r| f(r).count).sum::<usize>();
            let total = |g: fn(&Audit) -> usize| rows.iter().map(|r| g(f(r))).sum::<usize>();
            json!({"count":count,"tighter":total(|a|a.tighter),
                "bias":rows.iter().map(|r|f(r).bias[m]).sum::<f64>()/count as f64,
                "mae":rows.iter().map(|r|f(r).absolute[m]).sum::<f64>()/count as f64})
        };
        println!(
            "{}",
            json!({
                "method":method,"queries":rows.len(),"workers":P,"parts":P,"limit":LIMIT,"prefix":HIDE,
                "probes":input.queries[0].lists.len(),"global_k":input.counts.len(),
                "bytes":P*(52+4*W+4*input.queries[0].lists.len()+8*LIMIT),
                "extra_projection_bytes":if m<4{0}else{input.assignments.len()*P*8},
                "coverage":avg(|q|q.coverage),"overlap":avg(|q|q.overlap),"recall":avg(|q|q.recall),
                "calibration_pairs":rows.iter().map(|r|r.revealed).sum::<usize>(),
                "uncalibrated_workers":rows.iter().map(|r|r.fallback).sum::<usize>(),
                "all_missing":audit(|r|&r.all),"top_missing":audit(|r|&r.top),
                "vs_distance":{"overlap":paired(&col,&base,|q|q.overlap),"recall":paired(&col,&base,|q|q.recall)}
            })
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cap_mean_matches_half_sphere_and_extremes() {
        let caps = Caps::new();
        // At zero the magnitude is binomial(46,23) / 2^46.
        let expected = (1..=23).fold(1., |r, i| r * (23 + i) as f64 / i as f64) / 2f64.powi(46);
        assert!((caps.mean(0.) + expected).abs() < 1e-12);
        assert_eq!(caps.mean(-1.), -1.);
        assert_eq!(caps.mean(1.), 0.);
        for i in -100..100 {
            let t = i as f64 / 100.;
            assert!((caps.mean(t) - cap_mean(t)).abs() < 1e-7);
            assert!(caps.mean(t) <= t + 1e-12 && caps.mean(t) >= -1.);
        }
    }
    #[test]
    fn identical_prefix_produces_identical_predictions_without_revealed_hits() {
        let a = Axis {
            center: [-0.1; P],
            radius: [0.09; P],
        };
        let mut c = Candidate::default();
        let mut correction = Correction::default();
        c.score[0] = Some(-0.01);
        correction.observe(&c, &[-0.02; P], &[-0.03; P], &a, &Caps::new());
        assert_eq!(correction.revealed, [0; P]);
        c.prefix = c.score;
        c.score[1] = Some(-0.025);
        correction.observe(&c, &[-0.02; P], &[-0.03; P], &a, &Caps::new());
        assert_eq!(correction.revealed, [0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(correction.apply(0, 0, -0.04, -2., -0.03), [-0.04; 4]);
        assert!(correction
            .apply(0, 1, -0.04, -2., -0.03)
            .iter()
            .all(|&x| x <= -0.03));
    }
    #[test]
    fn axial_decomposition_bounds_hold_for_parallel_and_perpendicular_residuals() {
        let mut axis = [0.; D];
        let mut q = [0.; D];
        let mut d = [0.; D];
        for w in 0..P {
            axis[w * W] = 1.;
            q[w * W] = 0.2;
            d[w * W] = 0.1;
            q[w * W + 1] = 0.25;
            d[w * W + 1 + w % 2] = 0.15;
        }
        let a = Axis::new(project(&q, &axis), project(&d, &axis));
        for w in 0..P {
            let (lo, hi) = a.bounds(w, 0.);
            let real: f64 = q[w * W..(w + 1) * W]
                .iter()
                .zip(&d[w * W..(w + 1) * W])
                .map(|(v, u)| -0.5 * (*v as f64 - *u as f64).powi(2))
                .sum();
            assert!(lo - 1e-7 <= real && real <= hi + 1e-7);
            if w % 2 == 0 {
                assert!((hi - real).abs() < 1e-7);
            }
        }
    }
}

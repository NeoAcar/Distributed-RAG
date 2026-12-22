//! Offline exact-score diagnostics for the already selected candidate union.
use super::*;

#[derive(Clone, Copy, Default)]
struct Error {
    n: u64,
    signed: f64,
    absolute: f64,
    squared: f64,
    over: u64,
    under: u64,
}
impl Error {
    fn add(&mut self, error: f64) {
        self.n += 1;
        self.signed += error;
        self.absolute += error.abs();
        self.squared += error * error;
        self.over += u64::from(error > 1e-6);
        self.under += u64::from(error < -1e-6);
    }
    fn merge(&mut self, other: Self) {
        self.n += other.n;
        self.signed += other.signed;
        self.absolute += other.absolute;
        self.squared += other.squared;
        self.over += other.over;
        self.under += other.under;
    }
    fn report(self) -> Value {
        let n = self.n as f64;
        json!({"n":self.n,"bias":self.signed/n,"mae":self.absolute/n,"rmse":(self.squared/n).sqrt(),
            "over_fraction":self.over as f64/n,"under_fraction":self.under as f64/n})
    }
}
#[derive(Clone, Copy, Default)]
struct Stats {
    partial: Error,
    document: Error,
    by_missing: [Error; P],
    complete: u64,
}
impl Stats {
    fn merge(&mut self, other: Self) {
        self.partial.merge(other.partial);
        self.document.merge(other.document);
        for (a, b) in self.by_missing.iter_mut().zip(other.by_missing) {
            a.merge(b);
        }
        self.complete += other.complete;
    }
}
const COHORTS: [&str; 4] = ["exact_top10", "other", "labeled_relevant", "unlabeled"];
struct Truth {
    ids: Vec<(i64, [f32; P])>,
    cursor: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run<T: ClusterId>(
    data: &Path,
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    tags: &[[T; P]],
    residuals: &[[f32; P]],
    radii: &[Vec<f32>],
    counts: &[Vec<usize>],
) -> Result<()> {
    let k = centers[0].len();
    let mut truth: Vec<_> = states
        .par_iter_mut()
        .map(|s| {
            let mut ids = Vec::new();
            for w in &mut s.workers {
                w.finish();
                ids.extend(w.0.iter().map(|h| (h.id, [0.; P])));
            }
            ids.sort_unstable_by_key(|r| r.0);
            ids.dedup_by_key(|r| r.0);
            Truth { ids, cursor: 0 }
        })
        .collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!("{} oracle block {}", t.name, start / crate::full::BLOCK + 1);
        }
        let matrix: Vec<_> = rows.par_chunks(D).map(|r| t.apply(r)).collect();
        truth
            .par_iter_mut()
            .zip(states.par_iter())
            .for_each(|(truth, s)| {
                let end = truth.cursor
                    + truth.ids[truth.cursor..]
                        .partition_point(|(id, _)| (*id as usize) < start + labels.len());
                for (id, score) in &mut truth.ids[truth.cursor..end] {
                    let row = &matrix[*id as usize - start];
                    for (w, v) in s.q.as_chunks::<W>().0.iter().enumerate() {
                        score[w] = dot(v, &row.as_chunks::<W>().0[w]);
                    }
                }
                truth.cursor = end;
            });
    })?;
    ensure!(
        truth.iter().all(|r| r.cursor == r.ids.len()),
        "Oracle must cover all candidates"
    );
    let nstats = LIMITS.len() * METHODS.len() * COHORTS.len();
    let results: Vec<Vec<Stats>> = states
        .par_iter()
        .zip(&input.queries)
        .zip(&truth)
        .map(|((s, q), truth)| {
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
            let mut out = vec![Stats::default(); nstats];
            for (li, limit) in LIMITS.into_iter().enumerate() {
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
                for (id, seen) in observed {
                    let true_scores =
                        &truth.ids[truth.ids.binary_search_by_key(&id, |r| r.0).unwrap()].1;
                    let r = id as usize;
                    let groups = [
                        usize::from(!q.exact[..K].contains(&id)),
                        2 + usize::from(!q.relevant.contains(&id)),
                    ];
                    let missing = seen.iter().filter(|x| x.is_none()).count();
                    let mut sums = [0f64; METHODS.len()];
                    for w in 0..P {
                        if let Some(x) = seen[w] {
                            assert!(
                                (x - true_scores[w]).abs() < 1e-6,
                                "Different scoring kernel"
                            );
                            continue;
                        }
                        let c = tags[r][w].index();
                        let mean = cs[w][c];
                        let values = [
                            cutoff[w],
                            mean,
                            mean + qnorm[w] * radii[w][c] + 0.00001,
                            mean + qnorm[w] * residuals[r][w] + 0.00001,
                            (totals[w][c] / remaining[w][c] as f64) as f32,
                        ];
                        for (m, v) in values.into_iter().enumerate() {
                            let e = v.min(cutoff[w]) as f64 - true_scores[w] as f64;
                            sums[m] += e;
                            for g in groups {
                                out[(li * METHODS.len() + m) * COHORTS.len() + g]
                                    .partial
                                    .add(e);
                            }
                        }
                    }
                    for (m, e) in sums.into_iter().enumerate() {
                        for g in groups {
                            let stat = &mut out[(li * METHODS.len() + m) * COHORTS.len() + g];
                            if missing == 0 {
                                stat.complete += 1;
                            } else {
                                stat.document.add(e);
                                stat.by_missing[missing - 1].add(e);
                            }
                        }
                    }
                }
            }
            out
        })
        .collect();
    let mut combined = vec![Stats::default(); nstats];
    for row in results {
        for (a, b) in combined.iter_mut().zip(row) {
            a.merge(b);
        }
    }
    for (i, s) in combined.iter().enumerate() {
        let group = i % COHORTS.len();
        let m = (i / COHORTS.len()) % METHODS.len();
        let l = i / (COHORTS.len() * METHODS.len());
        println!(
            "{}",
            json!({"layout":t.name,"local_k":k,"workers":P,"probes":64,"queries":input.queries.len(),
            "limit":LIMITS[l],"method":METHODS[m],"cohort":COHORTS[group],"partial":s.partial.report(),"document":s.document.report(),
            "complete_documents":s.complete,"by_missing":s.by_missing.map(Error::report)})
        );
    }
    Ok(())
}

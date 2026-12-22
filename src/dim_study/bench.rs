use super::{
    input::{Input, List, Query},
    layout,
    search::{self, Certificate, Hits, Stats},
    Config, Method, Options, Parity, Pruning, Scalar,
};
use crate::{
    full::{D, N},
    index::K,
};
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use rayon::prelude::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{mem::size_of, path::Path, time::Instant};

#[derive(Default)]
struct Measurements {
    times: Vec<f64>,
    overlap: usize,
    recall: f64,
    exact_ids: usize,
    exact_scores: usize,
    changed_fp: usize,
    scanned: usize,
    busiest: usize,
    imbalance: f64,
    stats: Stats,
    digest: Sha256,
    fp_digest: Sha256,
}

fn ids<S>(hits: &Hits<S>) -> Vec<i64> {
    hits.iter().map(|h| h.0).collect()
}

impl Measurements {
    fn record<S: PartialEq>(
        &mut self,
        query: &Query,
        hits: &Hits<S>,
        reference: &Hits<S>,
        fp: &[i64],
        stats: Stats,
        ms: f64,
    ) {
        self.times.push(ms);
        let top = ids(hits);
        for id in &top {
            self.digest.update(id.to_le_bytes());
        }
        for id in fp {
            self.fp_digest.update(id.to_le_bytes());
        }
        self.overlap += top.iter().filter(|id| query.exact.contains(id)).count();
        self.recall += top.iter().filter(|id| query.relevant.contains(id)).count() as f64
            / query.relevant.len() as f64;
        self.exact_ids += usize::from(top == ids(reference));
        self.exact_scores += usize::from(hits == reference);
        self.changed_fp += usize::from(fp != top);
        let max = *stats.scans.iter().max().unwrap();
        let total = stats.scans.iter().sum::<usize>();
        self.scanned += total;
        self.busiest += max;
        if total != 0 {
            self.imbalance += max as f64 * stats.scans.len() as f64 / total as f64;
        }
        self.stats.request += stats.request;
        self.stats.initial += stats.initial;
        self.stats.refinement += stats.refinement;
        self.stats.refined += stats.refined;
        self.stats.coordinator_macs += stats.coordinator_macs;
        self.stats.rounds += stats.rounds;
    }
    fn bytes(&self) -> usize {
        self.stats.request + self.stats.initial + self.stats.refinement
    }
    fn percentile(&self, p: usize) -> f64 {
        self.times[(self.times.len() * p).div_ceil(100) - 1]
    }

    fn report<T: Scalar>(
        &self,
        opts: &Options,
        cfg: &Config,
        failed: Option<usize>,
        healthy: &Self,
        storage: usize,
        parity: usize,
    ) {
        let n = self.times.len() as f64;
        let mean = |x: usize| x as f64 / n;
        let s = &self.stats;
        let failure = match failed {
            None => "none".to_string(),
            Some(w) if w == opts.workers => "parity".to_string(),
            Some(w) => w.to_string(),
        };
        println!(
            "{}",
            json!({
                "workers":opts.workers,"probes":opts.probes,"queries":opts.queries,"repeats":opts.repeats,
                "method":format!("{:?}",cfg.method),"permutation":cfg.permutation,"parity":format!("{:?}",cfg.parity),
                "pruning":format!("{:?}",cfg.pruning),"failed":failure,"precision":T::NAME,
                "overlap_at_10":mean(self.overlap)/K as f64,"recall_at_10":self.recall/n,
                "ordered_recovery":mean(self.exact_ids),"exact_score_and_id_recovery":mean(self.exact_scores),
                "changed_rankings_vs_fp32":self.changed_fp,
                "fp32_reference_sha256":format!("{:x}",self.fp_digest.clone().finalize()),
                "ordered_id_sha256":format!("{:x}",self.digest.clone().finalize()),
                "local_p50_ms":self.percentile(50),"local_p95_ms":self.percentile(95),
                "p95_delta_ms":self.percentile(95)-healthy.percentile(95),
                "modeled_bytes":mean(self.bytes()),"bytes_delta":mean(self.bytes())-mean(healthy.bytes()),
                "request_bytes":mean(s.request),"initial_reply_bytes":mean(s.initial),
                "refinement_bytes":mean(s.refinement),"refined":mean(s.refined),"rounds":mean(s.rounds),
                "worker_rows_total":mean(self.scanned),"busiest_rows":mean(self.busiest),
                "max_to_mean_worker_rows":self.imbalance/n,"coordinator_dot_macs":mean(s.coordinator_macs),
                "primary_bytes":storage,"extra_bytes":parity,"storage_overhead":parity as f64/storage as f64
            })
        );
    }
}

fn selected<'a, T>(corpus: &'a [List<T>], q: &Query) -> Vec<&'a List<T>> {
    q.lists.iter().map(|&j| &corpus[j]).collect()
}

fn measure<T: Certificate>(
    data: &Path,
    input: &Input,
    opts: &Options,
    train: &[f32],
    fp: Option<&[Vec<i64>]>,
) -> Result<Vec<Vec<i64>>> {
    let p = opts.workers;
    eprintln!("Loading and verifying {} rows for {}", N, T::NAME);
    let mut streamed = if opts.fp32 {
        vec![]
    } else {
        vec![Vec::with_capacity(K); opts.queries]
    };
    let mut corpus = input.load::<T>(data, &mut streamed)?;
    let streamed_ids: Vec<Vec<_>> = streamed
        .iter()
        .map(|hits| hits.iter().map(|h| h.id).collect())
        .collect();
    let q: Vec<Vec<_>> = input
        .queries
        .iter()
        .map(|v| v.vector.iter().copied().map(T::convert).collect())
        .collect();
    let reference: Vec<_> = input
        .queries
        .par_iter()
        .zip(&q)
        .map(|(query, v)| search::reference(&selected(&corpus, query), v))
        .collect();
    let baseline: Vec<_> = reference.iter().map(ids).collect();
    let control = fp.unwrap_or(if opts.fp32 { &baseline } else { &streamed_ids });
    let mut previous = None;
    let mut rng = StdRng::seed_from_u64(411);
    // Group by resident layout to bound peak memory, then shuffle the
    // configurations and failure IDs within each query and repetition.
    for name in ["none", "contiguous", "random", "magnitude", "learned"] {
        let mut configs: Vec<_> = opts
            .configs
            .iter()
            .copied()
            .filter(|c| c.permutation == name)
            .collect();
        if T::NAME == "fp32" {
            if opts.configs.len() == 1 {
                for c in &mut configs {
                    c.pruning = Pruning::Off;
                }
            } else {
                configs.retain(|c| c.pruning == Pruning::Off);
            }
        }
        if configs.is_empty() {
            continue;
        }
        eprintln!("{} layout {name}", T::NAME);
        if name == "none" {
            if configs.iter().any(|c| c.method == Method::Protected) {
                corpus
                    .par_iter_mut()
                    .for_each(|l| search::stripe_parity(l, p));
            }
        } else {
            let axes = layout::build(train, p, name);
            let norms = configs.iter().any(|c| c.pruning == Pruning::Norm);
            corpus
                .par_iter_mut()
                .for_each(|l| search::split(l, p, previous.as_deref(), &axes, norms));
            previous = Some(axes);
        }
        let mut jobs = Vec::new();
        for (i, c) in configs.iter().enumerate() {
            for (j, &failure) in opts.failures.iter().enumerate() {
                if failure != Some(p) || c.parity != Parity::Off {
                    jobs.push((i, j));
                }
            }
        }
        let mut metrics: Vec<Vec<_>> = configs
            .iter()
            .map(|_| {
                opts.failures
                    .iter()
                    .map(|_| Measurements::default())
                    .collect()
            })
            .collect();
        for _ in 0..opts.repeats {
            for (a, query) in input.queries.iter().enumerate() {
                let lists = selected(&corpus, query);
                jobs.shuffle(&mut rng);
                for &(i, j) in &jobs {
                    let cfg = &configs[i];
                    let failed = opts.failures[j];
                    let start = Instant::now();
                    let (hits, stats) = if cfg.method == Method::Dimension {
                        search::dimensions(
                            &lists,
                            &q[a],
                            p,
                            previous.as_ref().unwrap(),
                            cfg,
                            failed,
                        )
                    } else {
                        search::documents(&lists, &q[a], p, cfg.method, failed)
                    };
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    if T::NAME == "int16" && (failed.is_none() || cfg.parity != Parity::Off) {
                        ensure!(
                            hits == reference[a],
                            "Integer certification failed on query {a}, {name}, failure {failed:?}"
                        );
                    }
                    metrics[i][j].record(query, &hits, &reference[a], &control[a], stats, ms);
                }
            }
        }
        for (cfg, rows) in configs.iter().zip(&mut metrics) {
            let storage = N * D * size_of::<T>();
            let extra = match (cfg.method, cfg.parity) {
                (_, Parity::Off) => 0,
                (Method::Protected, _) => {
                    input.counts.iter().map(|n| n.div_ceil(p)).sum::<usize>() * D * size_of::<T>()
                }
                _ => storage / p,
            } + if cfg.pruning == Pruning::Norm {
                N * p * 4
            } else {
                0
            };
            for row in rows.iter_mut() {
                row.times.sort_unstable_by(f64::total_cmp);
            }
            for (row, &failed) in rows.iter().zip(&opts.failures) {
                if !row.times.is_empty() {
                    row.report::<T>(opts, cfg, failed, &rows[0], storage, extra);
                }
            }
        }
    }
    Ok(baseline)
}

pub(super) fn run(data: &Path, input: &Input, opts: &Options, train: &[f32]) -> Result<()> {
    let fp = if opts.fp32 {
        Some(measure::<f32>(data, input, opts, train, None)?)
    } else {
        None
    };
    if opts.integer {
        measure::<i16>(data, input, opts, train, fp.as_deref())?;
    }
    Ok(())
}

//! Separate global spherical IVF experiment, preserving the frozen Euclidean index.
use super::{
    input::{spherical_lists, Input},
    queries, single,
};
use crate::{
    full::{assign_spherical, block, BLOCK, D, LISTS, N},
    index::{dot, insert, Hit, Router, K},
    pack,
};
use anyhow::{bail, ensure, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};
const PROBES: [usize; 4] = [4, 16, 64, 128];
const SAMPLE: usize = 131072;
const ITERS: usize = 12;
fn unit(c: &mut [f32]) {
    let n = c.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    assert!(n > 0.);
    for x in c {
        *x = (*x as f64 / n) as f32;
    }
}
fn build(data: &Path, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "Spherical index already exists");
    let tmp = out.with_extension("building");
    fs::create_dir(&tmp)?;
    let old: Value = serde_json::from_slice(&fs::read("results/full-cloud/freeze.json")?)?;
    let fit: Value = serde_json::from_slice(&fs::read("results/full-cloud/fit-8.json")?)?;
    let raw = fs::read(data.join("fit.f32"))?;
    let sample_hash = format!("{:x}", Sha256::digest(&raw));
    ensure!(
        raw.len() == SAMPLE * D * 4 && fit["sample_sha256"] == sample_hash,
        "Wrong sample"
    );
    let x: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    drop(raw);
    let mut centers = x[..LISTS * D].to_vec();
    centers.par_chunks_mut(D).for_each(unit);
    let mut losses = Vec::new();
    for iter in 1..=ITERS {
        let labels = assign_spherical(&x, &centers);
        let mut sums = vec![[0f64; D]; LISTS];
        let mut counts = vec![0; LISTS];
        let mut loss = 0.;
        for (r, &j) in x.as_chunks::<D>().0.iter().zip(&labels) {
            loss += (1. - dot(r, &centers.as_chunks::<D>().0[j])) as f64;
            counts[j] += 1;
            for (a, &b) in sums[j].iter_mut().zip(r) {
                *a += b as f64;
            }
        }
        for (j, c) in centers.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            if counts[j] > 0 {
                for (a, &v) in c.iter_mut().zip(&sums[j]) {
                    *a = (v / counts[j] as f64) as f32;
                }
            } else {
                *c = x.as_chunks::<D>().0[(iter * LISTS + j) % SAMPLE];
            }
            unit(c);
        }
        losses.push(loss);
        eprintln!("Global spherical Lloyd {iter}/{ITERS}, loss {loss:.3}");
    }
    let mut counts = vec![0; LISTS];
    let mut labels = BufWriter::new(fs::File::create_new(tmp.join("assign.u16"))?);
    let mut vector_hash = Sha256::new();
    let mut label_hash = Sha256::new();
    for i in (0..N).step_by(BLOCK) {
        if i.is_multiple_of(BLOCK * 10) {
            eprintln!("Global spherical assignment block {}", i / BLOCK + 1);
        }
        let rows = block(data, i)?;
        vector_hash.update(bytemuck::cast_slice::<f32, u8>(&rows));
        let ids = assign_spherical(&rows, &centers);
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for j in ids {
            counts[j] += 1;
            bytes.extend((j as u16).to_le_bytes());
        }
        labels.write_all(&bytes)?;
        label_hash.update(&bytes);
    }
    labels.flush()?;
    let vh = format!("{:x}", vector_hash.finalize());
    ensure!(
        old["vector_sha256"] == vh && counts.iter().sum::<usize>() == N,
        "Corpus changed"
    );
    let ch = format!(
        "{:x}",
        Sha256::digest(bytemuck::cast_slice::<f32, u8>(&centers))
    );
    let lh = format!("{:x}", label_hash.finalize());
    let version = format!("{:x}", Sha256::digest(format!("spherical:{ch}:{lh}")));
    pack::manifest(&tmp, &centers, D, &counts, 1, &version)?;
    let freeze = json!({"metric":"spherical_cosine","rows":N,"dimensions":D,"nlist":LISTS,"vector_sha256":vh,"labels_sha256":lh,
        "centers_f32_sha256":ch,"sample_sha256":sample_hash,"sample":SAMPLE,"iterations":ITERS,"init":"first_1024_of_frozen_random_sample","training_loss":losses,
        "min_list":counts.iter().min(),"max_list":counts.iter().max()});
    fs::write(tmp.join("freeze.json"), serde_json::to_vec_pretty(&freeze)?)?;
    fs::rename(tmp, out)?;
    println!("{}", freeze);
    Ok(())
}
// Every exact full-score result is independent of whether complete lists or
// disjoint rows are owned by workers. Compute scan and message models separately.
fn baselines(
    data: &Path,
    input: &Input,
    path: &Path,
    spherical: bool,
    depths: &[usize; 4],
) -> Result<()> {
    let nlist = input.counts.len();
    let max_probe = *depths.iter().max().unwrap();
    let metric = if spherical { "spherical" } else { "euclidean" };
    let router = Router::load(path)?;
    let routes: Vec<Vec<_>> = input
        .queries
        .iter()
        .map(|q| {
            if spherical {
                spherical_lists(&router, &q.vector, max_probe)
            } else {
                let mut near: Vec<_> = router
                    .centers
                    .as_chunks::<D>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(j, c)| (dot(c, c) - 2. * dot(c, &q.vector), j))
                    .collect();
                near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                near.truncate(max_probe);
                near.into_iter()
                    .filter_map(|(_, j)| (router.counts[j] > 0).then_some(j))
                    .collect()
            }
        })
        .collect();
    let mut hits: Vec<[Vec<Hit>; PROBES.len()]> =
        input.queries.iter().map(|_| Default::default()).collect();
    // Score all selected lists in a streamed pass, sharing work across probe prefixes.
    // First use exhaustive top-100 rows where sufficient, scan the full list for gaps.
    let candidates: Vec<Vec<Vec<i64>>> = input
        .queries
        .iter()
        .zip(&routes)
        .map(|(q, route)| {
            depths
                .iter()
                .map(|&p| {
                    q.exact
                        .iter()
                        .copied()
                        .filter(|&id| {
                            route[..p.min(route.len())].contains(&input.assignments[id as usize])
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(BLOCK * 10) {
            eprintln!("IVF baseline block {}", start / BLOCK + 1);
        }
        hits.par_iter_mut()
            .zip(
                input
                    .queries
                    .par_iter()
                    .zip(routes.par_iter().zip(&candidates)),
            )
            .for_each(|(hits, (q, (route, cands)))| {
                let out = hits;
                // The widest insufficient prefix requires a real scan. Share its
                // row scores with every narrower insufficient prefix.
                let max_scan = depths
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| cands[*i].len() < K)
                    .map(|(_, p)| *p)
                    .max()
                    .unwrap_or(0);
                if max_scan > 0 {
                    let mut rank = vec![usize::MAX; nlist];
                    for (i, &j) in route.iter().take(max_scan).enumerate() {
                        rank[j] = i;
                    }
                    for (r, &j) in labels.iter().enumerate() {
                        let pos = rank[j];
                        if pos < max_scan {
                            let h = Hit {
                                id: (start + r) as i64,
                                score: dot(&q.vector, &rows.as_chunks::<D>().0[r]),
                            };
                            for (i, &p) in depths.iter().enumerate() {
                                if cands[i].len() < K && pos < p {
                                    insert(&mut out[i], h);
                                }
                            }
                        }
                    }
                }
                for (i, c) in cands.iter().enumerate() {
                    if c.len() >= K {
                        for &id in c {
                            let r = id as usize;
                            if (start..start + labels.len()).contains(&r) {
                                insert(
                                    &mut out[i],
                                    Hit {
                                        id,
                                        score: dot(&q.vector, &rows.as_chunks::<D>().0[r - start]),
                                    },
                                );
                            }
                        }
                    }
                }
            });
    })?;
    let n = input.queries.len() as f64;
    let exact_recall = input
        .queries
        .iter()
        .map(|q| {
            q.exact[..K]
                .iter()
                .filter(|id| q.relevant.contains(id))
                .count() as f64
                / q.relevant.len() as f64
        })
        .sum::<f64>()
        / n;
    for (i, &probes) in depths.iter().enumerate() {
        let mut overlap = 0.;
        let mut recall = 0.;
        let mut digest = Sha256::new();
        for (h, q) in hits.iter().zip(&input.queries) {
            ensure!(h[i].len() == K, "Too few IVF results");
            overlap +=
                h[i].iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64 / K as f64;
            recall += h[i].iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                / q.relevant.len() as f64;
            for h in &h[i] {
                digest.update(h.id.to_le_bytes());
            }
        }
        let hash = format!("{:x}", digest.finalize());
        let scanned = routes
            .iter()
            .map(|r| {
                r[..probes.min(r.len())]
                    .iter()
                    .map(|&j| input.counts[j])
                    .sum::<usize>()
            })
            .sum::<usize>() as f64
            / n;
        for workers in [1, 2, 4, 8] {
            for placement in if workers == 1 {
                vec!["direct"]
            } else {
                vec!["contiguous", "roundrobin", "lpt", "striped"]
            } {
                let owners = match placement {
                    "contiguous" => (0..nlist).map(|j| j * workers / nlist).collect(),
                    "roundrobin" => (0..nlist).map(|j| j % workers).collect(),
                    _ => pack::place(&input.counts, workers).0,
                };
                let mut fanout = 0.;
                let mut busiest = 0.;
                let mut busiest_rows = Vec::with_capacity(routes.len());
                let mut bytes = 0.;
                for route in &routes {
                    let selected = &route[..probes.min(route.len())];
                    let mut loads = vec![0usize; workers];
                    for &j in selected {
                        if placement == "striped" {
                            for (w, l) in loads.iter_mut().enumerate() {
                                *l += input.counts[j] / workers
                                    + usize::from(w < input.counts[j] % workers);
                            }
                        } else {
                            loads[owners[j]] += input.counts[j];
                        }
                    }
                    let active = loads.iter().filter(|&&n| n > 0).count();
                    fanout += active as f64;
                    let peak = *loads.iter().max().unwrap();
                    busiest += peak as f64;
                    busiest_rows.push(peak);
                    bytes += (active * (D * 4 + 52 + K * crate::wire::HIT_BYTES)
                        + 4 * selected.len() * if placement == "striped" { active } else { 1 })
                        as f64;
                }
                busiest_rows.sort_unstable();
                let p95_busiest = busiest_rows[(busiest_rows.len() * 95).div_ceil(100) - 1];
                println!(
                    "{}",
                    json!({"metric":metric,"global_k":nlist,"method":placement,"workers":workers,"probes":probes,"queries":n as usize,
                    "overlap":overlap/n,"recall":recall/n,"ordered_id_sha256":hash,"rows_per_query":scanned,"mean_fanout":fanout/n,"mean_busiest":busiest/n,"p95_busiest":p95_busiest,
                    "id_bytes":crate::wire::ID_BYTES,"modeled_bytes":if workers==1{0.}else{bytes/n}})
                );
            }
        }
    }
    for workers in [1, 2, 4, 8] {
        println!(
            "{}",
            json!({"metric":metric,"global_k":nlist,"method":if workers==1{"exhaustive_direct"}else{"exhaustive_doc_split"},"workers":workers,"probes":0,"queries":n as usize,
            "overlap":1.,"recall":exact_recall,"rows_per_query":N,"mean_fanout":workers,"mean_busiest":N.div_ceil(workers),
            "id_bytes":crate::wire::ID_BYTES,"modeled_bytes":if workers==1{0}else{workers*(D*4+52+K*crate::wire::HIT_BYTES)}})
        );
    }
    Ok(())
}
pub(super) fn run(data: &Path, args: &[String]) -> Result<()> {
    if let [mode, k, probes] = args {
        ensure!(mode == "best" && k == "8192", "Expected best 8192 NPROBE");
        let probes: usize = probes.parse()?;
        ensure!(
            [32, 128, 512, 1024].contains(&probes),
            "Expected scaled probe count"
        );
        let path = Path::new("artifacts/spherical-ivf-k8192");
        let q = queries(data)?;
        let input = Input::open_spherical(data, path, &q, 8, probes, q.labels.len())?;
        return single::cosine_selection::run_best(data, &input);
    }
    if let [mode, k] = args {
        if matches!(mode.as_str(), "local-k" | "local-variance") {
            let k: usize = k.parse()?;
            ensure!(
                [0, 1, 4, 8, 16, 64, 256].contains(&k) || (mode == "local-variance" && k == 1024),
                "Expected local K=0, 1, 4, 8, 16, 64, 256 or 1024 for local variance"
            );
            let path = Path::new("artifacts/spherical-ivf");
            let q = queries(data)?;
            let input = Input::open_spherical(data, path, &q, 8, 64, q.labels.len())?;
            return if mode == "local-variance" {
                single::cosine_selection::run_local_variance(data, &input, k)
            } else {
                single::cosine_selection::run_local_k(data, &input, k)
            };
        }
        ensure!(k == "8192", "Expected global K=8192");
        let path = Path::new("artifacts/spherical-ivf-k8192");
        let q = queries(data)?;
        let probes = if mode == "baselines" { 1024 } else { 512 };
        let input = Input::open_spherical(data, path, &q, 8, probes, q.labels.len())?;
        return match mode.as_str() {
            "baselines" => baselines(data, &input, path, true, &[32, 128, 512, 1024]),
            "best" => single::cosine_selection::run_best(data, &input),
            _ => bail!("global-spherical baselines|best 8192"),
        };
    }
    let path = Path::new("artifacts/spherical-ivf");
    match args.first().map(String::as_str) {
        Some("build") if args.len() == 1 => build(data, path),
        Some("old-baselines") if args.len() == 1 => {
            let q = queries(data)?;
            let old = Path::new("artifacts/cloud-mirror");
            let input = Input::open(data, old, &q, 8, 128, q.labels.len())?;
            baselines(data, &input, old, false,&PROBES)
        }
        Some("projection-study" | "projection-scan" | "geometry-score" | "grid-scan" | "fair-replies" | "baseline-scan" | "reply-study" | "reply-scan" | "baselines" | "suite" | "cosine" | "probes" | "cluster-evidence" | "15x" | "parity" | "parity-predict" | "fault-rewrite")
            if args.len() == 1 =>
        {
            let q = queries(data)?;
            let mode = &args[0];
            let probes = if matches!(mode.as_str(), "baselines" | "probes") {
                128
            } else {
                64
            };
            let input = Input::open_spherical(data, path, &q, 8, probes, q.labels.len())?;
            match mode.as_str() {
                "baselines" => baselines(data, &input, path, true,&PROBES),
                "reply-study" => single::replies::study(data, &input),
                "projection-study" => single::replies::projection::study(data, &input),
                "projection-scan" => single::replies::projection::scan(data, &input),
                "geometry-score" => single::replies::geometry::study(&input),
                "grid-scan" => single::replies::geometry::scan(data, &input),
                "fair-replies" => single::replies::baselines::study(data, &input),
                "baseline-scan" => single::replies::baselines::scan(data, &input),
                "reply-scan" => single::replies::scan(data, &input),
                "suite" => single::local_kmeans::run(data, &input, 256, "global-suite"),
                "cosine" => single::cosine_selection::run(data, &input, true, false),
                "cluster-evidence" => single::cosine_selection::run(data, &input, true, true),
                "15x" => single::cosine_selection::run_budget(data, &input),
                "parity"=>single::parity::run(data,&input),
                "parity-predict"=>single::local_kmeans::run(data,&input,256,"parity-predict"),
                "fault-rewrite"=>single::fault_rewrite::run(data,&input),
                "probes" => single::probes::run_mode(data, &input, path, true, true),
                _ => unreachable!(),
            }
        }
        _ => bail!(
            "global-spherical build|baselines|old-baselines|suite|cosine|probes|cluster-evidence|15x|parity|parity-predict|fault-rewrite|reply-scan|reply-study|baseline-scan|fair-replies|grid-scan|geometry-score|projection-scan|projection-study"
        ),
    }
}

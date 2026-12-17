use crate::{
    arrays::{array, open},
    index::K,
    search::Coordinator,
};
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};

fn pct(sorted: &[f64], p: f64) -> f64 {
    let ix = p * (sorted.len() - 1) as f64;
    let lo = sorted[ix.floor() as usize];
    lo + (sorted[ix.ceil() as usize] - lo) * ix.fract()
}

// Reference files contain the query matrix and exhaustive IDs from FAISS or full-truth.
pub fn run(root: &Path, reference: &Path, hosts: &[String]) -> Result<()> {
    measured(root, reference, hosts, None)
}

pub fn measured(
    root: &Path,
    reference: &Path,
    hosts: &[String],
    metadata: Option<&Path>,
) -> Result<()> {
    let mut engine = Coordinator::open(root, hosts)?;
    let mut archive = open(reference)?;
    let (shape, q) = array::<f32>(archive.by_name("q.npy")?)?;
    let (idshape, ids) = array::<i64>(archive.by_name("ids.npy")?)?;
    let (_, n) = array::<i64>(archive.by_name("n.npy")?)?;
    let d = engine.router.d;
    ensure!(
        shape.len() == 2 && shape[0] > 0 && shape[1] == d && idshape == [shape[0], K],
        "Wrong reference dimensions"
    );
    ensure!(
        n == [engine.router.sizes.iter().sum::<usize>() as i64],
        "Wrong reference size"
    );
    let mut labels: Vec<Vec<i64>> = vec![];
    if let Some(path) = metadata {
        let (_, qids) = array::<i64>(archive.by_name("qids.npy")?)?;
        ensure!(qids.len() == shape[0], "Missing query IDs");
        let meta: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(path)?)?;
        for id in qids {
            let item = meta
                .iter()
                .find(|v| v["id"] == id && v["split"] == "evaluation")
                .ok_or_else(|| anyhow::anyhow!("Missing evaluation query"))?;
            let positives: Vec<i64> = serde_json::from_value(item["relevant"].clone())?;
            ensure!(!positives.is_empty(), "Missing labels");
            labels.push(positives);
        }
    }
    let lists = engine.router.counts.len();
    let mut probes = vec![0, 4, 16, 64, 256, lists];
    probes.retain(|&p| p <= lists);
    probes.dedup();
    let mut exact = Vec::new();
    println!("path,rows,owners,nlist,nprobe,queries,overlap,p50_ms,p95_ms,serial_qps,scanned,fanout,ordered_id_sha256{}",if metadata.is_some(){",recall,mrr,mean_busiest,p95_busiest,scan_sha256"}else{""});
    for p in probes {
        for v in q.chunks_exact(d).take(4) {
            engine.search(v, p)?;
        }
        let mut millis = Vec::new();
        let (mut correct, mut scanned, mut fanout) = (0, 0, 0);
        let mut work = Sha256::new();
        let mut peak = Vec::new();
        let (mut recall, mut mrr) = (0., 0.);
        let mut digest = Sha256::new();
        for (j, v) in q.chunks_exact(d).enumerate() {
            let start = Instant::now();
            let (hits, counts) = engine.search(v, p)?;
            millis.push(start.elapsed().as_secs_f64() * 1000.);
            let found: Vec<_> = hits.iter().map(|h| h.id).collect();
            let wanted = &ids[j * K..(j + 1) * K];
            correct += found.iter().filter(|id| wanted.contains(id)).count();
            let total = counts.iter().sum::<usize>();
            scanned += total;
            if metadata.is_some() {
                work.update((total as u64).to_le_bytes());
                peak.push(*counts.iter().max().unwrap() as f64);
                let mut hits = 0;
                for (rank, id) in found.iter().enumerate() {
                    if labels[j].contains(id) {
                        if hits == 0 {
                            mrr += 1. / (rank + 1) as f64;
                        }
                        hits += 1;
                    }
                }
                recall += hits as f64 / labels[j].len() as f64;
            }
            fanout += counts.iter().filter(|&&x| x > 0).count();
            for &id in &found {
                digest.update(id.to_le_bytes());
            }
            if p == lists {
                ensure!(
                    found == exact[j],
                    "Fully probed result differs from exhaustive at query {j}"
                );
            }
            if p == 0 {
                exact.push(found);
            }
        }
        millis.sort_by(f64::total_cmp);
        let count = millis.len() as f64;
        let extra = if metadata.is_some() {
            peak.sort_by(f64::total_cmp);
            format!(
                ",{:.8},{:.8},{:.2},{:.2},{:x}",
                recall / count,
                mrr / count,
                peak.iter().sum::<f64>() / count,
                pct(&peak, 0.95),
                work.finalize()
            )
        } else {
            String::new()
        };
        println!(
            "{},{},{},{lists},{p},{},{:.6},{:.4},{:.4},{:.2},{:.2},{:.2},{:x}{extra}",
            if hosts.is_empty() { "direct" } else { "tcp" },
            n[0],
            engine.router.sizes.len(),
            shape[0],
            correct as f64 / ids.len() as f64,
            pct(&millis, 0.50),
            pct(&millis, 0.95),
            1000. * count / millis.iter().sum::<f64>(),
            scanned as f64 / count,
            fanout as f64 / count,
            digest.finalize()
        );
    }
    Ok(())
}

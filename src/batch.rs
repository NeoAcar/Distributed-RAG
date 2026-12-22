//! Out-of-core IVF experiment. Stream each assigned block once for a batch.
//! Each active worker keeps its own top ten per query and probe count.
use crate::{
    arrays,
    full::{block, BLOCK, D, LISTS, N, QUERIES},
    index::{dot, insert, Hit, Router, K},
    wire,
};
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

const PROBES: [usize; 5] = [4, 16, 64, 256, LISTS];
const SLOTS: usize = QUERIES * PROBES.len();

#[derive(Clone, Default)]
struct ResultSet {
    hits: Vec<Hit>,
    scans: usize,
}

fn routes(r: &Router, q: &[f32]) -> Vec<u16> {
    let mut routes = Vec::with_capacity(QUERIES * LISTS);
    for v in q.as_chunks::<D>().0 {
        let mut order: Vec<_> = r
            .centers
            .as_chunks::<D>()
            .0
            .iter()
            .enumerate()
            .map(|(j, c)| (dot(c, c) - 2. * dot(c, v), j as u16))
            .collect();
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        routes.extend(order.into_iter().map(|(_, j)| j));
    }
    routes
}

pub(crate) fn page(root: &Path, i: usize) -> Result<Vec<u16>> {
    let n = BLOCK.min(N - i);
    let bytes = fs::read(root.join(format!("{i:09}.ivf")))?;
    ensure!(bytes.len() == (n + LISTS + 1) * 2, "Wrong page size");
    let page: Vec<_> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    let (offsets, ids) = page.split_at(LISTS + 1);
    ensure!(
        offsets[0] == 0 && offsets[LISTS] as usize == n && offsets.is_sorted(),
        "Invalid list offsets"
    );
    let mut seen = vec![false; n];
    for &id in ids {
        let j = id as usize;
        ensure!(j < n && !seen[j], "Duplicate or invalid local row");
        seen[j] = true;
    }
    Ok(page)
}

fn scan(
    data: &Path,
    root: &Path,
    w: usize,
    p: usize,
    q: &[f32],
    order: &[u16],
) -> Result<Vec<ResultSet>> {
    let mut result = vec![ResultSet::default(); SLOTS];
    for i in (w * BLOCK..N).step_by(p * BLOCK) {
        let x = block(data, i)?;
        let page = page(root, i)?;
        let (offsets, local) = page.split_at(LISTS + 1);
        for (a, (v, lists)) in q
            .as_chunks::<D>()
            .0
            .iter()
            .zip(order.as_chunks::<LISTS>().0)
            .enumerate()
        {
            // Snapshot the running top ten at each probe count. A skipped
            // list cannot affect an earlier snapshot.
            let mut best = Vec::with_capacity(K);
            let mut scanned = 0;
            let mut begin = 0;
            for (s, &end) in PROBES.iter().enumerate() {
                for &list in &lists[begin..end] {
                    let j = list as usize;
                    let ids = &local[offsets[j] as usize..offsets[j + 1] as usize];
                    scanned += ids.len();
                    for &id in ids {
                        let row = id as usize;
                        insert(
                            &mut best,
                            Hit {
                                score: dot(v, &x[row * D..(row + 1) * D]),
                                id: (i + row) as i64,
                            },
                        );
                    }
                }
                let total = &mut result[a * PROBES.len() + s];
                total.scans += scanned;
                for &h in &best {
                    insert(&mut total.hits, h);
                }
                begin = end;
            }
        }
        if w == 0 && (i / BLOCK / p).is_multiple_of(20) {
            eprintln!("Scanned block {}/270", i / BLOCK + 1);
        }
    }
    Ok(result)
}

fn batch_token(digest: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"batch-u32-v2");
    h.update(digest);
    h.finalize().into()
}
// One batch per loopback connection. Fixed sizes bound all input allocations.
pub fn worker(data: &Path, root: &Path, w: usize, p: usize) -> Result<()> {
    ensure!(
        cfg!(target_endian = "little") && w < p && p <= 8,
        "Bad worker or host"
    );
    let r = Router::load(root)?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    println!("{}", listener.local_addr()?.port());
    let (mut stream, _) = listener.accept()?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let mut digest = [0u8; 32];
    stream.read_exact(&mut digest)?;
    let compact = digest == batch_token(&r.digest);
    ensure!(compact || digest == r.digest, "Index version mismatch");
    let mut q = vec![0f32; QUERIES * D];
    let mut order = vec![0u16; QUERIES * LISTS];
    stream.read_exact(cast_slice_mut(&mut q))?;
    stream.read_exact(cast_slice_mut(&mut order))?;
    ensure!(
        q.iter().all(|v| v.is_finite()) && order.iter().all(|&j| (j as usize) < LISTS),
        "Invalid batch"
    );
    let result = scan(data, root, w, p, &q, &order)?;
    let mut payload = vec![w as u8, p as u8];
    for row in result {
        ensure!(row.hits.len() == K, "Too few local hits");
        payload.extend((row.scans as u64).to_le_bytes());
        for h in row.hits {
            wire::append_id(&mut payload, h.id, compact)?;
            payload.extend(h.score.to_le_bytes());
        }
    }
    stream.write_all(&payload)?;
    Ok(())
}

fn remote(ports: &[String], r: &Router, q: &[f32], order: &[u16]) -> Result<Vec<ResultSet>> {
    let mut clients = vec![];
    for port in ports {
        let mut s = TcpStream::connect(("127.0.0.1", port.parse::<u16>()?))?;
        s.set_read_timeout(Some(Duration::from_secs(900)))?;
        s.write_all(&batch_token(&r.digest))?;
        s.write_all(cast_slice(q))?;
        s.write_all(cast_slice(order))?;
        clients.push(s);
    }
    let mut result = vec![ResultSet::default(); SLOTS];
    for (w, mut s) in clients.into_iter().enumerate() {
        let mut header = [0; 2];
        s.read_exact(&mut header)?;
        ensure!(
            header == [w as u8, ports.len() as u8],
            "Wrong worker or partition count"
        );
        let mut bytes = vec![0u8; SLOTS * (8 + K * wire::HIT_BYTES)];
        s.read_exact(&mut bytes)?;
        let mut input = &bytes[..];
        for row in &mut result {
            let mut id = [0; 8];
            input.read_exact(&mut id)?;
            row.scans += u64::from_le_bytes(id) as usize;
            for _ in 0..K {
                let mut score = [0; 4];
                let mut doc_id = [0; wire::ID_BYTES];
                input.read_exact(&mut doc_id)?;
                input.read_exact(&mut score)?;
                let h = Hit {
                    id: wire::decode_id(&doc_id, true),
                    score: f32::from_le_bytes(score),
                };
                ensure!(
                    h.score.is_finite()
                        && (0..N as i64).contains(&h.id)
                        && (h.id as usize / BLOCK) % ports.len() == w,
                    "Bad reply"
                );
                insert(&mut row.hits, h);
            }
        }
    }
    Ok(result)
}

pub fn bench(data: &Path, root: &Path, ports: &[String]) -> Result<()> {
    ensure!(
        cfg!(target_endian = "little") && ports.len() <= 8,
        "Unsupported host or worker count"
    );
    let r = Router::load(root)?;
    ensure!(
        r.d == D && r.counts.len() == LISTS && r.sizes == [N],
        "Bad compact index"
    );
    let mut archive = arrays::open(&data.join("full-truth.npz"))?;
    let (shape, q) = arrays::array::<f32>(archive.by_name("q.npy")?)?;
    let (idshape, exact) = arrays::array::<i64>(archive.by_name("ids.npy")?)?;
    let (_, qids) = arrays::array::<i64>(archive.by_name("qids.npy")?)?;
    ensure!(
        shape == [QUERIES, D] && idshape == [QUERIES, K] && qids.len() == QUERIES,
        "Bad reference"
    );
    let meta: Vec<Value> = serde_json::from_slice(&fs::read(data.join("paired/queries.json"))?)?;
    let mut labels = vec![];
    for id in qids {
        let item = meta
            .iter()
            .find(|v| v["id"] == id && v["split"] == "evaluation")
            .context("Missing evaluation query")?;
        let relevant: Vec<i64> = serde_json::from_value(item["relevant"].clone())?;
        ensure!(!relevant.is_empty(), "Missing positive labels");
        labels.push(relevant);
    }
    let start = Instant::now();
    let order = routes(&r, &q);
    let result = if ports.is_empty() {
        scan(data, root, 0, 1, &q, &order)?
    } else {
        remote(ports, &r, &q, &order)?
    };
    let seconds = start.elapsed().as_secs_f64();
    println!("path,rows,workers,nlist,nprobe,queries,overlap,recall,mrr,scanned,batch_s,ordered_id_sha256,scan_sha256");
    for (s, &probe) in PROBES.iter().enumerate() {
        let (mut overlap, mut scans) = (0, 0);
        let (mut recall, mut mrr) = (0., 0.);
        let mut digest = Sha256::new();
        let mut work = Sha256::new();
        for a in 0..QUERIES {
            let row = &result[a * PROBES.len() + s];
            let expected: usize = order[a * LISTS..a * LISTS + probe]
                .iter()
                .map(|&j| r.counts[j as usize])
                .sum();
            ensure!(
                row.scans == expected && row.hits.len() == K,
                "Incomplete scan for query {a}"
            );
            scans += row.scans;
            work.update((row.scans as u64).to_le_bytes());
            let top = &exact[a * K..(a + 1) * K];
            let mut found = 0;
            for (rank, h) in row.hits.iter().enumerate() {
                digest.update(h.id.to_le_bytes());
                overlap += usize::from(top.contains(&h.id));
                if labels[a].contains(&h.id) {
                    if found == 0 {
                        mrr += 1. / (rank + 1) as f64;
                    }
                    found += 1;
                }
            }
            recall += found as f64 / labels[a].len() as f64;
        }
        let n = QUERIES as f64;
        println!(
            "{},{N},{},{LISTS},{probe},{QUERIES},{:.8},{:.8},{:.8},{:.4},{seconds:.4},{:x},{:x}",
            if ports.is_empty() { "direct" } else { "tcp" },
            ports.len(),
            overlap as f64 / (K * QUERIES) as f64,
            recall / n,
            mrr / n,
            scans as f64 / n,
            digest.finalize(),
            work.finalize()
        );
    }
    Ok(())
}

// Offline check of one query against the same lists as the frozen cloud index.
pub fn stream_query(
    data: &Path,
    root: &Path,
    q: &[f32],
    probes: usize,
) -> Result<(Vec<Hit>, Vec<usize>)> {
    let r = Router::load(root)?;
    ensure!(
        r.d == D && r.counts.len() == LISTS && r.sizes == [N],
        "Bad compact index"
    );
    let mut group = r.route(q, probes)?.remove(0);
    if probes == 0 {
        group.extend(0..LISTS);
    }
    let mut best = Vec::with_capacity(K);
    let mut scanned = 0;
    for i in (0..N).step_by(BLOCK) {
        let rows = block(data, i)?;
        let page = page(root, i)?;
        let (offsets, local) = page.split_at(LISTS + 1);
        for &j in &group {
            let ids = &local[offsets[j] as usize..offsets[j + 1] as usize];
            scanned += ids.len();
            for &id in ids {
                let row = id as usize;
                insert(
                    &mut best,
                    Hit {
                        id: (i + row) as i64,
                        score: dot(q, &rows[row * D..(row + 1) * D]),
                    },
                );
            }
        }
    }
    ensure!(
        scanned == group.iter().map(|&j| r.counts[j]).sum::<usize>(),
        "Incomplete search"
    );
    Ok((best, vec![scanned]))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_truncated_or_duplicate_positions() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("distrag-page-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let file = dir.join("000000000.ivf");
        let mut data = vec![0u16; LISTS + 1];
        data[LISTS] = BLOCK as u16;
        data.extend(0..BLOCK as u16);
        let encode = |data: &[u16]| {
            fs::write(
                &file,
                data.iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        encode(&data)?;
        assert_eq!(page(&dir, 0)?, data);
        encode(&data[1..])?;
        assert!(page(&dir, 0).is_err());
        data[LISTS + 2] = 0;
        encode(&data)?;
        assert!(page(&dir, 0).is_err());
        fs::remove_file(file)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}

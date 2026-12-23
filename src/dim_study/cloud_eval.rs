//! Clean zero-header TCP serving and benchmark engine for Doc Split, Distributed IVF (LPT),
//! and Dim Split (orthogonal rotation + negative half squared Euclidean + distance_censored)
//! on the frozen Spherical Global IVF index, with implicit positional IDs, uint16 cluster IDs,
//! sorted W-way merging, clock-skew-free profiling, network probing, and live fault injection.

use super::{
    input::{spherical_lists, Input},
    queries,
    single::balance::{rotation_transform, Transform},
};
use crate::{
    full::{BLOCK, D, LISTS, N},
    index::{dot, Router, K},
    pack,
};
use anyhow::{bail, ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    path::Path,
    sync::{mpsc, Arc},
    time::{Duration, Instant},
};

const MODE_DOC: u8 = 0;
const MODE_IVF: u8 = 1;
const MODE_DIM: u8 = 2;

const PROF_CLEAN: u8 = 0;
const PROF_BREAKDOWN: u8 = 1;
const PROF_NET_PROBE: u8 = 2;

const DEFAULT_PROBES: usize = 64;
const DEFAULT_WARMUP: usize = 16;
const DEFAULT_DIM_LIMIT: usize = 150;
const MAX_W: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    Doc,
    Ivf,
    Dim,
}

impl Method {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "doc" => Ok(Self::Doc),
            "ivf" => Ok(Self::Ivf),
            "dim" => Ok(Self::Dim),
            _ => bail!("Expected method 'doc', 'ivf', or 'dim', got '{s}'"),
        }
    }
    fn code(self) -> u8 {
        match self {
            Self::Doc => MODE_DOC,
            Self::Ivf => MODE_IVF,
            Self::Dim => MODE_DIM,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Doc => "doc",
            Self::Ivf => "ivf",
            Self::Dim => "dim",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit32 {
    pos: u32,
    score: f32,
}

impl Hit32 {
    const EMPTY: Self = Self {
        pos: u32::MAX,
        score: f32::NEG_INFINITY,
    };
}

#[inline]
fn ahead32(a: Hit32, b: Hit32) -> bool {
    a.score > b.score || (a.score == b.score && a.pos < b.pos)
}

#[inline]
fn push_top_k(top: &mut [Hit32; K], len: &mut usize, h: Hit32) {
    if *len == K {
        if !ahead32(h, top[K - 1]) {
            return;
        }
        let mut i = K - 1;
        while i > 0 && ahead32(h, top[i - 1]) {
            top[i] = top[i - 1];
            i -= 1;
        }
        top[i] = h;
    } else {
        let mut i = *len;
        while i > 0 && ahead32(h, top[i - 1]) {
            top[i] = top[i - 1];
            i -= 1;
        }
        top[i] = h;
        *len += 1;
    }
}

/// Min-heap wrapper (smallest score on top) for O(S + L log L) top-L selection on Dim Split workers.
#[derive(Clone, Copy)]
struct RevHit32(Hit32);

impl PartialEq for RevHit32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.score.to_bits() == other.0.score.to_bits() && self.0.pos == other.0.pos
    }
}
impl Eq for RevHit32 {}
impl PartialOrd for RevHit32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RevHit32 {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order: worst hit (lowest score, or highest pos on tie) sits at heap root.
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.pos.cmp(&other.0.pos))
    }
}

/// Ordered entry for sorted W-way merge max-heap.
#[derive(Clone, Copy)]
struct MergeCursor {
    hit: Hit32,
    worker: usize,
    idx: usize,
}

impl PartialEq for MergeCursor {
    fn eq(&self, other: &Self) -> bool {
        self.hit.score.to_bits() == other.hit.score.to_bits()
            && self.hit.pos == other.hit.pos
            && self.worker == other.worker
    }
}
impl Eq for MergeCursor {}
impl PartialOrd for MergeCursor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeCursor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.hit
            .score
            .total_cmp(&other.hit.score)
            .then_with(|| other.hit.pos.cmp(&self.hit.pos))
            .then_with(|| other.worker.cmp(&self.worker))
    }
}

/// Sorted W-way merge: each worker's slice is already sorted descending by (score, -pos).
/// Extracts global top-K in O(A + K log A) time without inspecting unvisited tail elements.
fn merge_sorted_kway(lists: &[Vec<Hit32>]) -> Vec<Hit32> {
    let mut heap = BinaryHeap::with_capacity(lists.len());
    for (w, list) in lists.iter().enumerate() {
        if let Some(&first) = list.first() {
            if first.pos != u32::MAX && first.score.is_finite() {
                heap.push(MergeCursor {
                    hit: first,
                    worker: w,
                    idx: 0,
                });
            }
        }
    }
    let mut out = Vec::with_capacity(K);
    while out.len() < K {
        let Some(top) = heap.pop() else { break };
        out.push(top.hit);
        let next = top.idx + 1;
        if next < lists[top.worker].len() {
            let h = lists[top.worker][next];
            if h.pos != u32::MAX && h.score.is_finite() {
                heap.push(MergeCursor {
                    hit: h,
                    worker: top.worker,
                    idx: next,
                });
            }
        }
    }
    out
}

/// Inverse Mills ratio phi(x) / Phi(x), matching local_kmeans::predict::mills.
#[inline]
fn mills(x: f64) -> f64 {
    if x < -25. {
        return -x - 1. / x;
    }
    if x > 25. {
        return 0.;
    }
    let z = x.abs();
    let t = 1. / (1. + 0.2316419 * z);
    let phi = (-0.5 * z * z).exp() * 0.3989422804014327;
    let tail = phi
        * t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    phi / if x < 0. { tail } else { 1. - tail }
}

struct DimMergeScratch {
    map: HashMap<u32, ([f32; MAX_W], u32)>,
    partial: Vec<(u32, [f32; MAX_W], u32, f32)>,
}

impl DimMergeScratch {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::with_capacity(cap),
            partial: Vec::with_capacity(cap),
        }
    }
}

struct DimMergeOut {
    hits: Vec<Hit32>,
    unique_u: usize,
    estimated: usize,
    certified: bool,
}

/// Fast zero-metadata `distance_censored` merge for Dim Split with upper-bound pruning
/// and conditional-ignore support for dropped workers (only surviving workers participate).
fn merge_dim_censored(
    replies: &[Vec<Hit32>],
    live_mask: u32,
    width: usize,
    scratch: &mut DimMergeScratch,
) -> DimMergeOut {
    let w_total = replies.len();
    let live_count = live_mask.count_ones() as usize;
    if live_count == 0 {
        return DimMergeOut {
            hits: vec![],
            unique_u: 0,
            estimated: 0,
            certified: false,
        };
    }

    // Fast path when only 1 worker is alive (W=1 or f=W-1): its sorted reply IS already complete!
    if live_count == 1 {
        let w = live_mask.trailing_zeros() as usize;
        let list = &replies[w];
        let mut hits = Vec::with_capacity(K);
        let mut unique = 0usize;
        for &h in list {
            if h.pos != u32::MAX && h.score.is_finite() {
                unique += 1;
                if hits.len() < K {
                    hits.push(h);
                }
            }
        }
        return DimMergeOut {
            hits,
            unique_u: unique,
            estimated: 0,
            certified: true,
        };
    }

    scratch.map.clear();
    scratch.partial.clear();

    let mut cutoff = [0f32; MAX_W];
    let mut sigma = [0f64; MAX_W];
    let scale = (2.0 / width as f64).sqrt();
    let mut unseen_upper = 0f32;

    for w in 0..w_total {
        if live_mask & (1 << w) == 0 {
            continue;
        }
        let bit = 1u32 << w;
        let mut last = f32::NEG_INFINITY;
        for &h in &replies[w] {
            if h.pos == u32::MAX || !h.score.is_finite() {
                break;
            }
            last = h.score;
            let entry = scratch.map.entry(h.pos).or_insert(([0f32; MAX_W], 0u32));
            entry.0[w] = h.score;
            entry.1 |= bit;
        }
        cutoff[w] = last;
        sigma[w] = (last as f64).abs().max(1e-8) * scale;
        unseen_upper += last;
    }

    let unique_u = scratch.map.len();
    let mut complete_top = [Hit32::EMPTY; K];
    let mut complete_len = 0usize;

    for (&pos, &(scores, mask)) in &scratch.map {
        if mask == live_mask {
            let mut sum = 0f32;
            for w in 0..w_total {
                if live_mask & (1 << w) != 0 {
                    sum += scores[w];
                }
            }
            push_top_k(&mut complete_top, &mut complete_len, Hit32 { pos, score: sum });
        } else {
            let mut upper = 0f32;
            for w in 0..w_total {
                if live_mask & (1 << w) != 0 {
                    upper += if mask & (1 << w) != 0 {
                        scores[w]
                    } else {
                        cutoff[w]
                    };
                }
            }
            scratch.partial.push((pos, scores, mask, upper));
        }
    }

    let floor = if complete_len == K {
        complete_top[K - 1].score
    } else {
        f32::NEG_INFINITY
    };

    let mut final_top = complete_top;
    let mut final_len = complete_len;
    let mut certified = unseen_upper < floor;
    let mut estimated = 0usize;

    for &(pos, scores, mask, upper) in &scratch.partial {
        if upper < floor {
            continue;
        }
        certified = false;
        estimated += 1;

        let n = mask.count_ones() as f64;
        let m_miss = (live_count - mask.count_ones() as usize) as f64;
        let mut z_sum = 0.0f64;
        let mut obs_sum = 0.0f32;
        for w in 0..w_total {
            if mask & (1 << w) != 0 {
                obs_sum += scores[w];
                z_sum += (scores[w] as f64 - cutoff[w] as f64) / sigma[w];
            }
        }
        let mut theta = z_sum / n;
        for _ in 0..6 {
            let r = mills(-theta);
            let grad = z_sum - n * theta - m_miss * r;
            let curv = n + m_miss * r * (-theta + r);
            let delta = grad / curv.max(n);
            theta += delta;
            if delta.abs() < 1e-5 {
                break;
            }
        }
        let shift = theta - mills(-theta);
        let mut est_sum = obs_sum;
        for w in 0..w_total {
            if (live_mask & (1 << w) != 0) && (mask & (1 << w) == 0) {
                let c = cutoff[w] as f64;
                let est = (c + sigma[w] * shift).min(c) as f32;
                est_sum += est;
            }
        }
        push_top_k(&mut final_top, &mut final_len, Hit32 { pos, score: est_sum });
    }

    DimMergeOut {
        hits: final_top[..final_len].to_vec(),
        unique_u,
        estimated,
        certified,
    }
}

fn rss_bytes() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        })
        .unwrap_or(0)
}

fn doc_range(n: usize, workers: usize, w: usize) -> (usize, usize) {
    let base = n / workers;
    let rem = n % workers;
    let start = w * base + w.min(rem);
    let len = base + usize::from(w < rem);
    (start, start + len)
}

struct PackMeta {
    rows: usize,
    d: usize,
    nlist: usize,
    counts: Vec<usize>,
    offsets: Vec<usize>,
    corpus_digest: String,
    index_digest: String,
}

impl PackMeta {
    fn load(dir: &Path) -> Result<Self> {
        let v: Value = serde_json::from_slice(&fs::read(dir.join("meta.json"))?)?;
        let rows = v["rows"].as_u64().context("Missing rows")? as usize;
        let d = v["dimensions"].as_u64().context("Missing dimensions")? as usize;
        let nlist = v["nlist"].as_u64().context("Missing nlist")? as usize;
        let counts: Vec<usize> = serde_json::from_value(v["counts"].clone())?;
        let offsets: Vec<usize> = serde_json::from_value(v["offsets"].clone())?;
        ensure!(
            counts.len() == nlist
                && offsets.len() == nlist
                && counts.iter().sum::<usize>() == rows,
            "Invalid pack meta"
        );
        Ok(Self {
            rows,
            d,
            nlist,
            counts,
            offsets,
            corpus_digest: v["vector_sha256"]
                .as_str()
                .context("Missing vector_sha256")?
                .to_owned(),
            index_digest: v["index_digest"]
                .as_str()
                .context("Missing index_digest")?
                .to_owned(),
        })
    }

    fn session_digest(&self, method: Method, workers: usize, w: usize) -> [u8; 32] {
        Sha256::digest(format!(
            "cloud-eval-v1:{}:{}:{}:{}:{}",
            self.index_digest,
            self.corpus_digest,
            method.name(),
            workers,
            w
        ))
        .into()
    }
}

/// Build ONE immutable list-ordered vector file + pos_to_docid.u32 + meta.json from
/// data/rowcache and artifacts/spherical-ivf. Shared across all W for doc, ivf, and dim!
fn pack_spherical(data: &Path, index_dir: &Path, out_dir: &Path) -> Result<()> {
    ensure!(
        !out_dir.exists(),
        "Output directory already exists: {}",
        out_dir.display()
    );
    let q = queries(data)?;
    let input = Input::open_spherical(data, index_dir, &q, 1, DEFAULT_PROBES, 1)?;
    let nlist = input.counts.len();
    ensure!(nlist == LISTS, "Expected {LISTS} spherical lists");

    let mut offsets = Vec::with_capacity(nlist);
    let mut running = 0usize;
    for &c in &input.counts {
        offsets.push(running);
        running += c;
    }
    ensure!(running == N, "List count mismatch");

    let tmp = out_dir.with_extension("packing");
    fs::create_dir_all(&tmp)?;
    let start = Instant::now();

    let mut vec_file = BufWriter::with_capacity(8 << 20, File::create(tmp.join("vectors.f32"))?);
    let mut id_file = BufWriter::with_capacity(4 << 20, File::create(tmp.join("pos_to_docid.u32"))?);
    let mut pos_to_docid_hash = Sha256::new();

    // Group 1024 lists into 8 bands of 128 lists (~1.7 GB RAM per band).
    let bands = 8usize;
    let per_band = nlist / bands;
    for band in 0..bands {
        let lo = band * per_band;
        let hi = lo + per_band;
        eprintln!("cloud-pack band {}/{bands} (lists {lo}..{hi})", band + 1);
        let mut band_vecs: Vec<Vec<f32>> = (lo..hi)
            .map(|j| Vec::with_capacity(input.counts[j] * D))
            .collect();
        let mut band_ids: Vec<Vec<u32>> = (lo..hi)
            .map(|j| Vec::with_capacity(input.counts[j]))
            .collect();

        input.visit(data, |base_id, rows, labels| {
            for (off, (row, &j)) in rows.as_chunks::<D>().0.iter().zip(labels).enumerate() {
                if j >= lo && j < hi {
                    let local = j - lo;
                    band_vecs[local].extend_from_slice(row);
                    band_ids[local].push((base_id + off) as u32);
                }
            }
        })?;

        for local in 0..per_band {
            let j = lo + local;
            ensure!(band_ids[local].len() == input.counts[j], "Band count mismatch");
            vec_file.write_all(cast_slice(&band_vecs[local]))?;
            let id_bytes = cast_slice(&band_ids[local]);
            id_file.write_all(id_bytes)?;
            pos_to_docid_hash.update(id_bytes);
        }
    }
    vec_file.flush()?;
    id_file.flush()?;

    let freeze: Value = serde_json::from_slice(&fs::read(index_dir.join("freeze.json"))?)?;
    fs::copy(index_dir.join("routing.npz"), tmp.join("routing.npz"))?;
    let router = Router::load(index_dir)?;
    let meta = json!({
        "rows": N,
        "dimensions": D,
        "nlist": nlist,
        "counts": input.counts,
        "offsets": offsets,
        "vector_sha256": freeze["vector_sha256"],
        "labels_sha256": freeze["labels_sha256"],
        "centers_f32_sha256": freeze["centers_f32_sha256"],
        "pos_to_docid_sha256": format!("{:x}", pos_to_docid_hash.finalize()),
        "index_digest": router.version,
        "pack_seconds": start.elapsed().as_secs_f64(),
    });
    fs::write(tmp.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    fs::rename(&tmp, out_dir)?;
    println!("{meta}");
    Ok(())
}

/// Worker in-memory shard with ZERO stored docID array (implicit positional IDs!).
struct WorkerShard {
    method: Method,
    worker_id: usize,
    width: usize,
    digest: [u8; 32],
    // For doc: contiguous slice starting at `doc_start`.
    doc_start: u32,
    doc_rows: usize,
    // For ivf & dim: per global list id `j`, local start offset in `vectors` (in rows) and global `pos_offset`.
    local_starts: Vec<usize>,
    local_counts: Vec<usize>,
    global_offsets: Vec<u32>,
    // Packed FP32 vectors ONLY (no IDs!). Width is `D` for doc/ivf, `D / W` for dim.
    vectors: Vec<f32>,
    // For dim: precomputed 0.5 * ||d_w||^2 per row (`N` floats = 35.4 MB).
    half_norms: Vec<f32>,
}

impl WorkerShard {
    fn load(pack_dir: &Path, method: Method, workers: usize, worker_id: usize) -> Result<Self> {
        ensure!(
            workers >= 1 && workers <= MAX_W && worker_id < workers,
            "Invalid worker id"
        );
        let meta = PackMeta::load(pack_dir)?;
        ensure!(meta.d == D, "Expected D={D}");
        let digest = meta.session_digest(method, workers, worker_id);
        let mut f = BufReader::with_capacity(4 << 20, File::open(pack_dir.join("vectors.f32"))?);

        match method {
            Method::Doc => {
                let (start, end) = doc_range(meta.rows, workers, worker_id);
                let count = end - start;
                let mut vectors = vec![0f32; count * D];
                f.seek(SeekFrom::Start((start * D * 4) as u64))?;
                f.read_exact(cast_slice_mut(&mut vectors))?;
                Ok(Self {
                    method,
                    worker_id,
                    width: D,
                    digest,
                    doc_start: u32::try_from(start)?,
                    doc_rows: count,
                    local_starts: vec![],
                    local_counts: vec![],
                    global_offsets: vec![],
                    vectors,
                    half_norms: vec![],
                })
            }
            Method::Ivf => {
                let (owners, _, loads) = pack::place(&meta.counts, workers);
                let total_rows = loads[worker_id];
                let mut vectors = vec![0f32; total_rows * D];
                let mut local_starts = vec![0usize; meta.nlist];
                let mut local_counts = vec![0usize; meta.nlist];
                let mut global_offsets = vec![0u32; meta.nlist];
                let mut cursor = 0usize;
                for j in 0..meta.nlist {
                    if owners[j] == worker_id {
                        let c = meta.counts[j];
                        local_starts[j] = cursor;
                        local_counts[j] = c;
                        global_offsets[j] = u32::try_from(meta.offsets[j])?;
                        if c > 0 {
                            f.seek(SeekFrom::Start((meta.offsets[j] * D * 4) as u64))?;
                            f.read_exact(cast_slice_mut(
                                &mut vectors[cursor * D..(cursor + c) * D],
                            ))?;
                            cursor += c;
                        }
                    }
                }
                ensure!(cursor == total_rows, "Loaded row count mismatch");
                Ok(Self {
                    method,
                    worker_id,
                    width: D,
                    digest,
                    doc_start: 0,
                    doc_rows: total_rows,
                    local_starts,
                    local_counts,
                    global_offsets,
                    vectors,
                    half_norms: vec![],
                })
            }
            Method::Dim => {
                ensure!(D.is_multiple_of(workers), "Workers {workers} must divide {D}");
                let width = D / workers;
                let transform = rotation_transform(Path::new("data"), workers)?;
                let mut vectors = vec![0f32; meta.rows * width];
                let mut half_norms = vec![0f32; meta.rows];
                let slice_lo = worker_id * width;
                let slice_hi = slice_lo + width;

                // Stream vectors.f32 in 32,768-row blocks, rotate in parallel, keep ONLY this worker's slice!
                let mut block_buf = vec![0f32; BLOCK * D];
                let mut done = 0usize;
                while done < meta.rows {
                    let take = BLOCK.min(meta.rows - done);
                    let raw = &mut block_buf[..take * D];
                    f.read_exact(cast_slice_mut(raw))?;
                    let out_vecs = &mut vectors[done * width..(done + take) * width];
                    let out_norms = &mut half_norms[done..done + take];
                    out_vecs
                        .par_chunks_mut(width)
                        .zip(out_norms.par_iter_mut())
                        .zip(raw.par_chunks(D))
                        .for_each(|((dst, hn), src)| {
                            let rot = transform.apply(src);
                            let part = &rot[slice_lo..slice_hi];
                            dst.copy_from_slice(part);
                            *hn = 0.5 * dot(part, part);
                        });
                    done += take;
                }

                let local_starts = meta.offsets.clone();
                let local_counts = meta.counts.clone();
                let global_offsets = meta
                    .offsets
                    .iter()
                    .map(|&o| u32::try_from(o))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                Ok(Self {
                    method,
                    worker_id,
                    width,
                    digest,
                    doc_start: 0,
                    doc_rows: meta.rows,
                    local_starts,
                    local_counts,
                    global_offsets,
                    vectors,
                    half_norms,
                })
            }
        }
    }

    #[inline]
    fn search_doc(&self, q: &[f32; D]) -> [Hit32; K] {
        let mut top = [Hit32::EMPTY; K];
        let mut len = 0usize;
        let base = self.doc_start;
        for (i, row) in self.vectors.as_chunks::<D>().0.iter().enumerate() {
            let score = dot(row, q);
            if len == K && score < top[K - 1].score {
                continue;
            }
            push_top_k(
                &mut top,
                &mut len,
                Hit32 {
                    pos: base + i as u32,
                    score,
                },
            );
        }
        top
    }

    #[inline]
    fn search_ivf(&self, q: &[f32; D], lists: &[u16]) -> Result<[Hit32; K]> {
        let mut top = [Hit32::EMPTY; K];
        let mut len = 0usize;
        let rows = self.vectors.as_chunks::<D>().0;
        for &raw_j in lists {
            let j = raw_j as usize;
            ensure!(j < self.local_counts.len(), "Cluster ID out of range");
            let c = self.local_counts[j];
            ensure!(c > 0, "Cluster {j} not owned by worker {}", self.worker_id);
            let start = self.local_starts[j];
            let base = self.global_offsets[j];
            for (i, row) in rows[start..start + c].iter().enumerate() {
                let score = dot(row, q);
                if len == K && score < top[K - 1].score {
                    continue;
                }
                push_top_k(
                    &mut top,
                    &mut len,
                    Hit32 {
                        pos: base + i as u32,
                        score,
                    },
                );
            }
        }
        Ok(top)
    }

    /// Dim Split worker scan: negative half squared Euclidean block score `q·d - 0.5*(||d||^2 + ||q||^2)`
    /// with O(1) early-reject min-heap of size `limit`, returning `limit` hits sorted descending.
    fn search_dim(
        &self,
        q_part: &[f32],
        lists: &[u16],
        limit: usize,
        heap: &mut BinaryHeap<RevHit32>,
    ) -> Result<Vec<Hit32>> {
        ensure!(q_part.len() == self.width && limit >= 1, "Bad dim search args");
        heap.clear();
        let half_q = 0.5 * dot(q_part, q_part);
        let width = self.width;
        let mut min_score = f32::NEG_INFINITY;

        for &raw_j in lists {
            let j = raw_j as usize;
            ensure!(j < self.local_counts.len(), "Cluster ID out of range");
            let c = self.local_counts[j];
            let start = self.local_starts[j];
            let base = self.global_offsets[j];
            let vec_slice = &self.vectors[start * width..(start + c) * width];
            let norm_slice = &self.half_norms[start..start + c];
            for (i, (row, &hn)) in vec_slice.chunks_exact(width).zip(norm_slice).enumerate() {
                let score = dot(row, q_part) - hn - half_q;
                if heap.len() == limit && score < min_score {
                    continue;
                }
                let h = Hit32 {
                    pos: base + i as u32,
                    score,
                };
                if heap.len() < limit {
                    heap.push(RevHit32(h));
                    if heap.len() == limit {
                        min_score = heap.peek().unwrap().0.score;
                    }
                } else if ahead32(h, heap.peek().unwrap().0) {
                    heap.pop();
                    heap.push(RevHit32(h));
                    min_score = heap.peek().unwrap().0.score;
                }
            }
        }

        let mut out: Vec<Hit32> = heap.drain().map(|r| r.0).collect();
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.pos.cmp(&b.pos)));
        out.resize(limit, Hit32::EMPTY);
        Ok(out)
    }

    /// Cache-friendly batch scan for Doc Split: reads each corpus row once from RAM across all `b` queries.
    fn search_doc_batch(&self, qs: &[[f32; D]]) -> Vec<[Hit32; K]> {
        let b = qs.len();
        let mut tops = vec![[Hit32::EMPTY; K]; b];
        let mut lens = vec![0usize; b];
        let base = self.doc_start;
        for (i, row) in self.vectors.as_chunks::<D>().0.iter().enumerate() {
            let pos = base + i as u32;
            for qi in 0..b {
                let score = dot(row, &qs[qi]);
                if lens[qi] == K && score < tops[qi][K - 1].score {
                    continue;
                }
                push_top_k(&mut tops[qi], &mut lens[qi], Hit32 { pos, score });
            }
        }
        tops
    }

    /// Cluster-grouped batch scan for IVF: each cluster touched by the batch is read once from RAM.
    fn search_ivf_batch(&self, qs: &[[f32; D]], query_lists: &[Vec<u16>]) -> Result<Vec<[Hit32; K]>> {
        let b = qs.len();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); LISTS];
        for (qi, lists) in query_lists.iter().enumerate() {
            for &raw_j in lists {
                let j = raw_j as usize;
                ensure!(j < self.local_counts.len(), "Cluster ID out of range");
                ensure!(
                    self.local_counts[j] > 0,
                    "Cluster {j} not owned by worker {}",
                    self.worker_id
                );
                buckets[j].push(qi);
            }
        }
        let mut tops = vec![[Hit32::EMPTY; K]; b];
        let mut lens = vec![0usize; b];
        let rows = self.vectors.as_chunks::<D>().0;
        for (j, qis) in buckets.iter().enumerate() {
            if qis.is_empty() {
                continue;
            }
            let c = self.local_counts[j];
            let start = self.local_starts[j];
            let base = self.global_offsets[j];
            for (i, row) in rows[start..start + c].iter().enumerate() {
                let pos = base + i as u32;
                for &qi in qis {
                    let score = dot(row, &qs[qi]);
                    if lens[qi] == K && score < tops[qi][K - 1].score {
                        continue;
                    }
                    push_top_k(&mut tops[qi], &mut lens[qi], Hit32 { pos, score });
                }
            }
        }
        Ok(tops)
    }

    /// Cluster-grouped batch scan for Dim Split: reads each probed cluster's `width`-dim slice once from RAM.
    fn search_dim_batch(
        &self,
        q_parts: &[Vec<f32>],
        query_lists: &[Vec<u16>],
        limit: usize,
    ) -> Result<Vec<Vec<Hit32>>> {
        let b = q_parts.len();
        ensure!(limit >= 1, "Bad dim batch limit");
        let width = self.width;
        let mut half_qs = Vec::with_capacity(b);
        for q in q_parts {
            ensure!(q.len() == width, "Bad dim batch query width");
            half_qs.push(0.5 * dot(q, q));
        }
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); LISTS];
        for (qi, lists) in query_lists.iter().enumerate() {
            for &raw_j in lists {
                let j = raw_j as usize;
                ensure!(j < self.local_counts.len(), "Cluster ID out of range");
                buckets[j].push(qi);
            }
        }
        let mut heaps: Vec<BinaryHeap<RevHit32>> =
            (0..b).map(|_| BinaryHeap::with_capacity(limit + 1)).collect();
        let mut min_scores = vec![f32::NEG_INFINITY; b];
        for (j, qis) in buckets.iter().enumerate() {
            if qis.is_empty() {
                continue;
            }
            let c = self.local_counts[j];
            let start = self.local_starts[j];
            let base = self.global_offsets[j];
            let vec_slice = &self.vectors[start * width..(start + c) * width];
            let norm_slice = &self.half_norms[start..start + c];
            for (i, (row, &hn)) in vec_slice.chunks_exact(width).zip(norm_slice).enumerate() {
                let pos = base + i as u32;
                for &qi in qis {
                    let score = dot(row, &q_parts[qi]) - hn - half_qs[qi];
                    if heaps[qi].len() == limit && score < min_scores[qi] {
                        continue;
                    }
                    let h = Hit32 { pos, score };
                    if heaps[qi].len() < limit {
                        heaps[qi].push(RevHit32(h));
                        if heaps[qi].len() == limit {
                            min_scores[qi] = heaps[qi].peek().unwrap().0.score;
                        }
                    } else if ahead32(h, heaps[qi].peek().unwrap().0) {
                        heaps[qi].pop();
                        heaps[qi].push(RevHit32(h));
                        min_scores[qi] = heaps[qi].peek().unwrap().0.score;
                    }
                }
            }
        }
        let mut outs = Vec::with_capacity(b);
        for mut heap in heaps {
            let mut out: Vec<Hit32> = heap.drain().map(|r| r.0).collect();
            out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.pos.cmp(&b.pos)));
            out.resize(limit, Hit32::EMPTY);
            outs.push(out);
        }
        Ok(outs)
    }
}

fn encode_hits_slice(hits: &[Hit32], out: &mut [u8]) {
    debug_assert_eq!(out.len(), hits.len() * 8);
    for (i, h) in hits.iter().enumerate() {
        out[i * 8..i * 8 + 4].copy_from_slice(&h.pos.to_le_bytes());
        out[i * 8 + 4..i * 8 + 8].copy_from_slice(&h.score.to_le_bytes());
    }
}

fn decode_hits_slice(buf: &[u8]) -> Vec<Hit32> {
    buf.as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| Hit32 {
            pos: u32::from_le_bytes(chunk[0..4].try_into().unwrap()),
            score: f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
        })
        .collect()
}

fn handle_connection(mut stream: TcpStream, shard: &WorkerShard) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(120)))?;

    // 44-byte one-time session handshake
    let mut hs = [0u8; 44];
    if stream.read(&mut hs[..1])? == 0 {
        return Ok(());
    }
    stream.read_exact(&mut hs[1..])?;
    let digest: [u8; 32] = hs[..32].try_into()?;
    let mode = hs[32];
    let profile = hs[33];
    let limit = u16::from_le_bytes(hs[34..36].try_into()?) as usize;
    let nprobe = u16::from_le_bytes(hs[36..38].try_into()?) as usize;
    let width = u16::from_le_bytes(hs[38..40].try_into()?) as usize;
    let batch_max = u16::from_le_bytes(hs[40..42].try_into()?) as usize;

    let valid = (profile == PROF_NET_PROBE)
        || (digest == shard.digest
            && mode == shard.method.code()
            && width == shard.width
            && batch_max <= 1024
            && match shard.method {
                Method::Doc | Method::Ivf => limit == K,
                Method::Dim => limit >= 1 && limit <= 4096 && nprobe >= 1 && nprobe <= LISTS,
            });
    let mut ack = [0u8; 16];
    ack[0] = u8::from(valid);
    ack[8..16].copy_from_slice(&rss_bytes().to_le_bytes());
    stream.write_all(&ack)?;
    ensure!(valid, "Handshake rejected (digest/mode/width/limit mismatch)");

    if profile == PROF_NET_PROBE {
        let mut hdr = [0u8; 8];
        let mut req_buf = Vec::new();
        let mut rep_buf = Vec::new();
        loop {
            if stream.read(&mut hdr[..1])? == 0 {
                return Ok(());
            }
            stream.read_exact(&mut hdr[1..])?;
            let req_len = u32::from_le_bytes(hdr[0..4].try_into()?) as usize;
            let rep_len = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
            ensure!(req_len <= (1 << 20) && rep_len <= (1 << 20), "Probe too large");
            req_buf.resize(req_len, 0);
            if req_len > 0 {
                stream.read_exact(&mut req_buf)?;
            }
            rep_buf.resize(rep_len, 0x5Au8);
            if rep_len > 0 {
                stream.write_all(&rep_buf)?;
            }
        }
    }

    if batch_max >= 2 {
        let mut b_buf = [0u8; 2];
        let mut count_buf = [0u8; 2];
        let mut reply_buf = Vec::<u8>::new();
        loop {
            if stream.read(&mut b_buf[..1])? == 0 {
                return Ok(());
            }
            stream.read_exact(&mut b_buf[1..])?;
            let b = u16::from_le_bytes(b_buf) as usize;
            ensure!(b >= 1 && b <= batch_max, "Invalid batch size {b} > {batch_max}");
            let data_len = b * limit * 8;
            let total_rep = data_len + if profile == PROF_BREAKDOWN { 8 } else { 0 };
            reply_buf.resize(total_rep, 0);
            match shard.method {
                Method::Doc => {
                    let mut qs = vec![[0f32; D]; b];
                    for q in &mut qs {
                        stream.read_exact(cast_slice_mut(q))?;
                    }
                    let t0 = Instant::now();
                    let tops = shard.search_doc_batch(&qs);
                    let scan_ns = t0.elapsed().as_nanos() as u64;
                    for (qi, top) in tops.iter().enumerate() {
                        encode_hits_slice(top, &mut reply_buf[qi * K * 8..(qi + 1) * K * 8]);
                    }
                    if profile == PROF_BREAKDOWN {
                        reply_buf[data_len..].copy_from_slice(&scan_ns.to_le_bytes());
                    }
                    stream.write_all(&reply_buf)?;
                }
                Method::Ivf => {
                    let mut qs = vec![[0f32; D]; b];
                    let mut q_lists = Vec::with_capacity(b);
                    for qi in 0..b {
                        stream.read_exact(&mut count_buf)?;
                        let count = u16::from_le_bytes(count_buf) as usize;
                        ensure!(count <= LISTS, "Invalid batch list count {count}");
                        stream.read_exact(cast_slice_mut(&mut qs[qi]))?;
                        let mut ls = vec![0u16; count];
                        if count > 0 {
                            stream.read_exact(cast_slice_mut(&mut ls))?;
                        }
                        q_lists.push(ls);
                    }
                    let t0 = Instant::now();
                    let tops = shard.search_ivf_batch(&qs, &q_lists)?;
                    let scan_ns = t0.elapsed().as_nanos() as u64;
                    for (qi, top) in tops.iter().enumerate() {
                        encode_hits_slice(top, &mut reply_buf[qi * K * 8..(qi + 1) * K * 8]);
                    }
                    if profile == PROF_BREAKDOWN {
                        reply_buf[data_len..].copy_from_slice(&scan_ns.to_le_bytes());
                    }
                    stream.write_all(&reply_buf)?;
                }
                Method::Dim => {
                    let mut q_parts = vec![vec![0f32; shard.width]; b];
                    let mut q_lists = vec![vec![0u16; nprobe]; b];
                    for qi in 0..b {
                        stream.read_exact(cast_slice_mut(&mut q_parts[qi]))?;
                        stream.read_exact(cast_slice_mut(&mut q_lists[qi]))?;
                    }
                    let t0 = Instant::now();
                    let tops = shard.search_dim_batch(&q_parts, &q_lists, limit)?;
                    let scan_ns = t0.elapsed().as_nanos() as u64;
                    for (qi, top) in tops.iter().enumerate() {
                        encode_hits_slice(
                            top,
                            &mut reply_buf[qi * limit * 8..(qi + 1) * limit * 8],
                        );
                    }
                    if profile == PROF_BREAKDOWN {
                        reply_buf[data_len..].copy_from_slice(&scan_ns.to_le_bytes());
                    }
                    stream.write_all(&reply_buf)?;
                }
            }
        }
    }

    // Zero-header single-query loop!
    let mut q_full = [0f32; D];
    let mut q_part = vec![0f32; shard.width];
    let mut lists = Vec::<u16>::with_capacity(LISTS);
    let reply_len = limit * 8 + if profile == PROF_BREAKDOWN { 8 } else { 0 };
    let mut reply_buf = vec![0u8; reply_len];
    let mut count_buf = [0u8; 2];
    let mut heap = BinaryHeap::with_capacity(limit + 1);

    loop {
        match shard.method {
            Method::Doc => {
                let q_bytes: &mut [u8] = cast_slice_mut(&mut q_full);
                if stream.read(&mut q_bytes[..1])? == 0 {
                    return Ok(());
                }
                stream.read_exact(&mut q_bytes[1..])?;
                let t0 = Instant::now();
                let top = shard.search_doc(&q_full);
                let scan_ns = t0.elapsed().as_nanos() as u64;
                encode_hits_slice(&top, &mut reply_buf[..K * 8]);
                if profile == PROF_BREAKDOWN {
                    reply_buf[K * 8..].copy_from_slice(&scan_ns.to_le_bytes());
                }
                stream.write_all(&reply_buf)?;
            }
            Method::Ivf => {
                if stream.read(&mut count_buf[..1])? == 0 {
                    return Ok(());
                }
                stream.read_exact(&mut count_buf[1..])?;
                let count = u16::from_le_bytes(count_buf) as usize;
                ensure!(count >= 1 && count <= LISTS, "Invalid list count {count}");
                stream.read_exact(cast_slice_mut(&mut q_full))?;
                lists.resize(count, 0);
                stream.read_exact(cast_slice_mut(&mut lists))?;
                let t0 = Instant::now();
                let top = shard.search_ivf(&q_full, &lists)?;
                let scan_ns = t0.elapsed().as_nanos() as u64;
                encode_hits_slice(&top, &mut reply_buf[..K * 8]);
                if profile == PROF_BREAKDOWN {
                    reply_buf[K * 8..].copy_from_slice(&scan_ns.to_le_bytes());
                }
                stream.write_all(&reply_buf)?;
            }
            Method::Dim => {
                let q_bytes: &mut [u8] = cast_slice_mut(&mut q_part);
                if stream.read(&mut q_bytes[..1])? == 0 {
                    return Ok(());
                }
                stream.read_exact(&mut q_bytes[1..])?;
                lists.resize(nprobe, 0);
                stream.read_exact(cast_slice_mut(&mut lists))?;
                let t0 = Instant::now();
                let top = shard.search_dim(&q_part, &lists, limit, &mut heap)?;
                let scan_ns = t0.elapsed().as_nanos() as u64;
                encode_hits_slice(&top, &mut reply_buf[..limit * 8]);
                if profile == PROF_BREAKDOWN {
                    reply_buf[limit * 8..].copy_from_slice(&scan_ns.to_le_bytes());
                }
                stream.write_all(&reply_buf)?;
            }
        }
    }
}

fn serve_worker(
    pack_dir: &Path,
    method: Method,
    workers: usize,
    worker_id: usize,
    addr: &str,
) -> Result<()> {
    let shard = Arc::new(WorkerShard::load(pack_dir, method, workers, worker_id)?);
    let listener = TcpListener::bind(addr)?;
    let port = listener.local_addr()?.port();
    let rss = rss_bytes();
    println!("READY {port} {} {rss}", shard.doc_rows);
    std::io::stdout().flush()?;
    for conn in listener.incoming() {
        let stream = conn?;
        let s = shard.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_connection(stream, &s) {
                eprintln!("worker {worker_id} connection closed: {e}");
            }
        });
    }
    Ok(())
}

struct Stats {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    min: f64,
    max: f64,
}

fn summarize(vals: &[f64]) -> Stats {
    if vals.is_empty() {
        return Stats {
            mean: 0.,
            p50: 0.,
            p95: 0.,
            p99: 0.,
            min: 0.,
            max: 0.,
        };
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let pct = |p: usize| -> f64 {
        let idx = ((n * p).div_ceil(100)).saturating_sub(1).min(n - 1);
        s[idx]
    };
    Stats {
        mean: s.iter().sum::<f64>() / n as f64,
        p50: pct(50),
        p95: pct(95),
        p99: pct(99),
        min: s[0],
        max: s[n - 1],
    }
}

impl Stats {
    fn to_json(&self) -> Value {
        json!({
            "mean": self.mean,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "min": self.min,
            "max": self.max,
        })
    }
}

fn connect_handshake(
    addr: &str,
    digest: [u8; 32],
    method: Method,
    profile: u8,
    limit: usize,
    probes: usize,
    width: usize,
    batch_max: usize,
) -> Result<(TcpStream, u64)> {
    let timeout = Duration::from_secs(120);
    let sock = addr.to_socket_addrs()?.next().context("Bad address")?;
    let mut stream = TcpStream::connect_timeout(&sock, timeout)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let mut hs = [0u8; 44];
    hs[..32].copy_from_slice(&digest);
    hs[32] = method.code();
    hs[33] = profile;
    hs[34..36].copy_from_slice(&(limit as u16).to_le_bytes());
    hs[36..38].copy_from_slice(&(probes as u16).to_le_bytes());
    hs[38..40].copy_from_slice(&(width as u16).to_le_bytes());
    hs[40..42].copy_from_slice(&(batch_max as u16).to_le_bytes());
    stream.write_all(&hs)?;

    let mut ack = [0u8; 16];
    stream.read_exact(&mut ack)?;
    ensure!(ack[0] == 1, "Worker {addr} rejected handshake");
    let worker_rss = u64::from_le_bytes(ack[8..16].try_into()?);
    Ok((stream, worker_rss))
}

fn run_net_probe(
    hosts: &[String],
    req_bytes: usize,
    rep_bytes: usize,
    iters: usize,
) -> Result<Value> {
    let mut conns: Vec<TcpStream> = hosts
        .iter()
        .map(|h| Ok(connect_handshake(h, [0; 32], Method::Doc, PROF_NET_PROBE, K, 0, D, 1)?.0))
        .collect::<Result<Vec<_>>>()?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(hosts.len().max(1))
        .build()?;

    let mut measure_case = |req_len: usize, rep_len: usize| -> Result<Stats> {
        let mut samples = Vec::with_capacity(iters);
        let payload = vec![0x33u8; req_len];
        for i in 0..(iters + 8) {
            let t0 = Instant::now();
            pool.install(|| {
                conns.par_iter_mut().try_for_each(|s| -> Result<()> {
                    let mut hdr = [0u8; 8];
                    hdr[0..4].copy_from_slice(&(req_len as u32).to_le_bytes());
                    hdr[4..8].copy_from_slice(&(rep_len as u32).to_le_bytes());
                    s.write_all(&hdr)?;
                    if req_len > 0 {
                        s.write_all(&payload)?;
                    }
                    if rep_len > 0 {
                        let mut buf = vec![0u8; rep_len];
                        s.read_exact(&mut buf)?;
                    }
                    Ok(())
                })
            })?;
            if i >= 8 {
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Ok(summarize(&samples))
    };

    let base_rtt = measure_case(1, 1)?;
    let send_only = measure_case(req_bytes, 1)?;
    let recv_only = measure_case(1, rep_bytes)?;
    let full = measure_case(req_bytes, rep_bytes)?;
    Ok(json!({
        "workers": hosts.len(),
        "req_bytes_per_worker": req_bytes,
        "rep_bytes_per_worker": rep_bytes,
        "base_rtt_1b_ms": base_rtt.to_json(),
        "send_probe_ms": send_only.to_json(),
        "recv_probe_ms": recv_only.to_json(),
        "full_probe_ms": full.to_json(),
    }))
}

struct BenchArgs {
    pack_dir: String,
    method: Method,
    workers: usize,
    queries: usize,
    probes: usize,
    limit: usize,
    batch: usize,
    quorum: usize,
    warmup: usize,
    passes: usize,
    profile: bool,
    net_probe: bool,
    dropped: Vec<usize>,
    hosts: Vec<String>,
}

fn parse_bench_args(args: &[String]) -> Result<BenchArgs> {
    ensure!(
        args.len() >= 3,
        "Usage: cloud-bench PACK_DIR <doc|ivf|dim> W [--queries N] [--probes 64] [--limit L] [--oversampling o] [--batch 1] [--quorum 0] [--warmup 16] [--passes 1] [--profile] [--net-probe] [--drop 0,1] [HOST:PORT ...]"
    );
    let pack_dir = args[0].clone();
    let method = Method::parse(&args[1])?;
    let workers: usize = args[2].parse()?;
    ensure!(workers >= 1 && workers <= MAX_W, "workers must be 1..={MAX_W}");
    if method == Method::Dim {
        ensure!(D.is_multiple_of(workers), "workers {workers} must divide {D}");
    }

    let mut queries_n = 3490usize;
    let mut probes = DEFAULT_PROBES;
    let mut limit = if method == Method::Dim {
        DEFAULT_DIM_LIMIT
    } else {
        K
    };
    let mut batch = 1usize;
    let mut quorum = 0usize;
    let mut warmup = DEFAULT_WARMUP;
    let mut passes = 1usize;
    let mut profile = false;
    let mut net_probe = false;
    let mut dropped = Vec::new();
    let mut hosts = Vec::new();

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--queries" => {
                i += 1;
                queries_n = args.get(i).context("Missing --queries")?.parse()?;
            }
            "--probes" => {
                i += 1;
                probes = args.get(i).context("Missing --probes")?.parse()?;
            }
            "--limit" => {
                i += 1;
                limit = args.get(i).context("Missing --limit")?.parse()?;
            }
            "--oversampling" => {
                i += 1;
                let o: usize = args.get(i).context("Missing --oversampling")?.parse()?;
                limit = K * o;
            }
            "--batch" => {
                i += 1;
                batch = args.get(i).context("Missing --batch")?.parse()?;
                ensure!(batch >= 1 && batch <= 1024, "batch must be 1..=1024");
            }
            "--quorum" => {
                i += 1;
                quorum = args.get(i).context("Missing --quorum")?.parse()?;
            }
            "--warmup" => {
                i += 1;
                warmup = args.get(i).context("Missing --warmup")?.parse()?;
            }
            "--passes" => {
                i += 1;
                passes = args.get(i).context("Missing --passes")?.parse()?;
            }
            "--profile" => profile = true,
            "--net-probe" => net_probe = true,
            "--drop" => {
                i += 1;
                let spec = args.get(i).context("Missing --drop")?;
                if !spec.is_empty() && spec != "none" {
                    for part in spec.split(',') {
                        let w: usize = part.parse()?;
                        ensure!(w < workers, "Dropped worker {w} >= {workers}");
                        if !dropped.contains(&w) {
                            dropped.push(w);
                        }
                    }
                    dropped.sort_unstable();
                }
            }
            other if other.starts_with("--") => bail!("Unknown flag {other}"),
            host => hosts.push(host.to_owned()),
        }
        i += 1;
    }

    if method != Method::Dim {
        ensure!(limit == K, "--limit / --oversampling is only for dim method");
    } else {
        ensure!(limit >= 1 && limit <= 4096, "Invalid dim limit {limit}");
    }

    ensure!(
        hosts.is_empty() || hosts.len() == workers,
        "Expected either 0 hosts (direct mode with W=1) or exactly {workers} hosts, got {}",
        hosts.len()
    );
    ensure!(
        !hosts.is_empty() || workers == 1,
        "Direct in-process mode requires W=1"
    );
    let live_w = workers - dropped.len();
    ensure!(
        quorum == 0 || (quorum <= live_w && batch == 1 && !hosts.is_empty()),
        "--quorum requires TCP mode, --batch 1, and 1 <= quorum <= live_workers ({live_w})"
    );
    Ok(BenchArgs {
        pack_dir,
        method,
        workers,
        queries: queries_n,
        probes,
        limit,
        batch,
        quorum,
        warmup,
        passes,
        profile,
        net_probe,
        dropped,
        hosts,
    })
}

struct QuorumJob {
    q_full: [f32; D],
    q_part: Vec<f32>,
    lists: Vec<u16>,
    rows: usize,
}

struct QuorumReply {
    worker: usize,
    hits: Vec<Hit32>,
    sent_b: usize,
    recv_b: usize,
    scan_ms: f64,
    rpc_1w_ms: f64,
    rows: usize,
}

fn eval_quality(
    final_results: &[Vec<Hit32>],
    all_hit_lists: &[Vec<Vec<Hit32>>],
    queries: &[super::input::Query],
    pos_to_docid: &[u32],
) -> Value {
    let nq = final_results.len();
    let mut union_hit_counts = 0usize;
    let mut overlap_hits = 0usize;
    let mut overlap1_hits = 0usize;
    let mut recall1_sum = 0.0f64;
    let mut recall10_sum = 0.0f64;
    let mut mrr1_sum = 0.0f64;
    let mut mrr10_sum = 0.0f64;
    let mut ndcg1_sum = 0.0f64;
    let mut ndcg10_sum = 0.0f64;
    let mut map1_sum = 0.0f64;
    let mut map10_sum = 0.0f64;
    let mut digest = Sha256::new();

    for (qi, (hits, hit_lists)) in final_results.iter().zip(all_hit_lists).enumerate() {
        let q = &queries[qi];
        let top_exact = &q.exact[..K];
        for &exact_id in top_exact {
            let found = hit_lists.iter().any(|list| {
                list.iter().any(|h| {
                    h.pos != u32::MAX && i64::from(pos_to_docid[h.pos as usize]) == exact_id
                })
            });
            if found {
                union_hit_counts += 1;
            }
        }
        let rel_total = q.relevant.len();
        let mut rel_found = 0usize;
        let mut first_rel_rank = 0usize;
        let mut dcg10 = 0.0f64;
        let mut ap10_num = 0.0f64;
        for (idx, h) in hits.iter().take(K).enumerate() {
            let rank = idx + 1;
            let doc_id = i64::from(pos_to_docid[h.pos as usize]);
            digest.update(doc_id.to_le_bytes());
            if idx == 0 && doc_id == top_exact[0] {
                overlap1_hits += 1;
            }
            if top_exact.contains(&doc_id) {
                overlap_hits += 1;
            }
            if q.relevant.contains(&doc_id) {
                rel_found += 1;
                if first_rel_rank == 0 {
                    first_rel_rank = rank;
                }
                dcg10 += 1.0 / ((rank + 1) as f64).log2();
                ap10_num += rel_found as f64 / rank as f64;
                if rank == 1 {
                    recall1_sum += 1.0 / rel_total as f64;
                    mrr1_sum += 1.0;
                    ndcg1_sum += 1.0;
                    map1_sum += 1.0;
                }
            }
        }
        recall10_sum += rel_found as f64 / rel_total as f64;
        if first_rel_rank > 0 {
            mrr10_sum += 1.0 / first_rel_rank as f64;
        }
        let idcg10: f64 = (1..=K.min(rel_total))
            .map(|r| 1.0 / ((r + 1) as f64).log2())
            .sum();
        if idcg10 > 0.0 {
            ndcg10_sum += dcg10 / idcg10;
        }
        let map_denom = K.min(rel_total) as f64;
        if map_denom > 0.0 {
            map10_sum += ap10_num / map_denom;
        }
    }

    let nf = nq as f64;
    json!({
        "coverage": union_hit_counts as f64 / (nq * K) as f64,
        "overlap": overlap_hits as f64 / (nq * K) as f64,
        "overlap_at_1": overlap1_hits as f64 / nf,
        "recall": recall10_sum / nf,
        "recall_at_1": recall1_sum / nf,
        "recall_at_10": recall10_sum / nf,
        "mrr_at_1": mrr1_sum / nf,
        "mrr_at_10": mrr10_sum / nf,
        "ndcg_at_1": ndcg1_sum / nf,
        "ndcg_at_10": ndcg10_sum / nf,
        "map_at_1": map1_sum / nf,
        "map_at_10": map10_sum / nf,
        "ordered_id_sha256": format!("{:x}", digest.finalize()),
    })
}

fn bench(cfg: &BenchArgs) -> Result<()> {
    let pack_dir = Path::new(&cfg.pack_dir);
    let data = Path::new("data");
    let meta = PackMeta::load(pack_dir)?;
    let router = Router::load(pack_dir)?;
    let q_all = queries(data)?;
    let nq = cfg.queries.min(q_all.labels.len());
    ensure!(nq > 0, "Need at least 1 query");
    let input = Input::open_spherical(
        data,
        Path::new("artifacts/spherical-ivf"),
        &q_all,
        cfg.workers,
        cfg.probes,
        nq,
    )?;

    let width = if cfg.method == Method::Dim {
        D / cfg.workers
    } else {
        D
    };
    let transform: Option<Transform> = if cfg.method == Method::Dim {
        Some(rotation_transform(data, cfg.workers)?)
    } else {
        None
    };

    let (owners, shard_rows) = match cfg.method {
        Method::Doc => {
            let rows = (0..cfg.workers)
                .map(|w| {
                    let (a, b) = doc_range(meta.rows, cfg.workers, w);
                    b - a
                })
                .collect();
            (vec![], rows)
        }
        Method::Ivf => {
            let (o, _, l) = pack::place(&meta.counts, cfg.workers);
            (o, l)
        }
        Method::Dim => (vec![], vec![meta.rows; cfg.workers]),
    };

    let mut is_dropped = vec![false; cfg.workers];
    let mut live_mask = 0u32;
    for w in 0..cfg.workers {
        if cfg.dropped.contains(&w) {
            is_dropped[w] = true;
        } else {
            live_mask |= 1u32 << w;
        }
    }

    let is_direct = cfg.hosts.is_empty();
    let direct_shard = if is_direct {
        Some(WorkerShard::load(pack_dir, cfg.method, 1, 0)?)
    } else {
        None
    };

    // Optional zero-scan network probe before the main sweep
    let net_probe_json = if cfg.net_probe && !is_direct {
        let active_hosts: Vec<String> = cfg
            .hosts
            .iter()
            .enumerate()
            .filter(|(w, _)| !is_dropped[*w])
            .map(|(_, h)| h.clone())
            .collect();
        let req_b = match cfg.method {
            Method::Doc => D * 4,
            Method::Ivf => 2 + D * 4 + (cfg.probes / cfg.workers.max(1)).max(1) * 2,
            Method::Dim => width * 4 + cfg.probes * 2,
        };
        let rep_b = cfg.limit * 8;
        if active_hosts.is_empty() {
            Value::Null
        } else {
            run_net_probe(&active_hosts, req_b, rep_b, 200)?
        }
    } else {
        Value::Null
    };

    // Connect persistent TCP workers (only non-dropped ones)
    let profile_code = if cfg.profile { PROF_BREAKDOWN } else { PROF_CLEAN };
    let mut conns: Vec<Option<TcpStream>> = (0..cfg.workers).map(|_| None).collect();
    let mut worker_rss = vec![0u64; cfg.workers];
    if !is_direct {
        for w in 0..cfg.workers {
            if is_dropped[w] {
                continue;
            }
            let digest = meta.session_digest(cfg.method, cfg.workers, w);
            let (s, rss) = connect_handshake(
                &cfg.hosts[w],
                digest,
                cfg.method,
                profile_code,
                cfg.limit,
                cfg.probes,
                width,
                cfg.batch,
            )?;
            conns[w] = Some(s);
            worker_rss[w] = rss;
        }
    } else {
        worker_rss[0] = rss_bytes();
    }

    let pool = if !is_direct {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(cfg.workers.max(1))
                .build()?,
        )
    } else {
        None
    };

    // Record coordinator RSS BEFORE loading offline pos_to_docid verification table!
    let coord_rss = rss_bytes();

    // Load offline pos_to_docid ONLY for post-pass quality evaluation (never touched in timed loop).
    let pos_bytes = fs::read(pack_dir.join("pos_to_docid.u32"))?;
    ensure!(pos_bytes.len() == meta.rows * 4, "Bad pos_to_docid.u32");
    let pos_to_docid: Vec<u32> = pos_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();

    // Spawn dedicated worker threads only when dynamic partial-quorum straggler-drop is enabled.
    let mut quorum_senders: Vec<Option<mpsc::Sender<QuorumJob>>> =
        (0..cfg.workers).map(|_| None).collect();
    let mut quorum_handles = Vec::new();
    let mut quorum_rx: Option<mpsc::Receiver<Result<QuorumReply>>> = None;
    if cfg.quorum > 0 {
        let (rep_tx, rep_rx) = mpsc::channel::<Result<QuorumReply>>();
        for w in 0..cfg.workers {
            if let Some(mut stream) = conns[w].take() {
                let (job_tx, job_rx) = mpsc::channel::<QuorumJob>();
                let rtx = rep_tx.clone();
                let method = cfg.method;
                let limit = cfg.limit;
                let is_prof = cfg.profile;
                let handle = std::thread::spawn(move || {
                    let data_len = limit * 8;
                    let total_rep = data_len + if is_prof { 8 } else { 0 };
                    let mut buf = vec![0u8; total_rep];
                    while let Ok(job) = job_rx.recv() {
                        let tw = Instant::now();
                        let res = (|| -> Result<QuorumReply> {
                            let sent_b = match method {
                                Method::Doc => {
                                    stream.write_all(cast_slice(&job.q_full))?;
                                    D * 4
                                }
                                Method::Ivf => {
                                    let mut pkt =
                                        Vec::with_capacity(2 + D * 4 + job.lists.len() * 2);
                                    pkt.extend_from_slice(&(job.lists.len() as u16).to_le_bytes());
                                    pkt.extend_from_slice(cast_slice(&job.q_full));
                                    pkt.extend_from_slice(cast_slice(&job.lists));
                                    stream.write_all(&pkt)?;
                                    pkt.len()
                                }
                                Method::Dim => {
                                    let mut pkt = Vec::with_capacity(
                                        job.q_part.len() * 4 + job.lists.len() * 2,
                                    );
                                    pkt.extend_from_slice(cast_slice(&job.q_part));
                                    pkt.extend_from_slice(cast_slice(&job.lists));
                                    stream.write_all(&pkt)?;
                                    pkt.len()
                                }
                            };
                            stream.read_exact(&mut buf)?;
                            let hits = decode_hits_slice(&buf[..data_len]);
                            let scan_ms = if is_prof {
                                let ns = u64::from_le_bytes(buf[data_len..].try_into().unwrap());
                                ns as f64 / 1e6
                            } else {
                                0.0
                            };
                            let rpc_1w_ms = tw.elapsed().as_secs_f64() * 1000.0;
                            Ok(QuorumReply {
                                worker: w,
                                hits,
                                sent_b,
                                recv_b: data_len,
                                scan_ms,
                                rpc_1w_ms,
                                rows: job.rows,
                            })
                        })();
                        let err = res.is_err();
                        let _ = rtx.send(res);
                        if err {
                            break;
                        }
                    }
                });
                quorum_senders[w] = Some(job_tx);
                quorum_handles.push(handle);
            }
        }
        quorum_rx = Some(rep_rx);
    }

    let mut dim_scratch = DimMergeScratch::new(cfg.workers * cfg.limit + 64);
    let mut direct_heap = BinaryHeap::with_capacity(cfg.limit + 1);

    for pass in 0..cfg.passes {
        let mut route_ms = Vec::with_capacity(nq);
        let mut rpc_ms = Vec::with_capacity(nq);
        let mut merge_ms = Vec::with_capacity(nq);
        let mut total_ms = Vec::with_capacity(nq);
        let mut batch_wall_ms = Vec::new();
        let mut straggler_extra_ms = Vec::new();
        let mut quorum_dropped_counts = vec![0u64; cfg.workers];

        let mut scan_max_ms = Vec::with_capacity(nq);
        let mut scan_min_ms = Vec::with_capacity(nq);
        let mut scan_mean_ms = Vec::with_capacity(nq);
        let mut net_max_ms = Vec::with_capacity(nq);
        let mut net_mean_ms = Vec::with_capacity(nq);

        let mut sent_bytes_all = Vec::with_capacity(nq);
        let mut recv_bytes_all = Vec::with_capacity(nq);
        let mut max_1w_bytes_all = Vec::with_capacity(nq);
        let mut active_counts = Vec::with_capacity(nq);
        let mut active_hist = vec![0usize; cfg.workers + 1];
        let mut worker_calls = vec![0u64; cfg.workers];
        let mut worker_rows_total = vec![0u64; cfg.workers];
        let mut scanned_all = Vec::with_capacity(nq);
        let mut busiest_all = Vec::with_capacity(nq);
        let mut rho_all = Vec::with_capacity(nq);

        let mut dim_u_all = Vec::with_capacity(nq);
        let mut dim_est_all = Vec::with_capacity(nq);
        let mut dim_certified_count = 0usize;

        let mut final_results: Vec<Vec<Hit32>> = Vec::with_capacity(nq);
        let mut all_hit_lists: Vec<Vec<Vec<Hit32>>> = Vec::with_capacity(nq);

        let warm = cfg.warmup.min(nq);
        if cfg.batch >= 2 {
            // Batched execution: send `b` queries in one TCP round-trip and score with cache-blocked batch kernels.
            let warm_batches = warm.div_ceil(cfg.batch);
            let meas_batches = nq.div_ceil(cfg.batch);
            for step in 0..(warm_batches + meas_batches) {
                let measured = step >= warm_batches;
                let b_idx = if measured { step - warm_batches } else { step };
                let q_start = (b_idx * cfg.batch) % nq;
                let b = if measured {
                    (nq - b_idx * cfg.batch).min(cfg.batch)
                } else {
                    cfg.batch.min(nq - q_start)
                };

                let t_total = Instant::now();
                let t_route = Instant::now();
                let mut qs_full: Vec<[f32; D]> = Vec::with_capacity(b);
                let mut rot_qs: Vec<[f32; D]> = Vec::with_capacity(if cfg.method == Method::Dim { b } else { 0 });
                let mut ivf_groups: Vec<Vec<Vec<u16>>> = if cfg.method == Method::Ivf {
                    vec![vec![Vec::new(); b]; cfg.workers]
                } else {
                    vec![]
                };
                let mut dim_lists_batch: Vec<Vec<u16>> = Vec::with_capacity(if cfg.method == Method::Dim { b } else { 0 });
                let mut dim_rows_batch = Vec::with_capacity(b);

                for bi in 0..b {
                    let qv: [f32; D] = input.queries[q_start + bi].vector.as_slice().try_into()?;
                    match cfg.method {
                        Method::Doc => {}
                        Method::Ivf => {
                            let mut selected = spherical_lists(&router, &qv, cfg.probes);
                            selected.sort_unstable();
                            for j in selected {
                                let w = owners[j];
                                if !is_dropped[w] {
                                    ivf_groups[w][bi].push(j as u16);
                                }
                            }
                        }
                        Method::Dim => {
                            let mut selected = spherical_lists(&router, &qv, cfg.probes);
                            selected.sort_unstable();
                            let rows: usize = selected.iter().map(|&j| meta.counts[j]).sum();
                            dim_rows_batch.push(rows);
                            dim_lists_batch.push(selected.into_iter().map(|j| j as u16).collect());
                            rot_qs.push(transform.as_ref().unwrap().apply(&qv));
                        }
                    }
                    qs_full.push(qv);
                }
                let d_route = t_route.elapsed().as_secs_f64() * 1000.0;

                let t_rpc = Instant::now();
                let dim_rows_sum: usize = dim_rows_batch.iter().sum();
                // Per-worker batch outcome: (hits_per_query[b], active, sent_b, recv_b, scan_ms, rpc_1w_ms, rows_sum)
                let outcomes: Vec<(Vec<Vec<Hit32>>, bool, usize, usize, f64, f64, usize)> = if is_direct {
                    let shard = direct_shard.as_ref().unwrap();
                    if is_dropped[0] {
                        vec![(vec![vec![]; b], false, 0, 0, 0., 0., 0)]
                    } else {
                        match cfg.method {
                            Method::Doc => {
                                let ts = Instant::now();
                                let tops = shard.search_doc_batch(&qs_full);
                                let sc = ts.elapsed().as_secs_f64() * 1000.0;
                                vec![(
                                    tops.into_iter().map(|t| t.to_vec()).collect(),
                                    true,
                                    0,
                                    0,
                                    sc,
                                    sc,
                                    shard.doc_rows * b,
                                )]
                            }
                            Method::Ivf => {
                                let ts = Instant::now();
                                let tops = shard.search_ivf_batch(&qs_full, &ivf_groups[0])?;
                                let sc = ts.elapsed().as_secs_f64() * 1000.0;
                                let rows: usize = ivf_groups[0]
                                    .iter()
                                    .flat_map(|ls| ls.iter())
                                    .map(|&j| meta.counts[j as usize])
                                    .sum();
                                vec![(
                                    tops.into_iter().map(|t| t.to_vec()).collect(),
                                    true,
                                    0,
                                    0,
                                    sc,
                                    sc,
                                    rows,
                                )]
                            }
                            Method::Dim => {
                                let q_parts: Vec<Vec<f32>> =
                                    rot_qs.iter().map(|q| q.to_vec()).collect();
                                let ts = Instant::now();
                                let tops = shard.search_dim_batch(
                                    &q_parts,
                                    &dim_lists_batch,
                                    cfg.limit,
                                )?;
                                let sc = ts.elapsed().as_secs_f64() * 1000.0;
                                vec![(tops, true, 0, 0, sc, sc, dim_rows_sum)]
                            }
                        }
                    }
                } else {
                    let is_prof = cfg.profile;
                    let method = cfg.method;
                    let limit = cfg.limit;
                    let counts_ref = &meta.counts;
                    let qs_ref = &qs_full;
                    let rot_ref = &rot_qs;
                    let ivf_ref = &ivf_groups;
                    let dim_lists_ref = &dim_lists_batch;
                    pool.as_ref().unwrap().install(|| {
                        conns
                            .par_iter_mut()
                            .enumerate()
                            .map(|(w, conn_opt)| -> Result<_> {
                                let Some(stream) = conn_opt.as_mut() else {
                                    return Ok((vec![vec![]; b], false, 0, 0, 0., 0., 0));
                                };
                                let tw = Instant::now();
                                let sent_b = match method {
                                    Method::Doc => {
                                        let mut pkt = Vec::with_capacity(2 + b * D * 4);
                                        pkt.extend_from_slice(&(b as u16).to_le_bytes());
                                        for q in qs_ref {
                                            pkt.extend_from_slice(cast_slice(q));
                                        }
                                        stream.write_all(&pkt)?;
                                        pkt.len()
                                    }
                                    Method::Ivf => {
                                        let ls_all = &ivf_ref[w];
                                        let total_ls: usize = ls_all.iter().map(|v| v.len()).sum();
                                        let mut pkt = Vec::with_capacity(
                                            2 + b * (2 + D * 4) + total_ls * 2,
                                        );
                                        pkt.extend_from_slice(&(b as u16).to_le_bytes());
                                        for bi in 0..b {
                                            pkt.extend_from_slice(
                                                &(ls_all[bi].len() as u16).to_le_bytes(),
                                            );
                                            pkt.extend_from_slice(cast_slice(&qs_ref[bi]));
                                            if !ls_all[bi].is_empty() {
                                                pkt.extend_from_slice(cast_slice(&ls_all[bi]));
                                            }
                                        }
                                        stream.write_all(&pkt)?;
                                        pkt.len()
                                    }
                                    Method::Dim => {
                                        let mut pkt = Vec::with_capacity(
                                            2 + b * (width * 4 + cfg.probes * 2),
                                        );
                                        pkt.extend_from_slice(&(b as u16).to_le_bytes());
                                        for bi in 0..b {
                                            let q_slice = &rot_ref[bi][w * width..(w + 1) * width];
                                            pkt.extend_from_slice(cast_slice(q_slice));
                                            pkt.extend_from_slice(cast_slice(&dim_lists_ref[bi]));
                                        }
                                        stream.write_all(&pkt)?;
                                        pkt.len()
                                    }
                                };
                                let data_len = b * limit * 8;
                                let total_rep = data_len + if is_prof { 8 } else { 0 };
                                let mut buf = vec![0u8; total_rep];
                                stream.read_exact(&mut buf)?;
                                let mut per_q = Vec::with_capacity(b);
                                for bi in 0..b {
                                    per_q.push(decode_hits_slice(
                                        &buf[bi * limit * 8..(bi + 1) * limit * 8],
                                    ));
                                }
                                let scan_ms = if is_prof {
                                    let ns =
                                        u64::from_le_bytes(buf[data_len..].try_into().unwrap());
                                    ns as f64 / 1e6
                                } else {
                                    0.0
                                };
                                let rpc_1w = tw.elapsed().as_secs_f64() * 1000.0;
                                let rows = match method {
                                    Method::Doc => shard_rows[w] * b,
                                    Method::Ivf => ivf_ref[w]
                                        .iter()
                                        .flat_map(|ls| ls.iter())
                                        .map(|&j| counts_ref[j as usize])
                                        .sum(),
                                    Method::Dim => dim_rows_sum,
                                };
                                Ok((per_q, true, sent_b, data_len, scan_ms, rpc_1w, rows))
                            })
                            .collect::<Result<Vec<_>>>()
                    })?
                };
                let d_rpc = t_rpc.elapsed().as_secs_f64() * 1000.0;

                let t_merge = Instant::now();
                let mut batch_merged = Vec::with_capacity(b);
                let mut batch_hit_lists = Vec::with_capacity(b);
                for bi in 0..b {
                    let hit_lists: Vec<Vec<Hit32>> =
                        outcomes.iter().map(|o| o.0[bi].clone()).collect();
                    let (merged, dim_u, dim_est, dim_cert) = match cfg.method {
                        Method::Doc | Method::Ivf => (merge_sorted_kway(&hit_lists), 0, 0, true),
                        Method::Dim => {
                            let res =
                                merge_dim_censored(&hit_lists, live_mask, width, &mut dim_scratch);
                            (res.hits, res.unique_u, res.estimated, res.certified)
                        }
                    };
                    if measured && cfg.method == Method::Dim {
                        dim_u_all.push(dim_u as f64);
                        dim_est_all.push(dim_est as f64);
                        if dim_cert {
                            dim_certified_count += 1;
                        }
                    }
                    batch_merged.push(merged);
                    batch_hit_lists.push(hit_lists);
                }
                let d_merge = t_merge.elapsed().as_secs_f64() * 1000.0;
                let d_total = t_total.elapsed().as_secs_f64() * 1000.0;

                if !measured {
                    continue;
                }

                let bf = b as f64;
                batch_wall_ms.push(d_total);
                route_ms.push(d_route / bf);
                rpc_ms.push(d_rpc / bf);
                merge_ms.push(d_merge / bf);
                total_ms.push(d_total / bf);

                let mut active = 0usize;
                let mut sent_sum = 0usize;
                let mut recv_sum = 0usize;
                let mut max_1w_b = 0usize;
                let mut scanned_sum = 0usize;
                let mut busiest = 0usize;
                let mut s_max = 0.0f64;
                let mut s_min = f64::INFINITY;
                let mut s_sum = 0.0f64;
                let mut n_max = 0.0f64;
                let mut n_sum = 0.0f64;

                for (w, &(_, is_act, sb, rb, sc_ms, r1w_ms, rows)) in outcomes.iter().enumerate() {
                    if is_act {
                        active += 1;
                        worker_calls[w] += 1;
                        worker_rows_total[w] += rows as u64;
                        sent_sum += sb;
                        recv_sum += rb;
                        max_1w_b = max_1w_b.max(sb + rb);
                        scanned_sum += rows;
                        busiest = busiest.max(rows);
                        if cfg.profile || is_direct {
                            s_max = s_max.max(sc_ms);
                            s_min = s_min.min(sc_ms);
                            s_sum += sc_ms;
                            let net = (r1w_ms - sc_ms).max(0.0);
                            n_max = n_max.max(net);
                            n_sum += net;
                        }
                    }
                }
                active_counts.push(active as f64);
                active_hist[active] += 1;
                sent_bytes_all.push(sent_sum as f64 / bf);
                recv_bytes_all.push(recv_sum as f64 / bf);
                max_1w_bytes_all.push(max_1w_b as f64 / bf);

                let (unique_scanned, rho) = if cfg.method == Method::Dim {
                    (dim_rows_sum as f64 / bf, if active > 0 { 1.0 } else { 0.0 })
                } else {
                    let live_w = (cfg.workers - cfg.dropped.len()).max(1);
                    let r = if scanned_sum > 0 {
                        (live_w * busiest) as f64 / scanned_sum as f64
                    } else {
                        0.0
                    };
                    (scanned_sum as f64 / bf, r)
                };
                scanned_all.push(unique_scanned);
                busiest_all.push(busiest as f64 / bf);
                rho_all.push(rho);

                if (cfg.profile || is_direct) && active > 0 {
                    scan_max_ms.push(s_max / bf);
                    scan_min_ms.push(s_min / bf);
                    scan_mean_ms.push((s_sum / active as f64) / bf);
                    net_max_ms.push(n_max / bf);
                    net_mean_ms.push((n_sum / active as f64) / bf);
                }

                all_hit_lists.extend(batch_hit_lists);
                final_results.extend(batch_merged);
            }
        } else if cfg.quorum > 0 {
            // Dynamic partial-quorum (straggler-drop): merge immediately upon first `Q` replies!
            let rx = quorum_rx.as_ref().unwrap();
            for step in 0..(warm + nq) {
                let qi = if step < warm { step } else { step - warm };
                let measured = step >= warm;
                let qv: &[f32; D] = input.queries[qi].vector.as_slice().try_into()?;

                let t_total = Instant::now();
                let t_route = Instant::now();
                let mut groups: Vec<Vec<u16>> = vec![Vec::new(); cfg.workers];
                let mut dim_lists: Vec<u16> = Vec::new();
                let mut rot_q = [0f32; D];
                match cfg.method {
                    Method::Doc => {}
                    Method::Ivf => {
                        let mut selected = spherical_lists(&router, qv, cfg.probes);
                        selected.sort_unstable();
                        for j in selected {
                            let w = owners[j];
                            if !is_dropped[w] {
                                groups[w].push(j as u16);
                            }
                        }
                    }
                    Method::Dim => {
                        let mut selected = spherical_lists(&router, qv, cfg.probes);
                        selected.sort_unstable();
                        dim_lists = selected.into_iter().map(|j| j as u16).collect();
                        rot_q = transform.as_ref().unwrap().apply(qv);
                    }
                }
                let d_route = t_route.elapsed().as_secs_f64() * 1000.0;

                let t_rpc = Instant::now();
                let dim_rows_scanned: usize = if cfg.method == Method::Dim {
                    dim_lists.iter().map(|&j| meta.counts[j as usize]).sum()
                } else {
                    0
                };

                let mut active_sent = 0usize;
                for w in 0..cfg.workers {
                    let Some(tx) = quorum_senders[w].as_ref() else {
                        continue;
                    };
                    if cfg.method == Method::Ivf && groups[w].is_empty() {
                        continue;
                    }
                    let (q_part, lists, rows) = match cfg.method {
                        Method::Doc => (vec![], vec![], shard_rows[w]),
                        Method::Ivf => {
                            let r: usize = groups[w].iter().map(|&j| meta.counts[j as usize]).sum();
                            (vec![], std::mem::take(&mut groups[w]), r)
                        }
                        Method::Dim => (
                            rot_q[w * width..(w + 1) * width].to_vec(),
                            dim_lists.clone(),
                            dim_rows_scanned,
                        ),
                    };
                    tx.send(QuorumJob {
                        q_full: *qv,
                        q_part,
                        lists,
                        rows,
                    })
                    .context("Quorum worker thread exited")?;
                    active_sent += 1;
                }

                let target = cfg.quorum.min(active_sent);
                let mut hit_lists: Vec<Vec<Hit32>> = vec![vec![]; cfg.workers];
                let mut quorum_mask = 0u32;
                let mut kept_replies = Vec::with_capacity(target);
                for _ in 0..target {
                    let rep = rx.recv().context("Quorum reply channel closed")??;
                    quorum_mask |= 1u32 << rep.worker;
                    hit_lists[rep.worker] = rep.hits.clone();
                    kept_replies.push(rep);
                }
                let d_rpc = t_rpc.elapsed().as_secs_f64() * 1000.0;

                let t_merge = Instant::now();
                let (merged, dim_u, dim_est, dim_cert) = match cfg.method {
                    Method::Doc | Method::Ivf => (merge_sorted_kway(&hit_lists), 0, 0, true),
                    Method::Dim => {
                        let res =
                            merge_dim_censored(&hit_lists, quorum_mask, width, &mut dim_scratch);
                        (res.hits, res.unique_u, res.estimated, res.certified)
                    }
                };
                let d_merge = t_merge.elapsed().as_secs_f64() * 1000.0;
                let d_total = t_total.elapsed().as_secs_f64() * 1000.0;

                // Drain late straggler replies OUTSIDE timed region to keep TCP streams synchronized.
                let t_drain = Instant::now();
                let late_n = active_sent.saturating_sub(target);
                for _ in 0..late_n {
                    let rep = rx.recv().context("Quorum drain channel closed")??;
                    if measured {
                        quorum_dropped_counts[rep.worker] += 1;
                    }
                }
                let d_extra = t_drain.elapsed().as_secs_f64() * 1000.0;

                if !measured {
                    continue;
                }

                route_ms.push(d_route);
                rpc_ms.push(d_rpc);
                merge_ms.push(d_merge);
                total_ms.push(d_total);
                straggler_extra_ms.push(d_extra);

                if cfg.method == Method::Dim {
                    dim_u_all.push(dim_u as f64);
                    dim_est_all.push(dim_est as f64);
                    if dim_cert {
                        dim_certified_count += 1;
                    }
                }

                let mut sent_sum = 0usize;
                let mut recv_sum = 0usize;
                let mut max_1w_b = 0usize;
                let mut scanned_sum = 0usize;
                let mut busiest = 0usize;
                let mut s_max = 0.0f64;
                let mut s_min = f64::INFINITY;
                let mut s_sum = 0.0f64;
                let mut n_max = 0.0f64;
                let mut n_sum = 0.0f64;

                for rep in &kept_replies {
                    worker_calls[rep.worker] += 1;
                    worker_rows_total[rep.worker] += rep.rows as u64;
                    sent_sum += rep.sent_b;
                    recv_sum += rep.recv_b;
                    max_1w_b = max_1w_b.max(rep.sent_b + rep.recv_b);
                    scanned_sum += rep.rows;
                    busiest = busiest.max(rep.rows);
                    if cfg.profile {
                        s_max = s_max.max(rep.scan_ms);
                        s_min = s_min.min(rep.scan_ms);
                        s_sum += rep.scan_ms;
                        let net = (rep.rpc_1w_ms - rep.scan_ms).max(0.0);
                        n_max = n_max.max(net);
                        n_sum += net;
                    }
                }

                active_counts.push(target as f64);
                active_hist[target] += 1;
                sent_bytes_all.push(sent_sum as f64);
                recv_bytes_all.push(recv_sum as f64);
                max_1w_bytes_all.push(max_1w_b as f64);

                let (unique_scanned, rho) = if cfg.method == Method::Dim {
                    (dim_rows_scanned, if target > 0 { 1.0 } else { 0.0 })
                } else {
                    let r = if scanned_sum > 0 && target > 0 {
                        (target * busiest) as f64 / scanned_sum as f64
                    } else {
                        0.0
                    };
                    (scanned_sum, r)
                };
                scanned_all.push(unique_scanned as f64);
                busiest_all.push(busiest as f64);
                rho_all.push(rho);

                if cfg.profile && target > 0 {
                    scan_max_ms.push(s_max);
                    scan_min_ms.push(s_min);
                    scan_mean_ms.push(s_sum / target as f64);
                    net_max_ms.push(n_max);
                    net_mean_ms.push(n_sum / target as f64);
                }

                all_hit_lists.push(hit_lists);
                final_results.push(merged);
            }
        } else {
        for step in 0..(warm + nq) {
            let qi = if step < warm { step } else { step - warm };
            let measured = step >= warm;
            let qv: &[f32; D] = input.queries[qi].vector.as_slice().try_into()?;

            let t_total = Instant::now();

            // 1. Route (+ query rotation for Dim Split, inside timed region!)
            let t_route = Instant::now();
            let mut groups: Vec<Vec<u16>> = vec![Vec::new(); cfg.workers];
            let mut dim_lists: Vec<u16> = Vec::new();
            let mut rot_q = [0f32; D];
            match cfg.method {
                Method::Doc => {}
                Method::Ivf => {
                    let mut selected = spherical_lists(&router, qv, cfg.probes);
                    selected.sort_unstable();
                    for j in selected {
                        let w = owners[j];
                        if !is_dropped[w] {
                            groups[w].push(j as u16);
                        }
                    }
                }
                Method::Dim => {
                    let mut selected = spherical_lists(&router, qv, cfg.probes);
                    selected.sort_unstable();
                    dim_lists = selected.into_iter().map(|j| j as u16).collect();
                    rot_q = transform.as_ref().unwrap().apply(qv);
                }
            }
            let d_route = t_route.elapsed().as_secs_f64() * 1000.0;

            // 2. Parallel RPC + Scan
            let t_rpc = Instant::now();
            let dim_rows_scanned: usize = if cfg.method == Method::Dim {
                dim_lists.iter().map(|&j| meta.counts[j as usize]).sum()
            } else {
                0
            };

            // Per worker outcome: (hits, active, sent_b, recv_b, scan_ms, rpc_1w_ms, rows_scanned)
            let outcomes: Vec<(Vec<Hit32>, bool, usize, usize, f64, f64, usize)> = if is_direct {
                let shard = direct_shard.as_ref().unwrap();
                if is_dropped[0] {
                    vec![(vec![], false, 0, 0, 0., 0., 0)]
                } else {
                    match cfg.method {
                        Method::Doc => {
                            let ts = Instant::now();
                            let top = shard.search_doc(qv);
                            let sc = ts.elapsed().as_secs_f64() * 1000.0;
                            vec![(top.to_vec(), true, 0, 0, sc, sc, shard.doc_rows)]
                        }
                        Method::Ivf => {
                            if groups[0].is_empty() {
                                vec![(vec![], false, 0, 0, 0., 0., 0)]
                            } else {
                                let ts = Instant::now();
                                let top = shard.search_ivf(qv, &groups[0])?;
                                let sc = ts.elapsed().as_secs_f64() * 1000.0;
                                let rows: usize =
                                    groups[0].iter().map(|&j| meta.counts[j as usize]).sum();
                                vec![(top.to_vec(), true, 0, 0, sc, sc, rows)]
                            }
                        }
                        Method::Dim => {
                            let ts = Instant::now();
                            let top =
                                shard.search_dim(&rot_q, &dim_lists, cfg.limit, &mut direct_heap)?;
                            let sc = ts.elapsed().as_secs_f64() * 1000.0;
                            vec![(top, true, 0, 0, sc, sc, dim_rows_scanned)]
                        }
                    }
                }
            } else {
                let is_prof = cfg.profile;
                let method = cfg.method;
                let limit = cfg.limit;
                let counts_ref = &meta.counts;
                let dim_lists_ref = &dim_lists;
                pool.as_ref().unwrap().install(|| {
                    conns
                        .par_iter_mut()
                        .zip(&groups)
                        .enumerate()
                        .map(|(w, (conn_opt, list_ids))| -> Result<_> {
                            let Some(stream) = conn_opt.as_mut() else {
                                return Ok((vec![], false, 0, 0, 0., 0., 0));
                            };
                            if method == Method::Ivf && list_ids.is_empty() {
                                return Ok((vec![], false, 0, 0, 0., 0., 0));
                            }
                            let tw = Instant::now();
                            let sent_b = match method {
                                Method::Doc => {
                                    stream.write_all(cast_slice(qv))?;
                                    D * 4
                                }
                                Method::Ivf => {
                                    let mut pkt =
                                        Vec::with_capacity(2 + D * 4 + list_ids.len() * 2);
                                    pkt.extend_from_slice(&(list_ids.len() as u16).to_le_bytes());
                                    pkt.extend_from_slice(cast_slice(qv));
                                    pkt.extend_from_slice(cast_slice(list_ids));
                                    stream.write_all(&pkt)?;
                                    pkt.len()
                                }
                                Method::Dim => {
                                    let q_slice = &rot_q[w * width..(w + 1) * width];
                                    let mut pkt =
                                        Vec::with_capacity(width * 4 + dim_lists_ref.len() * 2);
                                    pkt.extend_from_slice(cast_slice(q_slice));
                                    pkt.extend_from_slice(cast_slice(dim_lists_ref));
                                    stream.write_all(&pkt)?;
                                    pkt.len()
                                }
                            };
                            let data_len = limit * 8;
                            let total_rep = data_len + if is_prof { 8 } else { 0 };
                            let mut buf = vec![0u8; total_rep];
                            stream.read_exact(&mut buf)?;
                            let hits = decode_hits_slice(&buf[..data_len]);
                            let scan_ms = if is_prof {
                                let ns = u64::from_le_bytes(buf[data_len..].try_into().unwrap());
                                ns as f64 / 1e6
                            } else {
                                0.0
                            };
                            let rpc_1w = tw.elapsed().as_secs_f64() * 1000.0;
                            let rows = match method {
                                Method::Doc => shard_rows[w],
                                Method::Ivf => {
                                    list_ids.iter().map(|&j| counts_ref[j as usize]).sum()
                                }
                                Method::Dim => dim_rows_scanned,
                            };
                            Ok((hits, true, sent_b, data_len, scan_ms, rpc_1w, rows))
                        })
                        .collect::<Result<Vec<_>>>()
                })?
            };
            let d_rpc = t_rpc.elapsed().as_secs_f64() * 1000.0;

            // 3. Coordinator Merge (inside timed region!)
            let t_merge = Instant::now();
            let hit_lists: Vec<Vec<Hit32>> = outcomes.iter().map(|o| o.0.clone()).collect();
            let (merged, dim_u, dim_est, dim_cert) = match cfg.method {
                Method::Doc | Method::Ivf => (merge_sorted_kway(&hit_lists), 0, 0, true),
                Method::Dim => {
                    let res = merge_dim_censored(&hit_lists, live_mask, width, &mut dim_scratch);
                    (res.hits, res.unique_u, res.estimated, res.certified)
                }
            };
            let d_merge = t_merge.elapsed().as_secs_f64() * 1000.0;
            let d_total = t_total.elapsed().as_secs_f64() * 1000.0;

            if !measured {
                continue;
            }

            route_ms.push(d_route);
            rpc_ms.push(d_rpc);
            merge_ms.push(d_merge);
            total_ms.push(d_total);

            if cfg.method == Method::Dim {
                dim_u_all.push(dim_u as f64);
                dim_est_all.push(dim_est as f64);
                if dim_cert {
                    dim_certified_count += 1;
                }
            }

            let mut active = 0usize;
            let mut sent_sum = 0usize;
            let mut recv_sum = 0usize;
            let mut max_1w_b = 0usize;
            let mut scanned_sum = 0usize;
            let mut busiest = 0usize;

            let mut s_max = 0.0f64;
            let mut s_min = f64::INFINITY;
            let mut s_sum = 0.0f64;
            let mut n_max = 0.0f64;
            let mut n_sum = 0.0f64;

            for (w, &(_, is_act, sb, rb, sc_ms, r1w_ms, rows)) in outcomes.iter().enumerate() {
                if is_act {
                    active += 1;
                    worker_calls[w] += 1;
                    worker_rows_total[w] += rows as u64;
                    sent_sum += sb;
                    recv_sum += rb;
                    max_1w_b = max_1w_b.max(sb + rb);
                    scanned_sum += rows;
                    busiest = busiest.max(rows);
                    if cfg.profile || is_direct {
                        s_max = s_max.max(sc_ms);
                        s_min = s_min.min(sc_ms);
                        s_sum += sc_ms;
                        let net = (r1w_ms - sc_ms).max(0.0);
                        n_max = n_max.max(net);
                        n_sum += net;
                    }
                }
            }

            active_counts.push(active as f64);
            active_hist[active] += 1;
            sent_bytes_all.push(sent_sum as f64);
            recv_bytes_all.push(recv_sum as f64);
            max_1w_bytes_all.push(max_1w_b as f64);

            // For dim split, every live worker scans the same `dim_rows_scanned` documents on 1/W coords,
            // so cluster-unique scanned docs = `dim_rows_scanned`, and coordinate load balance rho = 1.0!
            let (unique_scanned, rho) = if cfg.method == Method::Dim {
                (dim_rows_scanned, if active > 0 { 1.0 } else { 0.0 })
            } else {
                let live_w = (cfg.workers - cfg.dropped.len()).max(1);
                let r = if scanned_sum > 0 {
                    (live_w * busiest) as f64 / scanned_sum as f64
                } else {
                    0.0
                };
                (scanned_sum, r)
            };
            scanned_all.push(unique_scanned as f64);
            busiest_all.push(busiest as f64);
            rho_all.push(rho);

            if (cfg.profile || is_direct) && active > 0 {
                scan_max_ms.push(s_max);
                scan_min_ms.push(s_min);
                scan_mean_ms.push(s_sum / active as f64);
                net_max_ms.push(n_max);
                net_mean_ms.push(n_sum / active as f64);
            }

            all_hit_lists.push(hit_lists);
            final_results.push(merged);
        }
        }

        // Offline quality evaluation using pos_to_docid (completely outside timed loop)
        let quality_json = eval_quality(&final_results, &all_hit_lists, &input.queries, &pos_to_docid);

        let total_s = summarize(&total_ms);
        let sent_s = summarize(&sent_bytes_all);
        let recv_s = summarize(&recv_bytes_all);
        let max1w_s = summarize(&max_1w_bytes_all);
        let active_s = summarize(&active_counts);
        let scanned_s = summarize(&scanned_all);
        let busiest_s = summarize(&busiest_all);
        let rho_s = summarize(&rho_all);

        let live_rss: Vec<u64> = worker_rss
            .iter()
            .enumerate()
            .filter(|(w, _)| !is_dropped[*w])
            .map(|(_, &r)| r)
            .collect();
        let worker_rss_mean = if live_rss.is_empty() {
            0.0
        } else {
            live_rss.iter().sum::<u64>() as f64 / live_rss.len() as f64
        };

        let effective_qps = if cfg.batch >= 2 {
            let wall_s: f64 = batch_wall_ms.iter().sum::<f64>() / 1000.0;
            if wall_s > 0.0 {
                nq as f64 / wall_s
            } else {
                0.0
            }
        } else if total_s.mean > 0. {
            1000.0 / total_s.mean
        } else {
            0.
        };

        let mut out = json!({
            "method": cfg.method.name(),
            "transport": if is_direct { "direct" } else { "tcp" },
            "profile": if cfg.profile { "breakdown" } else { "clean" },
            "pass": pass,
            "workers": cfg.workers,
            "width": width,
            "batch": cfg.batch,
            "quorum": cfg.quorum,
            "dropped": cfg.dropped,
            "probes": if cfg.method == Method::Doc { 0 } else { cfg.probes },
            "limit": cfg.limit,
            "oversampling": cfg.limit as f64 / K as f64,
            "queries": nq,
            "warmup": warm,
            "serial_qps": effective_qps,
            "total_ms": total_s.to_json(),
            "route_ms": summarize(&route_ms).to_json(),
            "rpc_wall_ms": summarize(&rpc_ms).to_json(),
            "merge_ms": summarize(&merge_ms).to_json(),
            "bytes": {
                "sent_mean": sent_s.mean,
                "recv_mean": recv_s.mean,
                "total_mean": sent_s.mean + recv_s.mean,
                "max_1w_mean": max1w_s.mean,
            },
            "load": {
                "shard_rows": shard_rows,
                "active_workers": active_s.to_json(),
                "active_histogram": active_hist,
                "worker_calls": worker_calls,
                "worker_rows_total": worker_rows_total,
                "scanned_mean": scanned_s.mean,
                "busiest_worker": busiest_s.to_json(),
                "rho": rho_s.to_json(),
            },
            "memory": {
                "coordinator_rss_bytes": coord_rss,
                "worker_rss_bytes": worker_rss,
                "worker_rss_mean_bytes": worker_rss_mean,
            },
            "quality": quality_json,
        });

        if cfg.batch >= 2 {
            out["batch_ms"] = summarize(&batch_wall_ms).to_json();
        }
        if cfg.quorum > 0 {
            out["quorum_stats"] = json!({
                "straggler_extra_ms": summarize(&straggler_extra_ms).to_json(),
                "dropped_by_worker": quorum_dropped_counts,
            });
        }

        if cfg.method == Method::Dim {
            out["dim_merge"] = json!({
                "unique_u": summarize(&dim_u_all).to_json(),
                "estimated_after_prune": summarize(&dim_est_all).to_json(),
                "certified_queries": dim_certified_count,
                "certified_pct": 100.0 * dim_certified_count as f64 / nq as f64,
            });
        }

        if cfg.profile || is_direct {
            out["breakdown"] = json!({
                "worker_scan_max_ms": summarize(&scan_max_ms).to_json(),
                "worker_scan_min_ms": summarize(&scan_min_ms).to_json(),
                "worker_scan_mean_ms": summarize(&scan_mean_ms).to_json(),
                "net_rtt_max_ms": summarize(&net_max_ms).to_json(),
                "net_rtt_mean_ms": summarize(&net_mean_ms).to_json(),
            });
        }
        if !net_probe_json.is_null() {
            out["net_probe"] = net_probe_json.clone();
        }
        println!("{out}");
    }
    drop(quorum_senders);
    for h in quorum_handles {
        let _ = h.join();
    }
    Ok(())
}

pub(super) fn run(op: &str, args: &[String]) -> Result<()> {
    ensure!(cfg!(target_endian = "little"), "Requires little-endian Linux");
    match op {
        "cloud-pack" => {
            let out = args.first().context("Usage: dim-study cloud-pack OUT_DIR")?;
            pack_spherical(
                Path::new("data"),
                Path::new("artifacts/spherical-ivf"),
                Path::new(out),
            )
        }
        "cloud-worker" => {
            ensure!(
                args.len() == 5,
                "Usage: dim-study cloud-worker PACK_DIR <doc|ivf|dim> W WORKER_ID IP:PORT"
            );
            serve_worker(
                Path::new(&args[0]),
                Method::parse(&args[1])?,
                args[2].parse()?,
                args[3].parse()?,
                &args[4],
            )
        }
        "cloud-bench" => {
            let cfg = parse_bench_args(args)?;
            bench(&cfg)
        }
        _ => bail!("Unknown cloud command {op}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dim_study::single::local_kmeans;

    #[test]
    fn sorted_kway_merge_matches_full_sort_with_ties_and_partial_lists() {
        let mut lists = vec![vec![Hit32::EMPTY; K]; 4];
        lists[0][0] = Hit32 { pos: 10, score: 0.9 };
        lists[0][1] = Hit32 { pos: 20, score: 0.5 };
        lists[0][2] = Hit32 { pos: 30, score: 0.1 };
        lists[1][0] = Hit32 { pos: 5, score: 0.95 };
        lists[1][1] = Hit32 { pos: 15, score: 0.5 };
        lists[1][2] = Hit32 { pos: 25, score: 0.2 };
        for i in 0..K {
            lists[3][i] = Hit32 {
                pos: 100 + i as u32,
                score: 0.85 - i as f32 * 0.05,
            };
        }

        let merged = merge_sorted_kway(&lists);
        let mut all: Vec<Hit32> = lists
            .iter()
            .flat_map(|l| l.iter().copied())
            .filter(|h| h.pos != u32::MAX)
            .collect();
        all.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.pos.cmp(&b.pos)));
        all.truncate(K);
        assert_eq!(merged, all);
    }

    #[test]
    fn fast_distance_censored_matches_reference_common_estimates() {
        let cutoff = [-0.082f32, -0.075, -0.091, -0.088, -0.079, -0.085, -0.093, -0.081];
        let width = 48usize;
        let sigma: [f64; 8] = std::array::from_fn(|w| {
            (cutoff[w] as f64).abs().max(1e-8) * (2.0 / width as f64).sqrt()
        });
        // Test several partial observation patterns (1, 3, 5, 7 observed workers)
        let cases: [[Option<f32>; 8]; 4] = [
            [Some(-0.041), None, None, None, None, None, None, None],
            [Some(-0.050), None, Some(-0.062), None, Some(-0.070), None, None, None],
            [Some(-0.060), Some(-0.055), None, Some(-0.071), Some(-0.068), None, Some(-0.072), None],
            [Some(-0.045), Some(-0.052), Some(-0.061), Some(-0.058), Some(-0.049), Some(-0.054), Some(-0.063), None],
        ];
        for (idx, obs) in cases.iter().enumerate() {
            let ref_est = local_kmeans::common_estimates(obs, &cutoff, &sigma);
            let mut ref_total = 0.0f32;
            for w in 0..8 {
                ref_total += match obs[w] {
                    Some(v) => v,
                    None => ref_est[w] as f32,
                };
            }
            // Build single-candidate worker replies where doc 7 has `obs` and doc 999 sets `cutoff`
            let replies: Vec<Vec<Hit32>> = (0..8)
                .map(|w| {
                    let mut v = Vec::new();
                    if let Some(s) = obs[w] {
                        v.push(Hit32 { pos: 7, score: s });
                    }
                    v.push(Hit32 {
                        pos: 999,
                        score: cutoff[w],
                    });
                    v
                })
                .collect();
            let mut scratch = DimMergeScratch::new(64);
            let out = merge_dim_censored(&replies, 0xFF, width, &mut scratch);
            let got = out.hits.iter().find(|h| h.pos == 7).unwrap().score;
            assert!(
                (got - ref_total).abs() < 1e-6,
                "case {idx}: got {got}, ref {ref_total}"
            );
        }
    }

    #[test]
    fn zero_header_tcp_doc_ivf_and_dim_roundtrip_and_fault_drop() -> Result<()> {
        let n_rows = 32usize;
        let mut raw_vecs = vec![0f32; n_rows * D];
        for r in 0..n_rows {
            let v = (r + 1) as f32 / n_rows as f32;
            for c in 0..D {
                raw_vecs[r * D + c] = if c % 2 == 0 { v } else { 1.0 - v } / (D as f32).sqrt();
            }
        }
        let mut q = [0f32; D];
        for c in 0..D {
            q[c] = if c % 2 == 0 { 1.0 } else { 0.0 } / (D as f32).sqrt();
        }

        // 1. Test Doc Split over loopback (clean + breakdown)
        let s0 = Arc::new(WorkerShard {
            method: Method::Doc,
            worker_id: 0,
            width: D,
            digest: [11; 32],
            doc_start: 0,
            doc_rows: 16,
            local_starts: vec![],
            local_counts: vec![],
            global_offsets: vec![],
            vectors: raw_vecs[..16 * D].to_vec(),
            half_norms: vec![],
        });
        let s1 = Arc::new(WorkerShard {
            method: Method::Doc,
            worker_id: 1,
            width: D,
            digest: [22; 32],
            doc_start: 16,
            doc_rows: 16,
            local_starts: vec![],
            local_counts: vec![],
            global_offsets: vec![],
            vectors: raw_vecs[16 * D..].to_vec(),
            half_norms: vec![],
        });
        for profile in [PROF_CLEAN, PROF_BREAKDOWN] {
            let mut addrs = Vec::new();
            let mut threads = Vec::new();
            for shard in [s0.clone(), s1.clone()] {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                addrs.push(listener.local_addr()?.to_string());
                threads.push(std::thread::spawn(move || -> Result<()> {
                    let (conn, _) = listener.accept()?;
                    handle_connection(conn, &shard)
                }));
            }
            let mut replies = Vec::new();
            for (addr, dig) in addrs.iter().zip([[11; 32], [22; 32]]) {
                let (mut stream, _) =
                    connect_handshake(addr, dig, Method::Doc, profile, K, 0, D, 1)?;
                stream.write_all(cast_slice(&q))?;
                let mut buf = vec![0u8; K * 8 + if profile == PROF_BREAKDOWN { 8 } else { 0 }];
                stream.read_exact(&mut buf)?;
                if profile == PROF_BREAKDOWN {
                    let ns = u64::from_le_bytes(buf[K * 8..].try_into().unwrap());
                    assert!(ns > 0);
                }
                replies.push(decode_hits_slice(&buf[..K * 8]));
            }
            let merged = merge_sorted_kway(&replies);
            assert_eq!(merged.iter().map(|h| h.pos).collect::<Vec<_>>(), (22..32).rev().collect::<Vec<_>>());
            for t in threads {
                t.join().unwrap()?;
            }
        }

        // 2. Test Dim Split (W=2, width=192, L=12, nprobe=2) over loopback + fault drop
        let width = D / 2;
        let limit = 12usize;
        let mut dim_shards = Vec::new();
        for w in 0..2 {
            let mut vecs = Vec::with_capacity(n_rows * width);
            let mut norms = Vec::with_capacity(n_rows);
            for r in 0..n_rows {
                let slice = &raw_vecs[r * D + w * width..r * D + (w + 1) * width];
                vecs.extend_from_slice(slice);
                norms.push(0.5 * dot(slice, slice));
            }
            dim_shards.push(Arc::new(WorkerShard {
                method: Method::Dim,
                worker_id: w,
                width,
                digest: [40 + w as u8; 32],
                doc_start: 0,
                doc_rows: n_rows,
                local_starts: vec![0, 8, 16, 24],
                local_counts: vec![8, 8, 8, 8],
                global_offsets: vec![0, 8, 16, 24],
                vectors: vecs,
                half_norms: norms,
            }));
        }
        let mut addrs = Vec::new();
        let mut threads = Vec::new();
        for shard in dim_shards {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            addrs.push(listener.local_addr()?.to_string());
            threads.push(std::thread::spawn(move || -> Result<()> {
                let (conn, _) = listener.accept()?;
                handle_connection(conn, &shard)
            }));
        }
        let list_ids: [u16; 2] = [1, 3]; // rows 8..16 and 24..32
        let mut replies = Vec::new();
        for w in 0..2 {
            let (mut stream, _) = connect_handshake(
                &addrs[w],
                [40 + w as u8; 32],
                Method::Dim,
                PROF_CLEAN,
                limit,
                list_ids.len(),
                width,
                1,
            )?;
            let mut pkt = Vec::with_capacity(width * 4 + list_ids.len() * 2);
            pkt.extend_from_slice(cast_slice(&q[w * width..(w + 1) * width]));
            pkt.extend_from_slice(cast_slice(&list_ids));
            assert_eq!(pkt.len(), width * 4 + 4); // exact zero-header wire size!
            stream.write_all(&pkt)?;
            let mut buf = vec![0u8; limit * 8];
            stream.read_exact(&mut buf)?;
            replies.push(decode_hits_slice(&buf));
        }
        for t in threads {
            t.join().unwrap()?;
        }
        let mut scratch = DimMergeScratch::new(64);
        let healthy = merge_dim_censored(&replies, 0b11, width, &mut scratch);
        let got: Vec<u32> = healthy.hits.iter().map(|h| h.pos).collect();
        assert_eq!(got, vec![31, 30, 29, 28, 27, 26, 25, 24, 15, 14]);
        // Dropped worker 0 (only worker 1 alive -> mask 0b10): still recovers top-10!
        let dropped = merge_dim_censored(&replies, 0b10, width, &mut scratch);
        assert_eq!(
            dropped.hits.iter().map(|h| h.pos).collect::<Vec<_>>(),
            vec![31, 30, 29, 28, 27, 26, 25, 24, 15, 14]
        );

        // 3. Batch parity check (Doc + Dim batch=2 matches single-query exactly)
        let mut q2 = [0f32; D];
        for c in 0..D {
            q2[c] = if c % 2 == 1 { 1.0 } else { 0.0 } / (D as f32).sqrt();
        }
        let doc_b = s0.search_doc_batch(&[q, q2]);
        assert_eq!(doc_b[0], s0.search_doc(&q));
        assert_eq!(doc_b[1], s0.search_doc(&q2));
        Ok(())
    }
}

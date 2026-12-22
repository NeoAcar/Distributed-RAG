//! Full MS MARCO run. The row ordinal is the passage ID in the pinned mirror.
use crate::{
    arrays::array,
    index::{insert, Hit, K},
    pack::{header, manifest},
};
use anyhow::{ensure, Result};
use bytemuck::cast_slice;
use rand::{rngs::StdRng, seq::index::sample, SeedableRng};
use rayon::prelude::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};
pub(crate) const D: usize = 384;
pub(crate) const N: usize = 8_841_823;
pub(crate) const BLOCK: usize = 32768;
pub(crate) const LISTS: usize = 1024;

const SAMPLE: usize = 131072;
const ROUNDS: usize = 12;
const SEED: u64 = 411;
pub(crate) const QUERIES: usize = 64;

pub(crate) fn block(data: &Path, i: usize) -> Result<Vec<f32>> {
    let file = File::open(data.join(format!("rowcache/{i:09}.npy")))?;
    let (s, x) = array::<f32>(&file)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the file is open. The kernel may evict its clean pages after this pass.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    ensure!(
        s == [BLOCK.min(N - i), D] && x.iter().all(|a| a.is_finite()),
        "Invalid block {i}"
    );
    Ok(x)
}

// Row-major X times the transpose of Y, in small tiles per CPU thread.
pub(crate) fn scores(x: &[f32], y: &[f32]) -> Vec<f32> {
    assert!(x.len().is_multiple_of(D) && y.len().is_multiple_of(D));
    let (m, n) = (x.len() / D, y.len() / D);
    let mut c = vec![0.; m * n];
    // SAFETY: the checked shapes provide m*D and n*D contiguous inputs.
    // C is a separate allocation with m rows of stride n and unit column stride.
    unsafe {
        matrixmultiply::sgemm(
            m,
            D,
            n,
            1.,
            x.as_ptr(),
            D as isize,
            1,
            y.as_ptr(),
            1,
            D as isize,
            0.,
            c.as_mut_ptr(),
            n as isize,
            1,
        )
    };
    c
}
pub(crate) fn assign(x: &[f32], centers: &[f32]) -> Vec<usize> {
    let norms: Vec<f32> = centers
        .as_chunks::<D>()
        .0
        .iter()
        .map(|c| c.iter().map(|v| v * v).sum())
        .collect();
    let mut ids = vec![0; x.len() / D];
    ids.par_chunks_mut(512)
        .zip(x.par_chunks(512 * D))
        .for_each(|(ids, tile)| {
            let s = scores(tile, centers);
            for (label, row) in ids.iter_mut().zip(s.chunks_exact(norms.len())) {
                let mut best = f32::INFINITY;
                for (j, (&dot, &norm)) in row.iter().zip(&norms).enumerate() {
                    let dist = norm - 2. * dot;
                    if dist < best {
                        best = dist;
                        *label = j;
                    }
                }
            }
        });
    ids
}
// Spherical K-means centers are unit vectors. Rank directly by cosine
// (the document norm is constant across all centers for each assignment).
pub(crate) fn assign_spherical(x: &[f32], centers: &[f32]) -> Vec<usize> {
    let k = centers.len() / D;
    let mut ids = vec![0; x.len() / D];
    ids.par_chunks_mut(512)
        .zip(x.par_chunks(512 * D))
        .for_each(|(ids, tile)| {
            let s = scores(tile, centers);
            for (id, row) in ids.iter_mut().zip(s.chunks_exact(k)) {
                let mut best = f32::NEG_INFINITY;
                for (j, &score) in row.iter().enumerate() {
                    if score > best {
                        best = score;
                        *id = j;
                    }
                }
            }
        });
    ids
}

fn train(sample_x: &[f32]) -> Vec<f32> {
    let mut centers = sample_x[..LISTS * D].to_vec();
    for iter in 1..=ROUNDS {
        let labels = assign(sample_x, &centers);
        let mut sums = vec![0f64; centers.len()];
        let mut counts = vec![0usize; LISTS];
        for (row, j) in sample_x.as_chunks::<D>().0.iter().zip(labels) {
            counts[j] += 1;
            for (s, &v) in sums[j * D..(j + 1) * D].iter_mut().zip(row) {
                *s += v as f64;
            }
        }
        for ((c, s), count) in centers
            .as_chunks_mut::<D>()
            .0
            .iter_mut()
            .zip(sums.as_chunks::<D>().0.iter())
            .zip(counts)
        {
            if count > 0 {
                for (a, &b) in c.iter_mut().zip(s) {
                    *a = (b / count as f64) as f32;
                }
            }
        }
        eprintln!("Lloyd iteration {iter}/{ROUNDS}");
    }
    centers
}
// A block stores one prefix-sum table and one 16-bit local row number per
// passage. The original vector stays in the corresponding NPY file.
pub(crate) fn invert(labels: &[usize]) -> Vec<u16> {
    let mut offsets = vec![0u16; LISTS + 1 + labels.len()];
    for &j in labels {
        offsets[j + 1] += 1;
    }
    for j in 0..LISTS {
        offsets[j + 1] += offsets[j];
    }
    let mut cursor = offsets[..LISTS].to_vec();
    for (local, &j) in labels.iter().enumerate() {
        offsets[LISTS + 1 + cursor[j] as usize] = local as u16;
        cursor[j] += 1;
    }
    offsets
}

fn verified_sample(data: &Path) -> Result<(Vec<f32>, String)> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut selected = vec![vec![]; N.div_ceil(BLOCK)];
    for (dst, id) in sample(&mut rng, N, SAMPLE).into_iter().enumerate() {
        selected[id / BLOCK].push((dst, id % BLOCK));
    }
    let mut x = vec![0f32; SAMPLE * D];
    let mut hash = Sha256::new();
    for (b, choices) in selected.iter().enumerate() {
        let rows = block(data, b * BLOCK)?;
        hash.update(cast_slice::<f32, u8>(&rows));
        for &(dst, id) in choices {
            x[dst * D..(dst + 1) * D].copy_from_slice(&rows[id * D..(id + 1) * D]);
        }
    }
    let sha = format!("{:x}", hash.finalize());
    let audit: Value = serde_json::from_slice(&fs::read("results/openrouter-backfill.json")?)?;
    ensure!(
        audit["vector_sha256"] == sha,
        "Cache differs from verified data"
    );
    Ok((x, sha))
}

pub fn sample_file(data: &Path, out: &Path) -> Result<()> {
    ensure!(
        cfg!(target_endian = "little") && !out.exists(),
        "Expected new file on little-endian host"
    );
    let (x, _) = verified_sample(data)?;
    let mut f = File::create_new(out)?;
    f.write_all(cast_slice(&x))?;
    f.sync_all()?;
    Ok(())
}

pub fn build(data: &Path, out: &Path) -> Result<()> {
    ensure!(
        cfg!(target_endian = "little") && !out.exists(),
        "Expected little-endian host and new directory"
    );
    let t = Instant::now();
    let (x, sha) = verified_sample(data)?;
    let loaded = t.elapsed().as_secs_f64();
    eprintln!("Cache verified, sample ready");
    let centers = train(&x);
    drop(x);
    let trained = t.elapsed().as_secs_f64();
    fs::create_dir(out)?;
    let mut counts = vec![0usize; LISTS];
    let mut hash = Sha256::new();
    hash.update(sha.as_bytes());
    hash.update(cast_slice::<f32, u8>(&centers));
    let mut index_bytes = 0;
    let mut write_s = 0.;
    for i in (0..N).step_by(BLOCK) {
        let rows = block(data, i)?;
        let labels = assign(&rows, &centers);
        let clock = Instant::now();
        for &j in &labels {
            counts[j] += 1;
        }
        let page = invert(&labels);
        let bytes = cast_slice::<u16, u8>(&page);
        hash.update(bytes);
        index_bytes += bytes.len();
        fs::write(out.join(format!("{i:09}.ivf")), bytes)?;
        write_s += clock.elapsed().as_secs_f64();
        if i % (BLOCK * 30) == 0 {
            eprintln!("Packed block {}/270", i / BLOCK + 1);
        }
    }
    let version = format!("{:x}", hash.finalize());
    let start = Instant::now();
    // The one routing table describes global list sizes. Each data block
    // has its own local offsets, so each worker can search every list.
    manifest(out, &centers, D, &counts, 1, &version)?;
    index_bytes += fs::metadata(out.join("routing.npz"))?.len() as usize;
    write_s += start.elapsed().as_secs_f64();
    let total = t.elapsed().as_secs_f64();
    let stats = json!({"rows":N,"d":D,"nlist":LISTS,"iterations":ROUNDS,"sample":SAMPLE,"seed":SEED,
    "rayon_threads":rayon::current_num_threads(),"load_verify_s":loaded,"train_s":trained-loaded,
    "read_assign_s":total-trained-write_s,"write_s":write_s,"total_s":total,"index_bytes":index_bytes,
    "blocks":N.div_ceil(BLOCK),"min_list":counts.iter().min(),"max_list":counts.iter().max(),
    "version":version,"vector_sha256":sha});
    println!("{}", serde_json::to_string_pretty(&stats)?);
    Ok(())
}
// Independent exhaustive reference from the original corpus order, before list placement.
pub fn truth(data: &Path, out: &Path) -> Result<()> {
    ensure!(
        cfg!(target_endian = "little") && !out.exists(),
        "Expected little-endian host and new file"
    );
    let metadata: Vec<Value> =
        serde_json::from_slice(&fs::read(data.join("paired/queries.json"))?)?;
    let (shape, x) = array::<f32>(File::open(data.join("paired/queries.npy"))?)?;
    ensure!(shape == [metadata.len(), D], "Mismatched query matrix");
    let mut q = Vec::new();
    let mut qids = Vec::new();
    for (row, item) in x
        .as_chunks::<D>()
        .0
        .iter()
        .zip(metadata)
        .filter(|(_, v)| v["split"] == "evaluation")
        .take(QUERIES)
    {
        q.extend_from_slice(row);
        qids.push(
            item["id"]
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("Missing query ID"))?,
        );
    }
    ensure!(
        qids.len() == QUERIES && q.iter().all(|a| a.is_finite()),
        "Bad queries"
    );
    let mut hash = Sha256::new();
    let mut top = (0..QUERIES)
        .map(|_| Vec::with_capacity(K))
        .collect::<Vec<_>>();
    for i in (0..N).step_by(BLOCK) {
        let rows = block(data, i)?;
        hash.update(cast_slice::<f32, u8>(&rows));
        if i % (BLOCK * 30) == 0 {
            eprintln!("Reference block {}/270", i / BLOCK + 1);
        }
        let tiles: Vec<_> = rows
            .par_chunks(1024 * D)
            .enumerate()
            .map(|(t, tile)| {
                let mut hits = (0..QUERIES)
                    .map(|_| Vec::with_capacity(K))
                    .collect::<Vec<_>>();
                for (a, row) in scores(tile, &q).as_chunks::<QUERIES>().0.iter().enumerate() {
                    let id = (i + t * 1024 + a) as i64;
                    for (best, &score) in hits.iter_mut().zip(row) {
                        insert(best, Hit { id, score });
                    }
                }
                hits
            })
            .collect();
        for tile in tiles {
            for (best, subset) in top.iter_mut().zip(tile) {
                for h in subset {
                    insert(best, h);
                }
            }
        }
    }
    let audit: Value = serde_json::from_slice(&fs::read("results/openrouter-backfill.json")?)?;
    ensure!(
        audit["vector_sha256"] == format!("{:x}", hash.finalize()),
        "Cache hash mismatch"
    );
    let ids: Vec<i64> = top.into_iter().flatten().map(|h| h.id).collect();
    let tmp = out.with_extension("npz.tmp");
    let mut zip = ZipWriter::new(BufWriter::new(File::create(&tmp)?));
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for (name, dtype, shape, bytes) in [
        (
            "q.npy",
            "<f4",
            format!("{QUERIES}, {D}"),
            cast_slice::<f32, u8>(&q),
        ),
        (
            "ids.npy",
            "<i8",
            format!("{QUERIES}, {K}"),
            cast_slice(&ids),
        ),
        ("qids.npy", "<i8", format!("{QUERIES},"), cast_slice(&qids)),
        ("n.npy", "<i8", "1,".into(), cast_slice(&[N as i64])),
    ] {
        zip.start_file(name, opts)?;
        header(&mut zip, dtype, &shape)?;
        zip.write_all(bytes)?;
    }
    zip.finish()?.flush()?;
    fs::rename(tmp, out)?;
    println!("Exhaustive reference for {QUERIES} evaluation queries saved.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spherical_assignment_uses_direction_and_stable_ties() {
        let mut centers = vec![0f32; 3 * D];
        centers[0] = 1.;
        centers[D + 1] = 1.;
        centers[2 * D] = 1.;
        let mut x = vec![0f32; 2 * D];
        x[0] = 0.8;
        x[1] = 0.6;
        x[D] = 0.3;
        x[D + 1] = 0.9;
        assert_eq!(assign_spherical(&x, &centers), vec![0, 1]);
    }

    #[test]
    fn block_positions_cover_full_and_partial_blocks() {
        for n in [BLOCK, N % BLOCK, 1] {
            let labels: Vec<_> = (0..n).map(|id| (id * 13) % 87).collect();
            let page = invert(&labels);
            let (offsets, positions) = page.split_at(LISTS + 1);
            assert_eq!(offsets[0], 0);
            assert_eq!(offsets[LISTS] as usize, n);
            let mut seen = vec![false; n];
            for (j, range) in offsets.windows(2).enumerate() {
                for &row in &positions[range[0] as usize..range[1] as usize] {
                    let i = row as usize;
                    assert_eq!(labels[i], j);
                    assert!(!seen[i]);
                    seen[i] = true;
                }
            }
            assert!(seen.iter().all(|v| *v));
        }
    }
    #[test]
    fn tiled_assignment_includes_tail_and_centroid_norms() {
        let mut x = vec![0.; 513 * D];
        x[0] = 1.;
        x[D + 1] = 1.;
        x[512 * D] = 1.;
        let mut centers = vec![0.; 3 * D];
        centers[0] = 3.;
        centers[D] = 0.75;
        centers[2 * D + 1] = 1.;
        let ids = assign(&x, &centers);
        assert_eq!(ids.len(), 513);
        assert_eq!((ids[0], ids[1], ids[512]), (1, 2, 1));
    }
    #[test]
    fn transposed_product_matches_scalar_dot() {
        let a: Vec<f32> = (0..17 * D).map(|i| (i % 19) as f32 - 4.).collect();
        let b: Vec<f32> = (0..3 * D).map(|i| (i % 13) as f32 - 8.).collect();
        let c = scores(&a, &b);
        for (i, x) in a.as_chunks::<D>().0.iter().enumerate() {
            for (j, y) in b.as_chunks::<D>().0.iter().enumerate() {
                assert_eq!(
                    c[i * 3 + j],
                    x.iter().zip(y).map(|(u, v)| u * v).sum::<f32>()
                );
            }
        }
    }
}

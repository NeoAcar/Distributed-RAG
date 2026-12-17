//! Cloud index. One immutable copy sorted by list, read in disjoint slices
//! at startup. Timed requests access only each owner's resident vectors.
use crate::{
    full::{assign, block, BLOCK, D, LISTS, N},
    index::Router,
    pack,
};
use anyhow::{ensure, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};

fn centers(file: &Path) -> Result<Vec<f32>> {
    let mut c = vec![0f32; D * LISTS];
    let mut f = File::open(file)?;
    ensure!(
        cfg!(target_endian = "little") && f.metadata()?.len() == (LISTS * D * 4) as u64,
        "bad center file"
    );
    f.read_exact(cast_slice_mut(&mut c))?;
    ensure!(c.iter().all(|x| x.is_finite()), "Nonfinite center");
    Ok(c)
}
pub fn label(data: &Path, c: &Path, start: usize) -> Result<()> {
    ensure!(start < N && start.is_multiple_of(BLOCK), "invalid block");
    let labels: Vec<u16> = assign(&block(data, start)?, &centers(c)?)
        .into_iter()
        .map(|v| v as u16)
        .collect();
    std::io::stdout().write_all(cast_slice(&labels))?;
    Ok(())
}
fn layout(counts: &[usize], p: usize, mode: &str) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    match mode {
        "lpt" => pack::place(counts, p),
        "roundrobin" => pack::offsets(counts, (0..counts.len()).map(|j| j % p).collect(), p),
        "contiguous" => pack::offsets(
            counts,
            (0..counts.len()).map(|j| j * p / counts.len()).collect(),
            p,
        ),
        _ => unreachable!(),
    }
}
pub fn freeze(data: &Path, c: &Path, labels: &Path, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "Choose a new index path");
    let t = Instant::now();
    let centers = centers(c)?;
    let bytes = fs::read(labels)?;
    ensure!(bytes.len() == 2 * N, "Missing assignments");
    let mut lists = vec![vec![]; LISTS];
    for (i, raw) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let j = u16::from_le_bytes(*raw) as usize;
        ensure!(j < LISTS, "Bad assignment");
        lists[j].push(i as i64);
    }
    let counts: Vec<_> = lists.iter().map(Vec::len).collect();
    let mut x = Vec::with_capacity(N * D);
    let mut hash = Sha256::new();
    for i in (0..N).step_by(BLOCK) {
        let rows = block(data, i)?;
        hash.update(cast_slice::<f32, u8>(&rows));
        x.extend_from_slice(&rows);
    }
    let sha = format!("{:x}", hash.finalize());
    let audit: Value = serde_json::from_slice(&fs::read("results/openrouter-backfill.json")?)?;
    ensure!(audit["vector_sha256"] == sha, "Unverified corpus");
    let loaded = t.elapsed().as_secs_f64();
    let centers_sha = format!("{:x}", Sha256::digest(cast_slice::<f32, u8>(&centers)));
    let labels_sha = format!("{:x}", Sha256::digest(&bytes));
    let version = format!(
        "{:x}",
        Sha256::digest(format!("{sha}:{centers_sha}:{labels_sha}"))
    );
    fs::create_dir(out)?;
    let mut ids = BufWriter::new(File::create(out.join("ids.i64"))?);
    let mut vectors = BufWriter::with_capacity(1024 * 1024, File::create(out.join("vectors.f32"))?);
    for list in lists {
        ids.write_all(cast_slice(&list))?;
        for id in list {
            let i = id as usize;
            vectors.write_all(cast_slice(&x[i * D..(i + 1) * D]))?;
        }
    }
    vectors.flush()?;
    ids.flush()?;
    drop(x);
    fs::write(out.join("version"), &version)?;
    let mut layouts = json!({});
    for p in [1, 2, 4, 8] {
        for mode in ["lpt", "roundrobin", "contiguous"] {
            if p == 1 && mode != "lpt" {
                continue;
            }
            let name = format!("{mode}{p}");
            let dest = out.join(&name);
            fs::create_dir(&dest)?;
            let placement = layout(&counts, p, mode);
            let key = format!("{:x}", Sha256::digest(format!("{version}:{name}")));
            layouts[&name] = json!({"loads":placement.2,"lists":(0..p).map(|i|placement.0.iter().filter(|&&w|w==i).count()).collect::<Vec<_>>()});
            pack::write_manifest(&dest, &centers, D, &counts, placement, &key)?;
            fs::write(dest.join("ranges"), &version)?;
        }
    }
    let metrics = json!({"rows":N,"nlist":LISTS,"dimensions":D,"vector_sha256":sha,"centers_f32_sha256":centers_sha,"labels_sha256":labels_sha,"load_verify_s":loaded,"total_s":t.elapsed().as_secs_f64(),"max_list":counts.iter().max(),"min_list":counts.iter().min(),"layouts":layouts});
    println!("{}", serde_json::to_string_pretty(&metrics)?);
    Ok(())
}

pub fn load_ranges(root: &Path, r: &Router, w: usize) -> Result<(Vec<i64>, Vec<f32>)> {
    let base = root.parent().unwrap();
    let version = fs::read_to_string(root.join("ranges"))?;
    let key = format!(
        "{:x}",
        Sha256::digest(format!(
            "{version}:{}",
            root.file_name().unwrap().to_string_lossy()
        ))
    );
    ensure!(
        cfg!(target_endian = "little")
            && key == r.version
            && fs::read_to_string(base.join("version"))? == version,
        "Version mismatch"
    );
    let mut ids = vec![0i64; r.sizes[w]];
    let mut vectors = vec![0f32; r.sizes[w] * r.d];
    let mut idfile = File::open(base.join("ids.i64"))?;
    let mut vecfile = File::open(base.join("vectors.f32"))?;
    let mut start = 0usize;
    for (j, &n) in r.counts.iter().enumerate() {
        if r.owners[j] == w && n > 0 {
            let a = r.start[j];
            idfile.seek(SeekFrom::Start((start * 8) as u64))?;
            idfile.read_exact(cast_slice_mut(&mut ids[a..a + n]))?;
            vecfile.seek(SeekFrom::Start((start * r.d * 4) as u64))?;
            vecfile.read_exact(cast_slice_mut(&mut vectors[a * r.d..(a + n) * r.d]))?;
        }
        start += n;
    }
    ensure!(
        start == N
            && vectors.iter().all(|v| v.is_finite())
            && ids.iter().all(|&id| (0..N as i64).contains(&id)),
        "Bad shard data"
    );
    Ok((ids, vectors))
}
#[test]
fn placement_preserves_offsets_and_total() {
    let counts = [60, 40, 11, 5, 2, 2];
    for mode in ["lpt", "roundrobin", "contiguous"] {
        let (owners, starts, loads) = layout(&counts, 2, mode);
        let mut sizes = vec![0; 2];
        for (j, &owner) in owners.iter().enumerate() {
            assert_eq!(starts[j], sizes[owner]);
            sizes[owner] += counts[j];
        }
        assert_eq!(sizes, loads);
        assert_eq!(loads.iter().sum::<usize>(), 120);
        if mode == "lpt" {
            assert_eq!(loads, [60, 60]);
        }
    }
}

// Reconstruct the cloud list memberships on a laptop without another vector copy.
pub fn mirror(c: &Path, labels: &Path, record: &Path, out: &Path) -> Result<()> {
    let info: Value = serde_json::from_slice(&fs::read(record)?)?;
    let audit: Value = serde_json::from_slice(&fs::read("results/openrouter-backfill.json")?)?;
    let centers = centers(c)?;
    let raw = fs::read(labels)?;
    ensure!(
        raw.len() == N * 2
            && info["rows"] == N
            && info["vector_sha256"] == audit["vector_sha256"]
            && info["labels_sha256"] == format!("{:x}", Sha256::digest(&raw))
            && info["centers_f32_sha256"]
                == format!("{:x}", Sha256::digest(cast_slice::<f32, u8>(&centers))),
        "Cloud model, label stream or cache mismatch"
    );
    let mut counts = vec![0usize; LISTS];
    let mut hash = Sha256::new();
    hash.update(info.to_string());
    fs::create_dir(out)?;
    for (b, chunk) in raw.chunks(BLOCK * 2).enumerate() {
        let ids: Vec<_> = chunk
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&a| u16::from_le_bytes(a) as usize)
            .collect();
        for &j in &ids {
            ensure!(j < LISTS, "Invalid list ID");
            counts[j] += 1;
        }
        let page = crate::full::invert(&ids);
        fs::write(out.join(format!("{:09}.ivf", b * BLOCK)), cast_slice(&page))?;
    }
    pack::manifest(
        out,
        &centers,
        D,
        &counts,
        1,
        &format!("{:x}", hash.finalize()),
    )
}

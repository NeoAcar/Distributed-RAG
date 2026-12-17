//! Assign complete frozen lists in descending size order. Only the placement changes.
use crate::index::{Router, Shard};
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

pub(crate) fn header(w: &mut impl Write, dtype: &str, shape: &str) -> Result<()> {
    let text = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({shape}), }}");
    let width = (text.len() + 11).div_ceil(64) * 64 - 10;
    w.write_all(b"\x93NUMPY\x01\x00")?;
    w.write_all(&(width as u16).to_le_bytes())?;
    writeln!(w, "{text:<space$}", space = width - 1)?;
    Ok(())
}
pub(crate) fn place(counts: &[usize], p: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut owners = vec![0; counts.len()];
    let mut loads = vec![0; p];
    let mut order: Vec<_> = (0..counts.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
    for i in order {
        let w = (0..p).min_by_key(|&w| loads[w]).unwrap();
        owners[i] = w;
        loads[w] += counts[i];
    }
    offsets(counts, owners, p)
}
pub(crate) fn offsets(
    counts: &[usize],
    owners: Vec<usize>,
    p: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut starts = vec![0; counts.len()];
    let mut loads = vec![0; p];
    for (j, &w) in owners.iter().enumerate() {
        starts[j] = loads[w];
        loads[w] += counts[j];
    }
    (owners, starts, loads)
}
pub fn repack(root: &Path, output: &Path, p: usize) -> Result<()> {
    let r = Router::load(root)?;
    ensure!(
        p > 0 && p <= r.counts.iter().filter(|&&n| n > 0).count(),
        "Need one non-empty list per worker"
    );
    let (owners, _, loads) = place(&r.counts, p);
    let version = format!("{:x}", Sha256::digest(format!("{}:lpt-v1:{p}", r.version)));
    let shards = (0..r.sizes.len())
        .map(|w| Shard::load(root, &r, w))
        .collect::<Result<Vec<_>>>()?;
    fs::create_dir(output)?;
    for (w, &n) in loads.iter().enumerate() {
        let dir = output.join(w.to_string());
        fs::create_dir(&dir)?;
        let mut ids = BufWriter::new(File::create(dir.join("ids.npy"))?);
        let mut data = BufWriter::with_capacity(262144, File::create(dir.join("vectors.npy"))?);
        header(&mut ids, "<i8", &format!("{n},"))?;
        header(&mut data, "<f4", &format!("{n}, {}", r.d))?;
        let mut buf = Vec::<u8>::with_capacity(262144);
        for (j, &owner) in owners.iter().enumerate() {
            if owner != w {
                continue;
            }
            let shard = &shards[r.owners[j]];
            let lo = r.start[j];
            let hi = lo + r.counts[j];
            for id in &shard.ids[lo..hi] {
                ids.write_all(&id.to_le_bytes())?;
            }
            for block in shard.x[lo * r.d..hi * r.d].chunks(65536) {
                buf.clear();
                buf.extend(block.iter().flat_map(|x| x.to_le_bytes()));
                data.write_all(&buf)?;
            }
        }
        data.flush()?;
        ids.flush()?;
        fs::write(dir.join("version"), &version)?;
    }
    manifest(output, &r.centers, r.d, &r.counts, p, &version)
}

pub(crate) fn manifest(
    output: &Path,
    centers: &[f32],
    d: usize,
    counts: &[usize],
    p: usize,
    version: &str,
) -> Result<()> {
    write_manifest(output, centers, d, counts, place(counts, p), version)
}
pub(crate) fn write_manifest(
    output: &Path,
    centers: &[f32],
    d: usize,
    counts: &[usize],
    placement: (Vec<usize>, Vec<usize>, Vec<usize>),
    version: &str,
) -> Result<()> {
    let (owners, starts, loads) = placement;
    let mut zip = ZipWriter::new(BufWriter::new(File::create(output.join("routing.tmp"))?));
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let n = owners.len();
    zip.start_file("centers.npy", opts)?;
    header(&mut zip, "<f4", &format!("{n}, {d}"))?;
    let bytes: Vec<u8> = centers.iter().flat_map(|x| x.to_le_bytes()).collect();
    zip.write_all(&bytes)?;
    zip.start_file("owners.npy", opts)?;
    header(&mut zip, "<i4", &format!("{n},"))?;
    for w in owners {
        zip.write_all(&i32::try_from(w)?.to_le_bytes())?;
    }
    for (name, vec) in [("start.npy", &starts[..]), ("counts.npy", counts)] {
        zip.start_file(name, opts)?;
        header(&mut zip, "<i8", &format!("{n},"))?;
        for &x in vec {
            zip.write_all(&i64::try_from(x)?.to_le_bytes())?;
        }
    }
    zip.start_file("version.npy", opts)?;
    header(&mut zip, "<U64", "")?;
    for b in version.bytes() {
        zip.write_all(&u32::from(b).to_le_bytes())?;
    }
    zip.finish()?.flush()?;
    fs::rename(output.join("routing.tmp"), output.join("routing.npz"))?;
    eprintln!("Owner sizes: {loads:?}");
    Ok(())
}
#[test]
fn balance() {
    let (owners, starts, loads) = place(&[400, 300, 100, 80, 50, 40, 20, 10], 2);
    assert_eq!(loads, [500, 500]);
    assert_eq!(owners[1], 1);
    assert_eq!(starts[2], 300);
}

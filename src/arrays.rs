//! The shared index uses C-order little-endian NPY arrays and uncompressed NPZ.
use anyhow::{bail, ensure, Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use zip::ZipArchive;

pub type Archive = ZipArchive<File>;
pub fn open(path: &Path) -> Result<Archive> {
    Ok(ZipArchive::new(
        File::open(path).with_context(|| path.display().to_string())?,
    )?)
}

fn header(mut r: impl Read, dtype: &str) -> Result<Vec<usize>> {
    let mut magic = [0; 8];
    r.read_exact(&mut magic)?;
    ensure!(&magic[..6] == b"\x93NUMPY", "Expected an NPY array");
    let mut raw = [0; 4];
    match magic[6] {
        1 => r.read_exact(&mut raw[..2])?,
        2 | 3 => r.read_exact(&mut raw)?,
        _ => bail!("Unsupported NPY version"),
    };
    let n = u32::from_le_bytes(raw) as usize;
    ensure!(n < 65536, "Oversized header");
    let mut buf = vec![0; n];
    r.read_exact(&mut buf)?;
    let h = std::str::from_utf8(&buf)?;
    ensure!(
        h.contains(&format!("'descr': '{dtype}'")) && h.contains("'fortran_order': False"),
        "Wrong type or layout: {h}"
    );
    let shape = h
        .split_once("'shape': (")
        .and_then(|(_, v)| v.split_once(')'))
        .context("Missing shape")?
        .0;
    Ok(shape
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()?)
}
pub trait Number: Copy {
    const DTYPE: &'static str;
    const WIDTH: usize;
    fn decode(b: &[u8]) -> Self;
}
macro_rules! number {
    ($t:ty,$dt:expr) => {
        impl Number for $t {
            const DTYPE: &'static str = $dt;
            const WIDTH: usize = std::mem::size_of::<$t>();
            fn decode(b: &[u8]) -> Self {
                Self::from_le_bytes(b.try_into().unwrap())
            }
        }
    };
}
number!(i64, "<i8");
number!(i32, "<i4");
number!(f32, "<f4");

pub fn array<T: Number>(reader: impl Read) -> Result<(Vec<usize>, Vec<T>)> {
    let mut r = BufReader::with_capacity(256 * 1024, reader);
    let shape = header(&mut r, T::DTYPE)?;
    let n = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .context("Invalid array size")?;
    let mut v = Vec::new();
    v.try_reserve_exact(n)?;
    let mut buf = vec![0u8; 256 * 1024];
    while v.len() < n {
        let size = (n - v.len()).min(buf.len() / T::WIDTH) * T::WIDTH;
        r.read_exact(&mut buf[..size])?;
        v.extend(buf[..size].chunks_exact(T::WIDTH).map(T::decode));
    }
    ensure!(r.fill_buf()?.is_empty(), "Unexpected trailing bytes");
    Ok((shape, v))
}

pub fn version(a: &mut Archive) -> Result<String> {
    let mut r = a.by_name("version.npy")?;
    ensure!(
        header(&mut r, "<U64")?.is_empty(),
        "Expected scalar version"
    );
    let mut text = String::new();
    for _ in 0..64 {
        let mut b = [0; 4];
        r.read_exact(&mut b)?;
        let ch = char::from_u32(u32::from_le_bytes(b)).context("Bad version")?;
        ensure!(ch.is_ascii_hexdigit(), "Invalid version");
        text.push(ch);
    }
    Ok(text)
}

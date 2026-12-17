use crate::arrays::{self, array};
use anyhow::{ensure, Result};
use std::fs::{self, File};
use std::path::Path;

pub const K: usize = 10;
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub score: f32,
    pub id: i64,
}

fn ahead(a: Hit, b: Hit) -> bool {
    a.score > b.score || (a.score == b.score && a.id < b.id)
}
pub fn insert(hits: &mut Vec<Hit>, h: Hit) {
    if hits.len() == K {
        if !ahead(h, hits[K - 1]) {
            return;
        }
        hits.pop();
    }
    let pos = hits.partition_point(|&old| ahead(old, h));
    hits.insert(pos, h);
}

// Independent partial sums let LLVM vectorize without fast-math flags.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0f32; 16];
    let (ac, atail) = a.as_chunks::<16>();
    let (bc, btail) = b.as_chunks::<16>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + atail.iter().zip(btail).map(|(x, y)| x * y).sum::<f32>()
}

pub struct Router {
    pub centers: Vec<f32>,
    norm: Vec<f32>,
    pub d: usize,
    pub owners: Vec<usize>,
    pub counts: Vec<usize>,
    pub start: Vec<usize>,
    pub sizes: Vec<usize>,
    pub version: String,
    pub digest: [u8; 32],
}
impl Router {
    pub fn load(path: &Path) -> Result<Self> {
        let mut a = arrays::open(&path.join("routing.npz"))?;
        let (shape, centers) = array::<f32>(a.by_name("centers.npy")?)?;
        ensure!(
            shape.len() == 2 && shape[1] > 0 && centers.iter().all(|x| x.is_finite()),
            "Invalid centers"
        );
        let d = shape[1];
        let norm = centers.chunks_exact(d).map(|x| dot(x, x)).collect();
        let (_, owners) = array::<i32>(a.by_name("owners.npy")?)?;
        let (_, counts) = array::<i64>(a.by_name("counts.npy")?)?;
        let (_, start) = array::<i64>(a.by_name("start.npy")?)?;
        let version = arrays::version(&mut a)?;
        let mut digest = [0; 32];
        for (i, v) in digest.iter_mut().enumerate() {
            *v = u8::from_str_radix(&version[i * 2..i * 2 + 2], 16)?;
        }
        let owners = owners
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let counts = counts
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let start = start
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let n = shape[0];
        ensure!(
            n > 0 && owners.len() == n && counts.len() == n && start.len() == n,
            "Incomplete routing table"
        );
        let max = *owners.iter().max().unwrap();
        ensure!(max < n, "Invalid worker count");
        let mut sizes = vec![0usize; max + 1];
        for j in 0..n {
            let w = owners[j];
            ensure!(start[j] == sizes[w], "Invalid list offset");
            sizes[w] = sizes[w]
                .checked_add(counts[j])
                .ok_or_else(|| anyhow::anyhow!("Size overflow"))?;
        }
        Ok(Self {
            centers,
            norm,
            d,
            owners,
            counts,
            start,
            sizes,
            version,
            digest,
        })
    }
    pub fn route(&self, q: &[f32], p: usize) -> Result<Vec<Vec<usize>>> {
        ensure!(
            q.len() == self.d && q.iter().all(|x| x.is_finite()),
            "Invalid query"
        );
        let mut groups = vec![Vec::new(); self.sizes.len()];
        ensure!(p <= self.counts.len(), "Too many probes");
        if p > 0 {
            let mut nearest: Vec<_> = self
                .centers
                .chunks_exact(self.d)
                .enumerate()
                .map(|(j, c)| (self.norm[j] - 2. * dot(c, q), j))
                .collect();
            nearest.select_nth_unstable_by(p - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for &(_, j) in &nearest[..p] {
                if self.counts[j] > 0 {
                    groups[self.owners[j]].push(j);
                }
            }
        }
        Ok(groups)
    }
}
pub struct Shard {
    w: usize,
    pub ids: Vec<i64>,
    pub x: Vec<f32>,
}
impl Shard {
    pub fn load(path: &Path, r: &Router, w: usize) -> Result<Self> {
        ensure!(w < r.sizes.len(), "Unknown worker");
        if path.join("ranges").is_file() {
            let (ids, x) = crate::cloud::load_ranges(path, r, w)?;
            return Ok(Self { w, ids, x });
        }
        let folder = path.join(w.to_string());
        ensure!(
            fs::read_to_string(folder.join("version"))? == r.version,
            "Shard version mismatch"
        );
        let (id_shape, ids) = array::<i64>(File::open(folder.join("ids.npy"))?)?;
        let (shape, x) = array::<f32>(File::open(folder.join("vectors.npy"))?)?;
        ensure!(
            id_shape == [r.sizes[w]] && shape == [r.sizes[w], r.d],
            "Invalid shard shape"
        );
        ensure!(x.iter().all(|v| v.is_finite()), "Nonfinite embedding");
        Ok(Self { w, ids, x })
    }
    pub fn search(&self, r: &Router, q: &[f32], lists: &[usize]) -> Result<(Vec<Hit>, usize)> {
        let mut hits = Vec::with_capacity(K);
        let mut scanned = 0;
        let mut scan = |lo: usize, n: usize| {
            let hi = lo + n;
            for (&id, row) in self.ids[lo..hi]
                .iter()
                .zip(self.x[lo * r.d..hi * r.d].chunks_exact(r.d))
            {
                insert(
                    &mut hits,
                    Hit {
                        id,
                        score: dot(row, q),
                    },
                );
            }
            scanned += n;
        };
        if lists.is_empty() {
            scan(0, self.ids.len())
        } else {
            for &j in lists {
                ensure!(r.owners.get(j) == Some(&self.w), "Incorrect owner");
                scan(r.start[j], r.counts[j]);
            }
        }
        Ok((hits, scanned))
    }
}
#[cfg(test)]
pub fn small_index() -> (Router, Vec<Shard>) {
    let router = Router {
        centers: vec![1., 0., 0., 1., -1., 0.],
        norm: vec![1.; 3],
        d: 2,
        owners: vec![0, 1, 0],
        counts: vec![11, 2, 0],
        start: vec![0, 0, 11],
        sizes: vec![11, 2],
        version: "00".repeat(32),
        digest: [0; 32],
    };
    let first = Shard {
        w: 0,
        ids: (1..=11).rev().collect(),
        x: [1., 0.].repeat(11),
    };
    let second = Shard {
        w: 1,
        ids: vec![99, 100],
        x: vec![0., 1., 0., 1.],
    };
    (router, vec![first, second])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties() {
        let mut hits = vec![];
        for id in (0..40).rev() {
            insert(&mut hits, Hit { id, score: 1. });
        }
        assert_eq!(
            hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
    }
    #[test]
    fn dot_remainder() {
        for d in 1..66 {
            assert_eq!(dot(&vec![2.; d], &vec![3.; d]), 6. * d as f32);
        }
    }
}

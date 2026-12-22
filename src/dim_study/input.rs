use super::{Queries, Scalar};
use crate::{
    arrays,
    full::{block, BLOCK, D, LISTS, N, QUERIES},
    index::{dot, insert, Hit, Router, K},
    pack,
};
use anyhow::{ensure, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub(super) struct Query {
    pub vector: Vec<f32>,
    pub lists: Vec<usize>,
    pub exact: Vec<i64>,
    pub relevant: Vec<i64>,
}

pub(super) struct Input {
    pub queries: Vec<Query>,
    pub counts: Vec<usize>,
    pub owners: Vec<usize>,
    pub(super) assignments: Vec<usize>,
    vector_hash: String,
}

pub(super) struct List<T> {
    pub owner: usize,
    pub ids: Vec<i64>,
    pub rows: Vec<T>,
    pub parity: Vec<T>,
    pub norms: Vec<u32>,
}

impl Input {
    pub fn open(
        data: &Path,
        index: &Path,
        q: &Queries,
        p: usize,
        probes: usize,
        n: usize,
    ) -> Result<Self> {
        Self::open_index(data, index, q, p, probes, n, false)
    }
    pub(super) fn open_spherical(
        data: &Path,
        index: &Path,
        q: &Queries,
        p: usize,
        probes: usize,
        n: usize,
    ) -> Result<Self> {
        Self::open_index(data, index, q, p, probes, n, true)
    }
    fn open_index(
        data: &Path,
        index: &Path,
        q: &Queries,
        p: usize,
        probes: usize,
        n: usize,
        spherical: bool,
    ) -> Result<Self> {
        let freeze_path = if spherical {
            index.join("freeze.json")
        } else {
            Path::new("results/full-cloud/freeze.json").to_path_buf()
        };
        let label_path = if spherical {
            index.join("assign.u16")
        } else {
            Path::new("artifacts/fit/assign-8.u16").to_path_buf()
        };
        let freeze: Value = serde_json::from_slice(&fs::read(freeze_path)?)?;
        let router = Router::load(index)?;
        let raw = fs::read(label_path)?;
        let nlist = router.counts.len();
        ensure!(
            nlist > 0
                && nlist <= u16::MAX as usize + 1
                && probes <= nlist
                && if spherical {
                    freeze["nlist"] == nlist
                } else {
                    nlist == LISTS
                },
            "Invalid index size or probe count"
        );
        if spherical {
            ensure!(
                freeze["metric"] == "spherical_cosine"
                    && router
                        .centers
                        .as_chunks::<D>()
                        .0
                        .iter()
                        .all(|c| (dot(c, c) - 1.).abs() < 1e-5),
                "Expected unit spherical centers"
            );
        }
        ensure!(
            cfg!(target_endian = "little")
                && router.d == D
                && router.sizes == [N]
                && freeze["rows"] == N
                && freeze["labels_sha256"] == format!("{:x}", Sha256::digest(&raw))
                && freeze["centers_f32_sha256"]
                    == format!(
                        "{:x}",
                        Sha256::digest(bytemuck::cast_slice::<f32, u8>(&router.centers))
                    )
                && raw.len() == 2 * N,
            "Expected verified routing and assignments"
        );
        let mut counts = vec![0; nlist];
        let mut assignments = Vec::with_capacity(N);
        for &pair in raw.as_chunks::<2>().0 {
            let j = u16::from_le_bytes(pair) as usize;
            ensure!(j < nlist, "Invalid assignment");
            counts[j] += 1;
            assignments.push(j);
        }
        ensure!(counts == router.counts, "List counts disagree");
        let (filename, query_count, depth) = if n > QUERIES {
            ("dim-truth-100.npz", q.labels.len(), 100)
        } else {
            ("full-truth.npz", QUERIES, K)
        };
        ensure!(n > 0 && n <= query_count, "Invalid reference query count");
        let mut archive = arrays::open(&data.join(filename))?;
        let (shape, v) = arrays::array::<f32>(archive.by_name("q.npy")?)?;
        let (idshape, ids) = arrays::array::<i64>(archive.by_name("ids.npy")?)?;
        let (_, qids) = arrays::array::<i64>(archive.by_name("qids.npy")?)?;
        let (_, rows) = arrays::array::<i64>(archive.by_name("n.npy")?)?;
        ensure!(
            shape == [query_count, D]
                && idshape == [query_count, depth]
                && rows == [N as i64]
                && qids.len() == query_count
                && q.eval.starts_with(&v),
            "Wrong exhaustive reference"
        );
        let mut queries = Vec::new();
        for i in 0..n {
            ensure!(q.labels[i]["id"] == qids[i], "Query IDs disagree");
            let relevant: Vec<i64> = serde_json::from_value(q.labels[i]["relevant"].clone())?;
            ensure!(!relevant.is_empty(), "Missing relevant IDs");
            let vector = v[i * D..(i + 1) * D].to_vec();
            let mut lists = if probes == 0 {
                (0..nlist).collect()
            } else if spherical {
                spherical_lists(&router, &vector, probes)
            } else {
                router.route(&vector, probes)?.remove(0)
            };
            lists.sort_unstable();
            let exact = ids[i * depth..(i + 1) * depth].to_vec();
            let mut unique = std::collections::HashSet::new();
            ensure!(
                exact
                    .iter()
                    .all(|&id| (0..N as i64).contains(&id) && unique.insert(id)),
                "Invalid or repeated reference neighbor"
            );
            queries.push(Query {
                vector,
                lists,
                exact,
                relevant,
            });
        }
        let owners = pack::place(&counts, p).0;
        Ok(Self {
            queries,
            owners,
            counts,
            assignments,
            vector_hash: freeze["vector_sha256"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
        })
    }

    // Materialize only the union of probed lists. Hash the complete corpus in
    // row order, including rows not selected for this run.
    pub fn load<T: Scalar>(&self, data: &Path, fp: &mut [Vec<Hit>]) -> Result<Vec<List<T>>> {
        let mut routed = vec![Vec::new(); self.counts.len()];
        for (a, query) in self.queries.iter().enumerate() {
            for &j in &query.lists {
                routed[j].push(a);
            }
        }
        let mut lists: Vec<_> = (0..self.counts.len())
            .map(|j| {
                let n = if !routed[j].is_empty() {
                    self.counts[j]
                } else {
                    0
                };
                List {
                    owner: self.owners[j],
                    ids: Vec::with_capacity(n),
                    rows: Vec::with_capacity(n * D),
                    parity: vec![],
                    norms: vec![],
                }
            })
            .collect();
        self.visit(data, |i, rows, labels| {
            for (offset, row) in rows.as_chunks::<D>().0.iter().enumerate() {
                let id = i + offset;
                let j = labels[offset];
                if !routed[j].is_empty() {
                    // In integer-only runs keep just the FP32 top tens, using the
                    // original course scoring kernel before rounding each row.
                    if !fp.is_empty() {
                        for &a in &routed[j] {
                            insert(
                                &mut fp[a],
                                Hit {
                                    id: id as i64,
                                    score: dot(row, &self.queries[a].vector),
                                },
                            );
                        }
                    }
                    let list = &mut lists[j];
                    list.ids.push(id as i64);
                    list.rows.extend(row.iter().copied().map(T::convert));
                }
            }
        })?;
        Ok(lists)
    }

    pub fn visit(
        &self,
        data: &Path,
        mut consume: impl FnMut(usize, &[f32], &[usize]),
    ) -> Result<()> {
        let mut hash = Sha256::new();
        for i in (0..N).step_by(BLOCK) {
            let rows = block(data, i)?;
            hash.update(bytemuck::cast_slice::<f32, u8>(&rows));
            consume(i, &rows, &self.assignments[i..i + rows.len() / D]);
        }
        ensure!(
            format!("{:x}", hash.finalize()) == self.vector_hash,
            "Corpus digest mismatch"
        );
        Ok(())
    }
}

// Cosine routing on unit global centers, with deterministic tie ordering.
pub(super) fn spherical_lists(router: &Router, q: &[f32], probes: usize) -> Vec<usize> {
    let mut nearest: Vec<_> = router
        .centers
        .as_chunks::<D>()
        .0
        .iter()
        .enumerate()
        .map(|(j, c)| (dot(c, q), j))
        .collect();
    nearest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    nearest.truncate(probes);
    nearest
        .into_iter()
        .filter_map(|(_, j)| (router.counts[j] > 0).then_some(j))
        .collect()
}

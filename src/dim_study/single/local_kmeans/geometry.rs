//! Global/local intersections and per-local-cluster signed orthogonal permutations.
use super::*;
use rand::{rngs::StdRng, SeedableRng};
const C: usize = 256;
const METHODS: [&str; 10] = [
    "cutoff",
    "local_centroid",
    "local_population_mean",
    "intersection",
    "aligned_score_centroid",
    "aligned_labels_raw_centroid",
    "local_midpoint",
    "intersection_midpoint",
    "aligned_score_midpoint",
    "aligned_labels_midpoint",
];

#[derive(Clone, Copy)]
struct Permutation {
    source: [usize; W],
    sign: Part,
}
impl Permutation {
    fn apply(&self, x: &Part) -> Part {
        std::array::from_fn(|i| self.sign[i] * x[self.source[i]])
    }
}

// Hungarian algorithm: maximize the absolute cross-moment, then choose each sign.
// Rows are output coordinates, columns are original worker coordinates.
fn align(moment: &[[f64; W]; W]) -> Permutation {
    let mut u = [0.; W + 1];
    let mut v = [0.; W + 1];
    let mut p = [0usize; W + 1];
    let mut way = [0usize; W + 1];
    for i in 1..=W {
        p[0] = i;
        let mut j0 = 0;
        let mut min = [f64::INFINITY; W + 1];
        let mut used = [false; W + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0;
            for j in 1..=W {
                if !used[j] {
                    let cur = -moment[i0 - 1][j - 1].abs() - u[i0] - v[j];
                    if cur < min[j] {
                        min[j] = cur;
                        way[j] = j0;
                    }
                    if min[j] < delta {
                        delta = min[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=W {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    min[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut source = [0; W];
    for j in 1..=W {
        source[p[j] - 1] = j - 1;
    }
    Permutation {
        source,
        sign: std::array::from_fn(|i| if moment[i][source[i]] < 0. { -1. } else { 1. }),
    }
}

struct Models {
    original: Vec<Vec<Part>>,
    original_norms: Vec<Vec<f32>>,
    transforms: Vec<Vec<Permutation>>,
    aligned: Vec<Vec<Part>>,
    aligned_norms: Vec<Vec<f32>>,
}
impl Models {
    fn fit(rows: &[[f32; D]], labels: &[usize], target: &[Part]) -> Self {
        let mut original = Vec::new();
        let mut transforms = Vec::new();
        let mut aligned = Vec::new();
        let mut warped = rows.to_vec();
        for w in 0..P {
            eprintln!("fitting original and aligned worker {}", w + 1);
            let centers = fit(rows, w, C);
            let norms: Vec<_> = centers.iter().map(|c| dot(c, c)).collect();
            let ids: Vec<_> = rows
                .par_chunks(256)
                .flat_map_iter(|r| assign(r, w, &centers, &norms))
                .collect();
            let mut groups = vec![vec![]; C];
            for (r, &c) in ids.iter().enumerate() {
                groups[c as usize].push(r);
            }
            let maps: Vec<_> = groups
                .par_iter()
                .map(|g| {
                    let mut cross = [[0.; W]; W];
                    for &r in g {
                        let x = &rows[r].as_chunks::<W>().0[w];
                        let y = &target[labels[r]];
                        for (i, row) in cross.iter_mut().enumerate() {
                            for (a, &b) in row.iter_mut().zip(x) {
                                *a += y[i] as f64 * b as f64;
                            }
                        }
                    }
                    align(&cross)
                })
                .collect();
            warped
                .par_iter_mut()
                .zip(rows.par_iter().zip(&ids))
                .for_each(|(out, (row, &c))| {
                    out.as_chunks_mut::<W>().0[w] =
                        maps[c as usize].apply(&row.as_chunks::<W>().0[w]);
                });
            aligned.push(fit(&warped, w, C));
            original.push(centers);
            transforms.push(maps);
        }
        let norms = |c: &Vec<Vec<Part>>| {
            c.iter()
                .map(|v| v.iter().map(|c| dot(c, c)).collect())
                .collect()
        };
        Self {
            original_norms: norms(&original),
            aligned_norms: norms(&aligned),
            original,
            transforms,
            aligned,
        }
    }
}

#[derive(Clone, Copy)]
struct Population {
    count: usize,
    sum: [f64; W],
    squared_norm: f64,
}
impl Default for Population {
    fn default() -> Self {
        Self {
            count: 0,
            sum: [0.; W],
            squared_norm: 0.,
        }
    }
}
impl Population {
    fn add(&mut self, x: &Part, squared_norm: f32) {
        self.count += 1;
        self.squared_norm += squared_norm as f64;
        for (a, &b) in self.sum.iter_mut().zip(x) {
            *a += b as f64;
        }
    }
    fn mean_norm(&self) -> f32 {
        if self.count == 0 {
            0.
        } else {
            (self.squared_norm / self.count as f64) as f32
        }
    }
    fn mean(&self) -> Part {
        if self.count == 0 {
            [0.; W]
        } else {
            std::array::from_fn(|i| (self.sum[i] / self.count as f64) as f32)
        }
    }
}
struct Metadata {
    intersection: Vec<Population>,
    old: Vec<Population>,
    new_raw: Vec<Population>,
    new_warped: Vec<Population>,
    new_table: Vec<usize>,
}
impl Metadata {
    fn new(lists: usize) -> Self {
        Self {
            intersection: vec![Population::default(); lists * C],
            old: vec![Population::default(); C],
            new_raw: vec![Population::default(); C],
            new_warped: vec![Population::default(); C],
            new_table: vec![0; lists * C],
        }
    }
}
#[derive(Clone, Copy, Default)]
struct Tags {
    old: [u8; P],
    new: [u8; P],
}

pub(crate) fn run(data: &Path, input: &Input, euclidean: bool) -> Result<()> {
    let methods = &METHODS[..if euclidean { 10 } else { 6 }];
    let raw = fs::read("artifacts/fit/global-centroid-pca48.f32")?;
    ensure!(
        raw.len() == input.counts.len() * W * 4,
        "Invalid global target"
    );
    let target: Vec<Part> = raw
        .as_chunks::<{ W * 4 }>()
        .0
        .iter()
        .map(|r| {
            std::array::from_fn(|i| f32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect();
    let sampled = sample(data)?;
    let sample_ids =
        rand::seq::index::sample(&mut StdRng::seed_from_u64(411), N, sampled.len() / D);
    let labels: Vec<_> = sample_ids.iter().map(|id| input.assignments[id]).collect();
    let mut baseline = Vec::new();
    for t in balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
    {
        eprintln!("{} fitting geometry", t.name);
        let fit_rows: Vec<_> = sampled.par_chunks(D).map(|r| t.apply(r)).collect();
        let models = Models::fit(&fit_rows, &labels, &target);
        drop(fit_rows);
        let mut tags = vec![Tags::default(); N];
        let mut metadata: Vec<_> = (0..P).map(|_| Metadata::new(input.counts.len())).collect();
        let mut states: Vec<_> = input
            .queries
            .iter()
            .map(|q| State {
                q: t.apply(&q.vector),
                workers: Default::default(),
                totals: Default::default(),
            })
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!(
                    "{} geometry block {}",
                    t.name,
                    start / crate::full::BLOCK + 1
                );
            }
            let matrix: Vec<_> = rows.par_chunks(D).map(|r| t.apply(r)).collect();
            let part_norms: Vec<[f32; P]> = matrix
                .par_iter()
                .map(|r| {
                    std::array::from_fn(|w| {
                        let x = &r.as_chunks::<W>().0[w];
                        dot(x, x)
                    })
                })
                .collect();
            let mut warped = matrix.clone();
            let block = &mut tags[start..start + labels.len()];
            block
                .par_chunks_mut(256)
                .zip(matrix.par_chunks(256).zip(warped.par_chunks_mut(256)))
                .for_each(|(out, (rows, wr))| {
                    for w in 0..P {
                        let ids = assign(rows, w, &models.original[w], &models.original_norms[w]);
                        for ((tag, warp), (row, &c)) in
                            out.iter_mut().zip(wr.iter_mut()).zip(rows.iter().zip(&ids))
                        {
                            tag.old[w] = c as u8;
                            warp.as_chunks_mut::<W>().0[w] =
                                models.transforms[w][c as usize].apply(&row.as_chunks::<W>().0[w]);
                        }
                        for (tag, c) in out.iter_mut().zip(assign(
                            wr,
                            w,
                            &models.aligned[w],
                            &models.aligned_norms[w],
                        )) {
                            tag.new[w] = c as u8;
                        }
                    }
                });
            metadata.par_iter_mut().enumerate().for_each(|(w, m)| {
                for ((((row, warp), tag), &j), norms) in matrix
                    .iter()
                    .zip(&warped)
                    .zip(block.iter())
                    .zip(labels)
                    .zip(&part_norms)
                {
                    let a = tag.old[w] as usize;
                    let b = tag.new[w] as usize;
                    let x = &row.as_chunks::<W>().0[w];
                    m.intersection[j * C + a].add(x, norms[w]);
                    m.old[a].add(x, norms[w]);
                    m.new_raw[b].add(x, norms[w]);
                    m.new_warped[b].add(&warp.as_chunks::<W>().0[w], norms[w]);
                    m.new_table[j * C + b] += 1;
                }
            });
            let mut lists = vec![vec![]; input.counts.len()];
            for (r, &j) in labels.iter().enumerate() {
                lists[j].push(r);
            }
            let tiles: Vec<Vec<_>> = lists
                .iter()
                .map(|ids| {
                    ids.chunks(TILE)
                        .map(|chunk| Tile::new(&matrix, chunk))
                        .collect()
                })
                .collect();
            states
                .par_iter_mut()
                .zip(&input.queries)
                .for_each(|(s, q)| {
                    let qnorm: [f32; P] = std::array::from_fn(|w| {
                        let x = &s.q.as_chunks::<W>().0[w];
                        dot(x, x)
                    });
                    for &j in &q.lists {
                        for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for (w, v) in s.q.as_chunks::<W>().0.iter().enumerate() {
                                // Exact orthogonal score is identical when both x and q
                                // are permuted. Preserve the original FP32 accumulation.
                                let scores = tile.scores(w * W, v);
                                for (&r, mut score) in chunk.iter().zip(scores) {
                                    if euclidean {
                                        score -= 0.5 * (qnorm[w] + part_norms[r][w]);
                                    }
                                    s.workers[w].push(Hit {
                                        id: (start + r) as i64,
                                        score,
                                    });
                                }
                            }
                        }
                    }
                });
        })?;
        let old_agreement: Vec<_> = metadata
            .iter()
            .map(|m| {
                agreement(
                    &m.intersection.iter().map(|p| p.count).collect::<Vec<_>>(),
                    C,
                )
            })
            .collect();
        let new_agreement: Vec<_> = metadata
            .iter()
            .map(|m| agreement(&m.new_table, C))
            .collect();
        let intersection: Vec<Vec<Part>> = metadata
            .iter()
            .map(|m| m.intersection.iter().map(Population::mean).collect())
            .collect();
        let pop_centroids: Vec<_> = metadata
            .iter()
            .map(|m| {
                (
                    m.old.iter().map(Population::mean).collect::<Vec<_>>(),
                    m.new_raw.iter().map(Population::mean).collect::<Vec<_>>(),
                    m.new_warped
                        .iter()
                        .map(Population::mean)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let nonempty = metadata
            .iter()
            .map(|m| m.intersection.iter().filter(|p| p.count > 0).count())
            .sum::<usize>();
        let population_norms: Vec<_> = metadata
            .iter()
            .map(|m| {
                (
                    m.old.iter().map(Population::mean_norm).collect::<Vec<_>>(),
                    m.intersection
                        .iter()
                        .map(Population::mean_norm)
                        .collect::<Vec<_>>(),
                    m.new_raw
                        .iter()
                        .map(Population::mean_norm)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        drop(metadata);
        let rows: Vec<Vec<Quality>> = states
            .par_iter_mut()
            .zip(&input.queries)
            .map(|(s, q)| {
                for w in &mut s.workers {
                    w.finish();
                }
                let parts = s.q.as_chunks::<W>().0;
                let qnorm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]));
                let warped_q: Vec<Vec<Part>> = models
                    .transforms
                    .iter()
                    .enumerate()
                    .map(|(w, m)| m.iter().map(|p| p.apply(&parts[w])).collect())
                    .collect();
                let mut out = Vec::new();
                for limit in LIMITS {
                    let (original, union) = merge(&s.workers, limit);
                    let coverage = q.exact[..K]
                        .iter()
                        .filter(|id| union.contains_key(id))
                        .count() as f64
                        / K as f64;
                    out.push(quality(&original, q, coverage));
                    let cutoff: [f32; P] = std::array::from_fn(|w| s.workers[w].0[limit - 1].score);
                    let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                    for (w, worker) in s.workers.iter().enumerate() {
                        for h in &worker.0[..limit] {
                            observed.entry(h.id).or_default()[w] = Some(h.score);
                        }
                    }
                    let mut hits: [Vec<Hit>; 9] = Default::default();
                    for (id, score) in observed {
                        let r = id as usize;
                        let tag = tags[r];
                        let j = input.assignments[r];
                        let mut sum = [0.; 9];
                        for w in 0..P {
                            if let Some(s) = score[w] {
                                for x in &mut sum {
                                    *x += s;
                                }
                                continue;
                            }
                            let a = tag.old[w] as usize;
                            let b = tag.new[w] as usize;
                            let v = &parts[w];
                            let (old, new_raw, new_warp) = &pop_centroids[w];
                            let mut values = [
                                dot(v, &models.original[w][a]),
                                dot(v, &old[a]),
                                dot(v, &intersection[w][j * C + a]),
                                dot(&warped_q[w][a], &new_warp[b]),
                                dot(v, &new_raw[b]),
                            ];
                            if euclidean {
                                let (old_norm, intersection_norm, new_norm) = &population_norms[w];
                                let n = [
                                    old_norm[a],
                                    old_norm[a],
                                    intersection_norm[j * C + a],
                                    new_norm[b],
                                    new_norm[b],
                                ];
                                for (score, norm) in values.iter_mut().zip(n) {
                                    *score -= 0.5 * (qnorm[w] + norm);
                                }
                            }
                            for (x, value) in sum.iter_mut().zip(values) {
                                *x += value.min(cutoff[w]);
                            }
                            if euclidean {
                                for (x, i) in sum[5..].iter_mut().zip([0, 2, 3, 4]) {
                                    *x += (values[i].min(cutoff[w]) + cutoff[w]) * 0.5;
                                }
                            }
                        }
                        for (h, score) in hits.iter_mut().zip(sum) {
                            insert(h, Hit { id, score });
                        }
                    }
                    out.extend(
                        hits[..methods.len() - 1]
                            .iter()
                            .map(|h| quality(h, q, coverage)),
                    );
                }
                out
            })
            .collect();
        let cols: Vec<Vec<Quality>> = (0..LIMITS.len() * methods.len())
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect();
        if t.name == "contiguous" {
            baseline = cols.clone();
        }
        for (i, col) in cols.iter().enumerate() {
            let l = i / methods.len();
            let m = i % methods.len();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
            let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
            println!(
                "{}",
                json!({"layout":t.name,"scoring":if euclidean{"euclidean"}else{"dot"},"method":methods[m],"local_k":C,"limit":LIMITS[l],"workers":P,"probes":64,"queries":col.len(),
                "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),
                "vs_cutoff":diff(&cols[l*methods.len()]),"vs_local_centroid":diff(&cols[l*methods.len()+1]),"vs_contiguous_cutoff":diff(&baseline[l*methods.len()]),
                "old_nmi":old_agreement.iter().map(|v|v.0).collect::<Vec<_>>(),"old_ari":old_agreement.iter().map(|v|v.1).collect::<Vec<_>>(),
                "new_nmi":new_agreement.iter().map(|v|v.0).collect::<Vec<_>>(),"new_ari":new_agreement.iter().map(|v|v.1).collect::<Vec<_>>(),"nonempty_intersections":nonempty})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_permutation_recovers_known_mapping_and_preserves_scores() {
        let mut cross = [[0.; W]; W];
        for (i, row) in cross.iter_mut().enumerate() {
            row[W - 1 - i] = if i % 2 == 0 { 2. } else { -3. };
        }
        let p = align(&cross);
        assert_eq!(p.source, std::array::from_fn(|i| W - 1 - i));
        let x = std::array::from_fn(|i| i as f32 / 100.);
        let q = std::array::from_fn(|i| (i % 7) as f32 / 100.);
        assert!((dot(&x, &q) - dot(&p.apply(&x), &p.apply(&q))).abs() < 1e-6);
    }
}

//! Single-round missing-score estimates with document-only centroid metadata.
use super::*;
use crate::{
    full::N,
    index::{dot, Router},
};
use rand::{rngs::StdRng, SeedableRng};
const P: usize = 8;
const W: usize = D / P;
const C: usize = 4;
type Part = [f32; W];
type Centers = [[Part; C]; P];
const METHODS: [&str; 8] = [
    "cutoff",
    "global_mean",
    "global_radius",
    "global_residual",
    "local_mean",
    "local_radius",
    "local_residual",
    "local_remaining_mean",
];

fn distance(a: &Part, b: &Part) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}
fn nearest(x: &Part, c: &[Part; C]) -> (usize, f32) {
    c.iter()
        .enumerate()
        .map(|(i, y)| (i, distance(x, y)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}
// Four independent local subclusters within each original IVF list.
fn fit(data: &Path, input: &Input, t: &Transform, global: &[[f32; D]]) -> Result<Vec<Centers>> {
    let s = sample(data)?;
    let ids = rand::seq::index::sample(&mut StdRng::seed_from_u64(411), N, s.len() / D);
    let mut groups = vec![Vec::new(); global.len()];
    for (id, row) in ids.iter().zip(s.as_chunks::<D>().0) {
        groups[input.assignments[id]].push(t.apply(row));
    }
    Ok(groups
        .par_iter()
        .zip(global)
        .map(|(docs, g)| {
            std::array::from_fn(|w| {
                let fallback = g.as_chunks::<W>().0[w];
                let mut c = std::array::from_fn(|i| {
                    docs.get(i * docs.len() / C)
                        .map_or(fallback, |d| d.as_chunks::<W>().0[w])
                });
                for _ in 0..10 {
                    let mut sums = [[0.; W]; C];
                    let mut counts = [0; C];
                    for d in docs {
                        let x = &d.as_chunks::<W>().0[w];
                        let (i, _) = nearest(x, &c);
                        counts[i] += 1;
                        for (a, b) in sums[i].iter_mut().zip(x) {
                            *a += b;
                        }
                    }
                    for i in 0..C {
                        if counts[i] > 0 {
                            for (a, b) in c[i].iter_mut().zip(sums[i]) {
                                *a = b / counts[i] as f32;
                            }
                        }
                    }
                }
                c
            })
        })
        .collect())
}
#[derive(Clone, Copy, Default)]
struct Meta {
    global: [f32; P],
    local: [f32; P],
    tag: [u8; P],
}
struct State {
    q: [f32; D],
    workers: [Local; P],
}
fn radius(squared: f32) -> f32 {
    // Conservative slack for FP32 distance and score computations on unit vectors.
    squared.sqrt() + 0.00001
}
fn metrics(hits: &[Hit], q: &super::super::input::Query, coverage: f64) -> Quality {
    Quality {
        coverage,
        overlap: hits.iter().filter(|h| q.exact[..K].contains(&h.id)).count() as f64 / K as f64,
        recall: hits.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
            / q.relevant.len() as f64,
        ..Default::default()
    }
}
pub(crate) fn run(data: &Path, input: &Input, path: &Path) -> Result<()> {
    let router = Router::load(path)?;
    let mut baseline = Vec::new();
    for t in balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
    {
        eprintln!("{} fit local subclusters", t.name);
        let global: Vec<_> = router
            .centers
            .as_chunks::<D>()
            .0
            .iter()
            .map(|c| t.apply(c))
            .collect();
        let local = fit(data, input, &t, &global)?;
        let mut meta = vec![Meta::default(); N];
        let mut gr = vec![[0f32; P]; global.len()];
        let mut lr = vec![[[0f32; C]; P]; global.len()];
        let mut sums = vec![[[[0f64; W]; C]; P]; global.len()];
        let mut counts = vec![[[0usize; C]; P]; global.len()];
        let mut states: Vec<_> = input
            .queries
            .iter()
            .map(|q| State {
                q: t.apply(&q.vector),
                workers: Default::default(),
            })
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!("{} block {}", t.name, start / crate::full::BLOCK + 1);
            }
            let matrix: Vec<_> = rows.par_chunks(D).map(|r| t.apply(r)).collect();
            meta[start..start + labels.len()]
                .par_iter_mut()
                .zip(matrix.par_iter().zip(labels))
                .for_each(|(m, (row, &j))| {
                    for (w, x) in row.as_chunks::<W>().0.iter().enumerate() {
                        m.global[w] = radius(distance(x, &global[j].as_chunks::<W>().0[w]));
                        let (c, r) = nearest(x, &local[j][w]);
                        m.tag[w] = c as u8;
                        m.local[w] = radius(r);
                    }
                });
            let mut lists = vec![vec![]; global.len()];
            for (r, &j) in labels.iter().enumerate() {
                lists[j].push(r);
                let m = &meta[start + r];
                for w in 0..P {
                    gr[j][w] = gr[j][w].max(m.global[w]);
                    let c = m.tag[w] as usize;
                    lr[j][w][c] = lr[j][w][c].max(m.local[w]);
                    counts[j][w][c] += 1;
                    for (sum, &x) in sums[j][w][c].iter_mut().zip(&matrix[r][w * W..(w + 1) * W]) {
                        *sum += x as f64;
                    }
                }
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
                    for &j in &q.lists {
                        for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for (w, v) in s.q.as_chunks::<W>().0.iter().enumerate() {
                                let scores = tile.scores(w * W, v);
                                for (&r, score) in chunk.iter().zip(scores) {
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
        let rows: Vec<Vec<Quality>> = states
            .par_iter_mut()
            .zip(&input.queries)
            .map(|(s, q)| {
                for w in &mut s.workers {
                    w.finish();
                }
                let parts = s.q.as_chunks::<W>().0;
                let norm: [f32; P] = std::array::from_fn(|w| dot(&parts[w], &parts[w]).sqrt());
                let gs: Vec<[f32; P]> = global
                    .iter()
                    .map(|g| std::array::from_fn(|w| dot(&parts[w], &g.as_chunks::<W>().0[w])))
                    .collect();
                let ls: Vec<[[f32; C]; P]> = local
                    .iter()
                    .map(|g| {
                        std::array::from_fn(|w| std::array::from_fn(|c| dot(&parts[w], &g[w][c])))
                    })
                    .collect();
                let totals: Vec<[[f64; C]; P]> = sums
                    .iter()
                    .map(|g| {
                        std::array::from_fn(|w| {
                            std::array::from_fn(|c| {
                                g[w][c]
                                    .iter()
                                    .zip(&parts[w])
                                    .map(|(x, y)| x * *y as f64)
                                    .sum()
                            })
                        })
                    })
                    .collect();
                let mut out = Vec::new();
                for limit in LIMITS {
                    let (original, union) = merge(&s.workers, limit);
                    let coverage = q.exact[..K]
                        .iter()
                        .filter(|id| union.contains_key(id))
                        .count() as f64
                        / K as f64;
                    out.push(metrics(&original, q, coverage));
                    let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
                    let cutoff: [f32; P] = std::array::from_fn(|w| s.workers[w].0[limit - 1].score);
                    let mut remaining_counts = counts.clone();
                    let mut remaining_totals = totals.clone();
                    for (w, worker) in s.workers.iter().enumerate() {
                        for h in &worker.0[..limit] {
                            observed.entry(h.id).or_default()[w] = Some(h.score);
                            let id = h.id as usize;
                            let j = input.assignments[id];
                            let c = meta[id].tag[w] as usize;
                            remaining_counts[j][w][c] -= 1;
                            remaining_totals[j][w][c] -= h.score as f64;
                        }
                    }
                    let mut hits: [Vec<Hit>; 7] = Default::default();
                    for (id, scores) in observed {
                        let r = id as usize;
                        let j = input.assignments[r];
                        let m = &meta[r];
                        let mut sum = [0.; 7];
                        for w in 0..P {
                            let c = m.tag[w] as usize;
                            let g = gs[j][w];
                            let l = ls[j][w][c];
                            let values = [
                                g,
                                g + norm[w] * gr[j][w] + 0.00001,
                                g + norm[w] * m.global[w] + 0.00001,
                                l,
                                l + norm[w] * lr[j][w][c] + 0.00001,
                                l + norm[w] * m.local[w] + 0.00001,
                                if remaining_counts[j][w][c] > 0 {
                                    (remaining_totals[j][w][c] / remaining_counts[j][w][c] as f64)
                                        as f32
                                } else {
                                    cutoff[w]
                                },
                            ];
                            for (total, value) in sum.iter_mut().zip(values) {
                                *total += scores[w].unwrap_or(value.min(cutoff[w]));
                            }
                        }
                        for (hs, score) in hits.iter_mut().zip(sum) {
                            insert(hs, Hit { id, score });
                        }
                    }
                    out.extend(hits.iter().map(|h| metrics(h, q, coverage)));
                }
                out
            })
            .collect();
        let cols: Vec<Vec<Quality>> = (0..LIMITS.len() * METHODS.len())
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect();
        if t.name == "contiguous" {
            baseline = cols.clone();
        }
        for (i, col) in cols.iter().enumerate() {
            let k = i / METHODS.len();
            let m = i % METHODS.len();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
            let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
            println!(
                "{}",
                json!({"layout":t.name,"method":METHODS[m],"limit":LIMITS[k],"workers":P,"probes":64,"queries":col.len(),"coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":diff(&cols[k*METHODS.len()]),"vs_contiguous_cutoff":diff(&baseline[k*METHODS.len()])})
            );
        }
    }
    Ok(())
}

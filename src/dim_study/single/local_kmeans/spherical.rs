//! Spherical local k-means for cosine-oriented assignments, with raw score centroids.
use super::*;

fn normalize(x: Part) -> Part {
    let n = dot(&x, &x).sqrt();
    if n > 0. {
        x.map(|v| v / n)
    } else {
        x
    }
}

pub(super) fn fit(rows: &[[f32; D]], w: usize, k: usize) -> (Vec<Part>, Vec<Part>, Vec<Part>) {
    let normalized: Vec<_> = rows
        .par_iter()
        .map(|r| {
            let mut x = [0.; D];
            x.as_chunks_mut::<W>().0[w] = normalize(r.as_chunks::<W>().0[w]);
            x
        })
        .collect();
    let mut unit: Vec<_> = normalized[..k]
        .iter()
        .map(|r| r.as_chunks::<W>().0[w])
        .collect();
    let norms = vec![1.; k];
    for i in 0..10 {
        let ids: Vec<_> = normalized
            .par_chunks(256)
            .flat_map_iter(|r| assign(r, w, &unit, &norms))
            .collect();
        let mut sums = vec![[0f64; W]; k];
        let mut counts = vec![0usize; k];
        for (r, c) in normalized.iter().zip(ids) {
            let c = c as usize;
            counts[c] += 1;
            for (a, &b) in sums[c].iter_mut().zip(&r.as_chunks::<W>().0[w]) {
                *a += b as f64;
            }
        }
        for c in 0..k {
            unit[c] = if counts[c] > 0 {
                normalize(sums[c].map(|x| (x / counts[c] as f64) as f32))
            } else {
                normalized[(c + i * k) % normalized.len()]
                    .as_chunks::<W>()
                    .0[w]
            };
        }
    }
    let ids: Vec<_> = rows
        .par_chunks(256)
        .flat_map_iter(|r| assign(r, w, &unit, &norms))
        .collect();
    let mut raw = vec![[0f64; W]; k];
    let mut directions = vec![[0f64; W]; k];
    let mut counts = vec![0usize; k];
    for ((r, x), c) in rows.iter().zip(&normalized).zip(ids) {
        let c = c as usize;
        counts[c] += 1;
        for (a, &b) in raw[c].iter_mut().zip(&r.as_chunks::<W>().0[w]) {
            *a += b as f64;
        }
        for (a, &b) in directions[c].iter_mut().zip(&x.as_chunks::<W>().0[w]) {
            *a += b as f64;
        }
    }
    let means = |s: Vec<[f64; W]>| {
        s.into_iter()
            .zip(&counts)
            .map(|(r, &n)| {
                if n > 0 {
                    r.map(|x| (x / n as f64) as f32)
                } else {
                    [0.; W]
                }
            })
            .collect()
    };
    (unit, means(raw), means(directions))
}
const METHODS: [&str; 4] = [
    "cutoff",
    "spherical_raw_centroid",
    "spherical_norm_centroid",
    "spherical_midpoint",
];

#[allow(clippy::too_many_arguments)]
pub(super) fn report<T: ClusterId>(
    input: &Input,
    t: &Transform,
    states: &mut [State],
    centers: &[Vec<Part>],
    directions: &[Vec<Part>],
    tags: &[[T; P]],
    norms: &[[f32; P]],
    counts: &[Vec<usize>],
) -> Result<()> {
    let k = centers[0].len();
    let agreements: Vec<_> = counts.iter().map(|c| agreement(c, k)).collect();
    let rows: Vec<Vec<Quality>> = states
        .par_iter_mut()
        .zip(&input.queries)
        .map(|(s, q)| {
            for w in &mut s.workers {
                w.finish();
            }
            let parts = s.q.as_chunks::<W>().0;
            let cs: Vec<Vec<f32>> = centers
                .iter()
                .enumerate()
                .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
                .collect();
            let ds: Vec<Vec<f32>> = directions
                .iter()
                .enumerate()
                .map(|(w, c)| c.iter().map(|x| dot(&parts[w], x)).collect())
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
                let mut seen = BTreeMap::<i64, [Option<f32>; P]>::new();
                for (w, worker) in s.workers.iter().enumerate() {
                    for h in &worker.0[..limit] {
                        seen.entry(h.id).or_default()[w] = Some(h.score);
                    }
                }
                let mut hits: [Vec<Hit>; 3] = Default::default();
                for (id, scores) in seen {
                    let tag = tags[id as usize];
                    let mut sum = [0.; 3];
                    for w in 0..P {
                        let c = tag[w].index();
                        let raw = cs[w][c].min(cutoff[w]);
                        let norm = ds[w][c] * norms[id as usize][w];
                        let values = [raw, norm, (raw + cutoff[w]) / 2.];
                        for (a, v) in sum.iter_mut().zip(values) {
                            *a += scores[w].unwrap_or(v.min(cutoff[w]));
                        }
                    }
                    for (h, score) in hits.iter_mut().zip(sum) {
                        insert(h, Hit { id, score });
                    }
                }
                out.extend(hits.iter().map(|h| quality(h, q, coverage)));
            }
            out
        })
        .collect();
    let cols: Vec<Vec<Quality>> = (0..LIMITS.len() * METHODS.len())
        .map(|i| rows.iter().map(|r| r[i]).collect())
        .collect();
    for (i, col) in cols.iter().enumerate() {
        let l = i / METHODS.len();
        let m = i % METHODS.len();
        let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / col.len() as f64;
        let diff = |b: &[Quality]| json!({"overlap":paired(col,b,|r|r.overlap),"recall":paired(col,b,|r|r.recall)});
        println!(
            "{}",
            json!({"layout":t.name,"method":METHODS[m],"local_k":k,"limit":LIMITS[l],"probes":64,"workers":P,"queries":col.len(),
            "coverage":avg(|r|r.coverage),"overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"vs_cutoff":diff(&cols[l*METHODS.len()]),
            "nmi":agreements.iter().map(|x|x.0).collect::<Vec<_>>(),"ari":agreements.iter().map(|x|x.1).collect::<Vec<_>>()})
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cosine_assignments_ignore_document_magnitude() {
        let mut row = [[0.; D]; 2];
        row[0][0] = 1.;
        row[0][1] = 0.3;
        row[1][0] = 10.;
        row[1][1] = 3.;
        let mut c = [[0.; W]; 2];
        c[0][0] = 1.;
        c[1][1] = 1.;
        assert_eq!(assign(&row, 0, &c, &[1., 1.]), vec![0, 0]);
        assert!(
            (dot(
                &normalize(row[0].as_chunks::<W>().0[0]),
                &normalize(row[1].as_chunks::<W>().0[0])
            ) - 1.)
                .abs()
                < 1e-6
        );
    }
}

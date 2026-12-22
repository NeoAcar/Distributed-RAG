//! One-round Euclidean worker responses on a document-by-coordinate grid.
use super::*;
const LIMIT: usize = 150;
const GROUPS: [usize; 2] = [2, 4];

pub(crate) fn scan(data: &Path, input: &Input) -> Result<()> {
    let transform = rotation(data, input)?;
    let queries: Vec<_> = input
        .queries
        .iter()
        .map(|q| transform.apply(&q.vector))
        .collect();
    let mut replies: Vec<[[Local; P]; GROUPS.len()]> =
        (0..queries.len()).map(|_| Default::default()).collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!("Grid block {}", start / crate::full::BLOCK + 1);
        }
        let matrix: Vec<_> = rows.par_chunks(D).map(|r| transform.apply(r)).collect();
        let norms: Vec<[f32; P]> = matrix
            .par_iter()
            .map(|r| {
                std::array::from_fn(|w| {
                    let x = &r.as_chunks::<W>().0[w];
                    dot(x, x)
                })
            })
            .collect();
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
        replies.par_iter_mut().enumerate().for_each(|(i, layouts)| {
            let q = queries[i].as_chunks::<W>().0;
            let qn: [f32; P] = std::array::from_fn(|w| dot(&q[w], &q[w]));
            for &j in &input.queries[i].lists {
                for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                    let dots: [_; P] = std::array::from_fn(|w| tile.scores(w * W, &q[w]));
                    for (lane, &r) in chunk.iter().enumerate() {
                        let id = start + r;
                        // Reuse the same 48-coordinate FP32 kernel across layouts.
                        // A worker sums adjacent blocks locally before selecting hits.
                        let parts: [f32; P] =
                            std::array::from_fn(|w| dots[w][lane] - 0.5 * (qn[w] + norms[r][w]));
                        for (layout, g) in layouts.iter_mut().zip(GROUPS) {
                            let offset = (id % g) * (P / g);
                            for (b, block) in parts.chunks_exact(g).enumerate() {
                                layout[offset + b].push_limit(
                                    Hit {
                                        id: id as i64,
                                        score: block.iter().sum(),
                                    },
                                    LIMIT,
                                );
                            }
                        }
                    }
                }
            }
        });
    })?;
    let mut out = BufWriter::new(io::stdout().lock());
    for layouts in &mut replies {
        for workers in layouts {
            for w in workers {
                w.finish_limit(LIMIT);
                ensure!(w.0.len() == LIMIT, "Short grid reply");
                for h in &w.0 {
                    out.write_all(&u32::try_from(h.id)?.to_le_bytes())?;
                    out.write_all(&h.score.to_le_bytes())?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

// For Y ~ Gamma(k, rate), E[Y | Y >= c] = k/rate * (1 + H(rate*c)).
// H(x) = (x^k/k!) / sum_{i=0}^{k-1} x^i/i! for integer k.
// Tabulate the smooth ratio only, independently of any queries or documents.
struct Tail {
    k: f64,
    table: Vec<f64>,
}
impl Tail {
    fn new(k: usize) -> Self {
        Self {
            k: k as f64,
            table: (0..=k * 4 * 128)
                .map(|i| Self::ratio(k, i as f64 / 128.))
                .collect(),
        }
    }
    fn ratio(k: usize, x: f64) -> f64 {
        let mut h = x;
        for j in 2..=k {
            h = x / j as f64 * h / (1. + h);
        }
        h
    }
    fn excess(&self, x: f64) -> f64 {
        let i = (x * 128.) as usize;
        if i >= self.table.len() - 1 {
            return Self::ratio(self.k as usize, x);
        }
        let h = self.table[i];
        h + (x * 128. - i as f64) * (self.table[i + 1] - h)
    }
    // Solve the censored likelihood equation in inverse mean u = rate/k.
    // For n observed blocks the root satisfies n = u*sum(observed)
    // + sum_miss H(k*u*cutoff). Only sent distances and cutoffs are used.
    fn inverse_mean(&self, n: f64, sum: f64, missing: &[f64]) -> f64 {
        let mut u = (n + missing.len() as f64) / (sum + missing.iter().sum::<f64>());
        for _ in 0..10 {
            let mut f = u * sum - n;
            let mut grad = sum;
            for &c in missing {
                let x = self.k * u * c;
                let h = self.excess(x);
                f += h;
                grad += h * (self.k * (1. + h) - x).max(0.) / u;
            }
            if f.abs() < 1e-8 {
                break;
            }
            u = (u - f / grad).max(0.5 * u);
        }
        u
    }
    fn estimate<const B: usize>(&self, s: &[Option<f32>; B], cut: &[f32; B], scaled: bool) -> f32 {
        let mut missing = [0.; B];
        let mut m = 0;
        let mut sum = 0.;
        let mut dist = 0.;
        for i in 0..B {
            let c = (-cut[i] as f64).max(1e-12);
            let scale = if scaled { c } else { 1. };
            if let Some(score) = s[i] {
                dist -= score as f64;
                sum -= score as f64 / scale;
            } else {
                missing[m] = c / scale;
                m += 1;
            }
        }
        if m > 0 {
            let u = self.inverse_mean((B - m) as f64, sum.max(1e-12), &missing[..m]);
            for i in 0..B {
                if s[i].is_none() {
                    let c = (-cut[i] as f64).max(1e-12);
                    let mean = if scaled { c / u } else { 1. / u };
                    dist += c.max(mean * (1. + self.excess(self.k * c / mean)));
                }
            }
        }
        -dist as f32
    }
}
const METHODS: [&str; 4] = ["cutoff", "distance_censored", "gamma", "gamma_relative"];
type Query = super::super::super::input::Query;
struct Row {
    quality: [Quality; METHODS.len()],
    pieces: [usize; P + 1],
    certified: bool,
    incomplete: usize,
    estimated: usize,
    ids: [[i64; K]; METHODS.len()],
}
fn rank_grid<const B: usize>(
    q: &Query,
    raw: &[u8],
    depth: usize,
    limit: usize,
    tail: &Tail,
) -> Row {
    let mut complete = Vec::new();
    let mut partial = Vec::new();
    let mut unseen = f32::NEG_INFINITY;
    assert!(limit <= depth);
    let mut pieces = [0; P + 1];
    let top = &q.exact[..K];
    assert_eq!(raw.len(), depth * P * 8);
    for (g, group) in raw.chunks_exact(depth * B * 8).enumerate() {
        let mut docs = BTreeMap::<i64, [Option<f32>; B]>::new();
        let mut cut = [0.; B];
        for (w, worker) in group.chunks_exact(depth * 8).enumerate() {
            for pair in worker.as_chunks::<8>().0.iter().take(limit) {
                let id = u32::from_le_bytes(pair[..4].try_into().unwrap()) as i64;
                let s = f32::from_le_bytes(pair[4..].try_into().unwrap());
                assert_eq!(id as usize % (P / B), g);
                assert!(s <= cut[w] && s.is_finite());
                assert!(docs.entry(id).or_insert([None; B])[w].replace(s).is_none());
                cut[w] = s;
            }
        }
        // A document with no returned scores can attain at most this group's cutoff sum.
        unseen = unseen.max(cut.iter().sum());
        for (id, s) in docs {
            let n = s.iter().flatten().count();
            if top.contains(&id) {
                pieces[n] += 1;
            }
            let upper: f32 = (0..B).map(|i| s[i].unwrap_or(cut[i])).sum();
            if n == B {
                insert(&mut complete, Hit { id, score: upper });
            } else {
                partial.push((id, s, cut, upper));
            }
        }
    }
    // A strict inequality handles score ties without assumptions on unseen IDs.
    // Every estimator is bounded above by the same sum of local cutoffs.
    let floor = complete.get(K - 1).map_or(f32::NEG_INFINITY, |h| h.score);
    let incomplete = partial.len();
    let mut estimated = 0;
    let mut lists: [Vec<Hit>; METHODS.len()] = std::array::from_fn(|_| complete.clone());
    for (id, s, cut, upper) in partial {
        if upper < floor {
            continue;
        }
        estimated += 1;
        let scale = cut.map(|s| (s as f64).abs().max(1e-8) * (2. / (D / B) as f64).sqrt());
        let predicted = local_kmeans::common_estimates(&s, &cut, &scale);
        let scores = [
            upper,
            (0..B).map(|i| s[i].unwrap_or(predicted[i] as f32)).sum(),
            tail.estimate(&s, &cut, false),
            tail.estimate(&s, &cut, true),
        ];
        for (list, score) in lists.iter_mut().zip(scores) {
            insert(
                list,
                Hit {
                    id,
                    score: score.min(upper),
                },
            );
        }
    }
    let covered = pieces.iter().sum::<usize>();
    pieces[0] = K - covered;
    Row {
        pieces,
        certified: estimated == 0 && floor > unseen,
        incomplete,
        estimated,
        ids: std::array::from_fn(|m| std::array::from_fn(|j| lists[m][j].id)),
        quality: lists.map(|list| Quality {
            coverage: covered as f64 / K as f64,
            overlap: list.iter().filter(|h| top.contains(&h.id)).count() as f64 / K as f64,
            recall: list.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                / q.relevant.len() as f64,
            ..Default::default()
        }),
    }
}
// Offline reference for validation only. Ranking receives no IVF worker hits.
fn ivf_reference(n: usize) -> Result<Vec<[i64; K]>> {
    use std::io::Read;
    let mut raw = io::BufReader::new(fs::File::open("artifacts/replies-baselines.bin")?);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut top = Vec::new();
        for placement in 0..3 {
            for _ in 0..P {
                let mut len = [0];
                raw.read_exact(&mut len)?;
                for _ in 0..len[0] {
                    let mut pair = [0; 8];
                    raw.read_exact(&mut pair)?;
                    if placement == 1 {
                        insert(
                            &mut top,
                            Hit {
                                id: u32::from_le_bytes(pair[..4].try_into()?) as i64,
                                score: f32::from_le_bytes(pair[4..].try_into()?),
                            },
                        );
                    }
                }
            }
        }
        ensure!(top.len() == K, "Short reference");
        out.push(std::array::from_fn(|i| top[i].id));
    }
    ensure!(raw.read(&mut [0])? == 0, "Extra baseline data");
    Ok(out)
}
fn evaluate<const B: usize>(
    input: &Input,
    raw: &[u8],
    idx: usize,
    limits: &[usize],
    ivf: &[[i64; K]],
) -> Result<()> {
    let depth = if B == P { DEPTH } else { LIMIT };
    let size = depth * P * 8;
    let stride = if B == P { size } else { size * GROUPS.len() };
    let n = input.queries.len();
    ensure!(raw.len() == n * stride, "Incorrect grid replay length");
    let tail = Tail::new(D / B / 2);
    for &limit in limits {
        let rows: Vec<_> = input
            .queries
            .par_iter()
            .zip(raw.par_chunks_exact(stride))
            .map(|(q, r)| rank_grid::<B>(q, &r[idx * size..(idx + 1) * size], depth, limit, &tail))
            .collect();
        let pieces: Vec<usize> = (0..=B)
            .map(|j| rows.iter().map(|r| r.pieces[j]).sum())
            .collect();
        let certified = rows.iter().filter(|r| r.certified).count();
        let incomplete = rows.iter().map(|r| r.incomplete).sum::<usize>();
        let estimated = rows.iter().map(|r| r.estimated).sum::<usize>();
        let base: Vec<_> = rows.iter().map(|r| r.quality[1]).collect();
        for (m, method) in METHODS.iter().enumerate() {
            let mut same_set = 0;
            let mut shared = 0;
            let mut cert_mismatch = 0;
            for (r, reference) in rows.iter().zip(ivf) {
                let common = r.ids[m].iter().filter(|id| reference.contains(id)).count();
                shared += common;
                same_set += usize::from(common == K);
                cert_mismatch += usize::from(r.certified && common < K);
            }
            let col: Vec<_> = rows.iter().map(|r| r.quality[m]).collect();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / n as f64;
            println!(
                "{}",
                json!({
                    "method":method,"groups":P/B,"parts":B,"width":D/B,"workers":P,"limit":limit,
                    "queries":n,"global_k":input.counts.len(),"probes":input.queries[0].lists.len(),
                    "bytes":P*(52+D/B*4+4*input.queries[0].lists.len()+limit*8),
                    "top10_by_observed_parts":pieces,
                    "certified":certified,"certified_ivf_disagreements":cert_mismatch,
                    "ivf_same_set":same_set,"ivf_shared":shared,
                    "incomplete":incomplete,"estimated":estimated,
                    "coverage":avg(|q|q.coverage),"overlap":avg(|q|q.overlap),"recall":avg(|q|q.recall),
                    "vs_distance":{"overlap":paired(&col,&base,|q|q.overlap),"recall":paired(&col,&base,|q|q.recall)}
                })
            );
        }
    }
    Ok(())
}
pub(crate) fn study(input: &Input) -> Result<()> {
    let ivf = ivf_reference(input.queries.len())?;
    let mut hash = Sha256::new();
    for &id in ivf.iter().flatten() {
        hash.update(id.to_le_bytes());
    }
    eprintln!("IVF reference {:x}", hash.finalize());
    evaluate::<8>(
        input,
        &fs::read("artifacts/replies-rotation.bin")?,
        0,
        &[10, 50, 100, 150],
        &ivf,
    )?;
    let grid = fs::read("artifacts/replies-grid.bin")?;
    evaluate::<4>(input, &grid, 0, &[10, 50, 100, 126, 150], &ivf)?;
    evaluate::<2>(input, &grid, 1, &[10, 20, 30, 50, 78, 100, 150], &ivf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_tail_recovers_exponential_and_respects_cutoff() {
        let tail = Tail::new(1);
        // Exponential memorylessness. One observed distance of 2 and one
        // censored at 3 give a fitted mean of 5 and missing mean of 8.
        assert!((tail.estimate(&[Some(-2.), None], &[-3., -3.], false) + 10.).abs() < 1e-5);
        for k in [24, 48, 96] {
            let tail = Tail::new(k);
            for scaled in [true, false] {
                let s = tail.estimate(&[Some(-0.01), None], &[-0.03, -0.08], scaled);
                assert!(s.is_finite() && s <= -0.09);
            }
        }
    }

    #[test]
    fn strict_certificate_skips_dominated_candidates_and_rejects_ties() {
        let q = Query {
            exact: (0..K as i64).collect(),
            relevant: vec![0],
            vector: vec![],
            lists: vec![],
        };
        let tail = Tail::new(96);
        for last in [-0.3f32, -0.02] {
            let mut raw = vec![];
            for w in 0..P {
                for (j, score) in [-0.01, -0.015, -0.02, last].into_iter().enumerate() {
                    let id = w / 2 + 4 * (j + if j == 3 { w % 2 } else { 0 });
                    raw.extend_from_slice(&(id as u32).to_le_bytes());
                    raw.extend_from_slice(&score.to_le_bytes());
                }
            }
            let row = rank_grid::<2>(&q, &raw, 4, 4, &tail);
            assert_eq!(row.certified, last < -0.02);
            assert_eq!(row.incomplete, 8);
            assert_eq!(row.estimated, if row.certified { 0 } else { 8 });
            for ids in row.ids {
                assert_eq!(ids, std::array::from_fn(|i| i as i64));
            }
        }
    }
}

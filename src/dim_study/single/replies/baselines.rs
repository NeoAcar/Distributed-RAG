//! Full-vector worker replies for a matched lossless coding comparison.
use super::*;
use crate::full::{self, N};

const SHARD: usize = N.div_ceil(P);
const METHODS: [&str; 3] = ["doc_split", "ivf_lpt", "ivf_striped"];
type TopLists = [[Vec<Hit>; P]; METHODS.len()];

fn threshold(hits: &[Hit]) -> f32 {
    // Conservative FP32 margin between GEMM and index::dot for unit vectors.
    hits.get(K - 1)
        .map_or(f32::NEG_INFINITY, |h| h.score - 0.0001)
}

pub(crate) fn scan(data: &Path, input: &Input) -> Result<()> {
    let mut top: Vec<TopLists> = input.queries.iter().map(|_| Default::default()).collect();
    let vectors: Vec<_> = input
        .queries
        .iter()
        .flat_map(|q| q.vector.iter().copied())
        .collect();
    let masks: Vec<Vec<bool>> = input
        .queries
        .iter()
        .map(|q| {
            let mut selected = vec![false; input.counts.len()];
            for &j in &q.lists {
                selected[j] = true;
            }
            selected
        })
        .collect();
    let mut offsets = vec![0; input.counts.len()];
    const BATCH: usize = 64;
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(full::BLOCK * 10) {
            eprintln!("Full-score block {}", start / full::BLOCK + 1);
        }
        let stripes: Vec<_> = labels
            .iter()
            .map(|&j| {
                let worker = offsets[j] % P;
                offsets[j] += 1;
                worker
            })
            .collect();
        top.par_chunks_mut(BATCH)
            .enumerate()
            .for_each(|(batch, queries)| {
                let first = batch * BATCH;
                let scores = full::scores(&vectors[first * D..(first + queries.len()) * D], rows);
                for (i, (lists, row)) in queries
                    .iter_mut()
                    .zip(scores.chunks_exact(labels.len()))
                    .enumerate()
                {
                    let selected = &masks[first + i];
                    let q = &input.queries[first + i].vector;
                    for (r, &approx) in row.iter().enumerate() {
                        let id = start + r;
                        let shard = id / SHARD;
                        let j = labels[r];
                        let owner = input.owners[j];
                        let stripe = stripes[r];
                        if approx < threshold(&lists[0][shard])
                            && (!selected[j]
                                || (approx < threshold(&lists[1][owner])
                                    && approx < threshold(&lists[2][stripe])))
                        {
                            continue;
                        }
                        let h = Hit {
                            id: id as i64,
                            score: dot(q, &rows.as_chunks::<D>().0[r]),
                        };
                        insert(&mut lists[0][shard], h);
                        if selected[j] {
                            insert(&mut lists[1][owner], h);
                            insert(&mut lists[2][stripe], h);
                        }
                    }
                }
            });
    })?;
    ensure!(offsets == input.counts, "List counts disagree");
    let mut out = BufWriter::new(io::stdout().lock());
    for query in top {
        for workers in query {
            for hits in workers {
                ensure!(hits.is_empty() || hits.len() == K, "Incomplete top ten");
                out.write_all(&[hits.len() as u8])?;
                for hit in hits {
                    out.write_all(&u32::try_from(hit.id)?.to_le_bytes())?;
                    out.write_all(&hit.score.to_le_bytes())?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[derive(Default)]
struct Baseline {
    traffic: Traffic,
    active: usize,
    lists: usize,
    overlap: f64,
    recall: f64,
    digest: Sha256,
}

pub(crate) fn study(data: &Path, input: &Input) -> Result<()> {
    use std::io::Read;
    let dir = Directory::new(input);
    let mut raw = io::BufReader::new(fs::File::open("artifacts/replies-baselines.bin")?);
    let mut stats: [Baseline; METHODS.len()] = Default::default();
    for q in &input.queries {
        let mut ivf = vec![];
        for (m, result) in stats.iter_mut().enumerate() {
            let mut merged = vec![];
            for w in 0..P {
                let mut len = [0];
                raw.read_exact(&mut len)?;
                let owned;
                let (selected, placement): (&[usize], _) = match m {
                    0 => (
                        &[],
                        Placement::Shard {
                            start: w * SHARD,
                            len: SHARD.min(N - w * SHARD),
                        },
                    ),
                    1 => {
                        owned = q
                            .lists
                            .iter()
                            .copied()
                            .filter(|&j| input.owners[j] == w)
                            .collect::<Vec<_>>();
                        if owned.is_empty() {
                            ensure!(len[0] == 0, "Inactive owner returned candidates");
                            continue;
                        }
                        (&owned, Placement::Lists)
                    }
                    _ => (&q.lists, Placement::Stripe(w)),
                };
                ensure!(len[0] as usize == K, "Missing baseline top ten");
                let route = Route::for_worker(input, &dir, selected, placement);
                let mut pairs = [[0; 8]; K];
                for pair in &mut pairs {
                    raw.read_exact(pair)?;
                }
                let hits = pairs.map(|pair| Hit {
                    id: u32::from_le_bytes(pair[..4].try_into().unwrap()) as i64,
                    score: f32::from_le_bytes(pair[4..].try_into().unwrap()),
                });
                let packet = route.pack(&hits, 256, true);
                let decoded = route.unpack(&packet, true);
                ensure!(decoded.len() == K, "Truncated top ten");
                for (h, original) in decoded.into_iter().zip(hits) {
                    ensure!(
                        h.id == original.id && h.score.to_bits() == original.score.to_bits(),
                        "Inexact baseline packet"
                    );
                    insert(&mut merged, h);
                }
                result.traffic.add(&route, &packet, K, true);
                result.active += 1;
                result.lists += selected.len();
            }
            ensure!(merged.len() == K, "Incomplete merged reply");
            for h in &merged {
                result.digest.update(h.id.to_le_bytes());
            }
            result.overlap += merged
                .iter()
                .filter(|h| q.exact[..K].contains(&h.id))
                .count() as f64
                / K as f64;
            result.recall += merged.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                / q.relevant.len() as f64;
            if m == 1 {
                ivf = merged;
            } else if m == 2 {
                ensure!(merged == ivf, "IVF placements disagree");
            }
        }
    }
    ensure!(raw.read(&mut [0])? == 0, "Extra baseline data");
    drop(dir);
    let n = input.queries.len();
    let mut caps = [0; METHODS.len()];
    let mut return_cap = 0;
    for (m, s) in stats.into_iter().enumerate() {
        let hits = s.active * K;
        let fixed = s.active * (52 + D * 4);
        let raw = fixed + 4 * s.lists + hits * 8;
        let packed = fixed + s.traffic.route_bytes + s.traffic.reply_bytes;
        caps[m] = packed / (n * P) * P;
        if m == 1 {
            // The same response budget, with the dimension workers' own query and route cost.
            let route = (input.queries[0].lists.len() * width(input.counts.len())).div_ceil(8);
            return_cap = P * (52 + W * 4 + route + s.traffic.reply_bytes / (n * P));
        }
        println!(
            "{}",
            json!({
                "case":"baseline","method":METHODS[m],"queries":n,"workers":P,"global_k":input.counts.len(),
                "probes":if m==0 {0}else{input.queries[0].lists.len()},
                "mean_fanout":s.active as f64/n as f64,"mean_hits":K,"verified_hits":hits,
                "id_bits_per_hit":s.traffic.id_bits as f64/hits as f64,
                "score_bits_per_hit":s.traffic.score_bits as f64/hits as f64,
                "payload_per_worker":s.traffic.reply_bytes as f64/s.active as f64,
                "route_bytes":s.traffic.route_bytes as f64/n as f64,
                "raw_bytes":raw as f64/n as f64,"mean_bytes":packed as f64/n as f64,
                "overlap":s.overlap/n as f64,"recall":s.recall/n as f64,
                "ordered_id_sha256":format!("{:x}",s.digest.finalize()),
            })
        );
    }
    replay(
        data,
        input,
        [
            CASES[0],
            CASES[1],
            CASES[2],
            CASES[3],
            ("match_doc", caps[0], DEPTH, true),
            ("match_ivf", caps[1], DEPTH, true),
            ("match_striped", caps[2], DEPTH, true),
            ("match_ivf_reply", return_cap, DEPTH, true),
            CASES[9],
        ],
    )
}

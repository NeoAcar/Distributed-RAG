//! Vary IVF breadth, scan depth and per-worker response size independently.
use super::*;
use crate::index::{dot, Router};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

const P: usize = 8;
const FULL: [usize; 4] = [4, 16, 64, 128];
// Indices into FULL: spend the first scope's row budget over the second scope.
const PART: [(usize, usize); 2] = [(1, 2), (2, 3)];
const CASES: usize = FULL.len() + PART.len();
struct Route {
    list: usize,
    band: usize,
    quotas: [usize; PART.len()],
}

fn quota(before: usize, size: usize, budget: usize, total: usize) -> usize {
    (before + size) * budget / total - before * budget / total
}

fn routes(ids: &[usize], counts: &[usize]) -> (Vec<Route>, [usize; 4]) {
    let sizes = FULL.map(|p| ids[..p].iter().map(|&j| counts[j]).sum());
    let mut before = 0;
    let mut routes = Vec::new();
    for (rank, &list) in ids.iter().enumerate() {
        let band = FULL.partition_point(|&p| p <= rank);
        let quotas = PART.map(|(a, b)| {
            if band <= b {
                quota(before, counts[list], sizes[a], sizes[b])
            } else {
                0
            }
        });
        routes.push(Route { list, band, quotas });
        before += counts[list];
    }
    routes.sort_unstable_by_key(|r| r.list);
    (routes, sizes)
}

// All workers use the same shuffled prefix within each list.
fn ranks(input: &Input) -> Vec<u32> {
    let mut rng = StdRng::seed_from_u64(411);
    let mut lists: Vec<_> = input
        .counts
        .iter()
        .map(|&n| {
            let mut v: Vec<_> = (0..n as u32).collect();
            v.shuffle(&mut rng);
            v
        })
        .collect();
    input
        .assignments
        .iter()
        .map(|&j| lists[j].pop().unwrap())
        .collect()
}

type Workers = [Local; P];
struct State {
    vector: [f32; D],
    bands: [Workers; CASES],
}

fn evaluate(state: &mut State, q: &super::super::input::Query, limits: &[usize]) -> Vec<Quality> {
    let mut prefix: Workers = Default::default();
    let mut out = Vec::new();
    for (i, band) in state.bands.iter_mut().enumerate() {
        let workers = if i < FULL.len() {
            for (dst, src) in prefix.iter_mut().zip(band) {
                dst.0.append(&mut src.0);
                dst.finish();
            }
            &prefix
        } else {
            for w in band.iter_mut() {
                w.finish();
            }
            &*band
        };
        assert!(workers.iter().all(|w| w.0.len() == MAX));
        for &limit in limits {
            let (hits, union) = merge(workers, limit);
            let top = &q.exact[..K];
            out.push(Quality {
                coverage: top.iter().filter(|id| union.contains_key(id)).count() as f64 / K as f64,
                overlap: hits.iter().filter(|h| top.contains(&h.id)).count() as f64 / K as f64,
                recall: hits.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                    / q.relevant.len() as f64,
                unique: union.len() as f64,
                ..Default::default()
            });
        }
    }
    out
}

pub(crate) fn run(data: &Path, input: &Input, path: &Path) -> Result<()> {
    run_mode(data, input, path, false, false)
}

pub(crate) fn run_mode(
    data: &Path,
    input: &Input,
    path: &Path,
    spherical: bool,
    euclidean: bool,
) -> Result<()> {
    let router = Router::load(path)?;
    let ranks = ranks(input);
    let plans: Vec<_> = input
        .queries
        .iter()
        .map(|q| {
            let mut nearest: Vec<_> = q
                .lists
                .iter()
                .map(|&j| {
                    let c = &router.centers[j * D..(j + 1) * D];
                    (
                        if spherical {
                            -dot(c, &q.vector)
                        } else {
                            dot(c, c) - 2. * dot(c, &q.vector)
                        },
                        j,
                    )
                })
                .collect();
            nearest.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let ids: Vec<_> = nearest.into_iter().map(|(_, j)| j).collect();
            routes(&ids, &input.counts)
        })
        .collect();
    let n = plans.len() as f64;
    let mut limits = LIMITS.to_vec();
    limits.extend([124, 130]);
    let mut base = Vec::new();
    for t in balance::layouts(data, input, P)?
        .into_iter()
        .filter(|t| matches!(t.name, "contiguous" | "rotation"))
    {
        let mut states: Vec<_> = input
            .queries
            .iter()
            .map(|q| State {
                vector: t.apply(&q.vector),
                bands: Default::default(),
            })
            .collect();
        input.visit(data, |start, rows, labels| {
            if start.is_multiple_of(crate::full::BLOCK * 10) {
                eprintln!("{} block {}", t.name, start / crate::full::BLOCK + 1);
            }
            let mut lists = vec![vec![]; input.counts.len()];
            for (r, &j) in labels.iter().enumerate() {
                lists[j].push(r);
            }
            let transformed: Vec<_>;
            let matrix = if t.name == "contiguous" {
                rows.as_chunks::<D>().0
            } else {
                transformed = rows.par_chunks(D).map(|r| t.apply(r)).collect();
                &transformed
            };
            let norms: Vec<[f32; P]> = if euclidean {
                matrix
                    .par_iter()
                    .map(|r| {
                        std::array::from_fn(|w| {
                            let v = &r.as_chunks::<{ D / P }>().0[w];
                            dot(v, v)
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let tiles: Vec<Vec<_>> = lists
                .iter()
                .map(|ids| {
                    ids.chunks(TILE)
                        .map(|chunk| Tile::new(matrix, chunk))
                        .collect()
                })
                .collect();
            states
                .par_iter_mut()
                .zip(&plans)
                .for_each(|(s, (plan, _))| {
                    let qnorm: [f32; P] = if euclidean {
                        std::array::from_fn(|w| {
                            let v = &s.vector.as_chunks::<{ D / P }>().0[w];
                            dot(v, v)
                        })
                    } else {
                        [0.; P]
                    };
                    let (full, partial) = s.bands.split_at_mut(FULL.len());
                    for route in plan {
                        let j = route.list;
                        for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                            for (w, v) in s.vector.as_chunks::<{ D / P }>().0.iter().enumerate() {
                                let scores = tile.scores(w * (D / P), v);
                                let all = &mut full[route.band][w];
                                for (&r, mut score) in chunk.iter().zip(scores) {
                                    if euclidean {
                                        score -= 0.5 * (qnorm[w] + norms[r][w]);
                                    }
                                    let id = start + r;
                                    let hit = Hit {
                                        id: id as i64,
                                        score,
                                    };
                                    all.push(hit);
                                    for (k, &quota) in route.quotas.iter().enumerate() {
                                        if (ranks[id] as usize) < quota {
                                            partial[k][w].push(hit);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
        })?;
        let rows: Vec<_> = states
            .par_iter_mut()
            .zip(&input.queries)
            .map(|(s, q)| evaluate(s, q, &limits))
            .collect();
        let cols: Vec<Vec<_>> = (0..CASES * limits.len())
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect();
        if t.name == "contiguous" {
            base = cols.clone();
        }
        for (i, col) in cols.iter().enumerate() {
            let case = i / limits.len();
            let limit = limits[i % limits.len()];
            let (a, b) = if case < FULL.len() {
                (case, case)
            } else {
                PART[case - FULL.len()]
            };
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / n;
            let vs = |other: &[Quality]| json!({"overlap":paired(col,other,|r|r.overlap),"recall":paired(col,other,|r|r.recall),"coverage":paired(col,other,|r|r.coverage)});
            println!(
                "{}",
                json!({"layout":t.name,"scoring":if euclidean{"euclidean"}else{"dot"},"queries":plans.len(),"workers":P,"limit":limit,"probes":FULL[b],"budget_probes":FULL[a],
            "id_bytes":crate::wire::ID_BYTES,"rows_per_query":plans.iter().map(|(_,sizes)|sizes[a]).sum::<usize>() as f64/n,
            "overlap":avg(|r|r.overlap),"recall":avg(|r|r.recall),"coverage":avg(|r|r.coverage),"unique":avg(|r|r.unique),
            "modeled_bytes":D*4+P*(52+4*FULL[b]+crate::wire::HIT_BYTES*limit),"fixed_route_bytes":D*4+P*(52+4*128+crate::wire::HIT_BYTES*limit),
            "vs_contiguous":vs(&base[i]),"vs_full_budget":vs(&cols[a*limits.len()+i%limits.len()]),
            "vs_full64":vs(&cols[2*limits.len()+i%limits.len()])})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uneven_lists_preserve_exact_scan_budget_in_distance_order() {
        let counts: Vec<_> = (0..128).map(|j| 101 + j * 3).collect();
        let ids: Vec<_> = (0..128).rev().collect();
        let (plan, sizes) = routes(&ids, &counts);
        for (k, (a, b)) in PART.into_iter().enumerate() {
            let expected: usize = counts[128 - FULL[a]..].iter().sum();
            assert_eq!(sizes[a], expected);
            assert_eq!(plan.iter().map(|r| r.quotas[k]).sum::<usize>(), expected);
            for r in &plan {
                assert_eq!(r.quotas[k] > 0, r.list >= 128 - FULL[b]);
                assert!(r.quotas[k] <= counts[r.list]);
            }
        }
    }

    #[test]
    fn full_scans_accumulate_bands_but_samples_are_independent() {
        let mut s = State {
            vector: [0.; D],
            bands: Default::default(),
        };
        for (i, workers) in s.bands.iter_mut().enumerate() {
            for worker in workers {
                for j in 0..MAX {
                    worker.push(Hit {
                        id: (i * MAX + j) as i64,
                        score: ((CASES - i) * MAX - j) as f32,
                    });
                }
            }
        }
        let q = super::super::super::input::Query {
            vector: vec![],
            lists: vec![],
            exact: (0..K as i64).collect(),
            relevant: vec![(FULL.len() * MAX) as i64],
        };
        let rows = evaluate(&mut s, &q, &[10, 100]);
        for (case, results) in rows.chunks(2).enumerate() {
            for r in results {
                assert_eq!(r.overlap, if case < FULL.len() { 1. } else { 0. });
                assert_eq!(r.recall, if case == FULL.len() { 1. } else { 0. });
            }
        }
    }
}

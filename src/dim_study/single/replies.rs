//! Offline replay of exact worker prefixes for one-round encoding experiments.
pub(crate) mod baselines;
pub(crate) mod geometry;
pub(crate) mod projection;
use super::*;
use crate::index::dot;
use std::io::{self, BufWriter, Write};

const P: usize = 8;
const W: usize = D / P;
const DEPTH: usize = 512;

fn rotation(data: &Path, input: &Input) -> Result<Transform> {
    balance::layouts(data, input, P)?
        .into_iter()
        .find(|t| t.name == "rotation")
        .ok_or_else(|| anyhow::anyhow!("Missing rotation"))
}

pub(crate) fn scan(data: &Path, input: &Input) -> Result<()> {
    let transform = rotation(data, input)?;
    let queries: Vec<_> = input
        .queries
        .iter()
        .map(|q| transform.apply(&q.vector))
        .collect();
    let mut replies: Vec<[Local; P]> = (0..queries.len()).map(|_| Default::default()).collect();
    input.visit(data, |start, rows, labels| {
        if start.is_multiple_of(crate::full::BLOCK * 10) {
            eprintln!("Euclidean reply block {}", start / crate::full::BLOCK + 1);
        }
        let matrix: Vec<_> = rows.par_chunks(D).map(|r| transform.apply(r)).collect();
        let norms: Vec<[f32; P]> = matrix
            .par_iter()
            .map(|r| {
                std::array::from_fn(|w| {
                    let v = &r.as_chunks::<W>().0[w];
                    dot(v, v)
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
        replies.par_iter_mut().enumerate().for_each(|(i, workers)| {
            let parts = queries[i].as_chunks::<W>().0;
            for (w, worker) in workers.iter_mut().enumerate() {
                let q = &parts[w];
                let qnorm = dot(q, q);
                for &j in &input.queries[i].lists {
                    for (chunk, tile) in lists[j].chunks(TILE).zip(&tiles[j]) {
                        for (&r, score) in chunk.iter().zip(tile.scores(w * W, q)) {
                            worker.push_limit(
                                Hit {
                                    id: (start + r) as i64,
                                    score: score - 0.5 * (qnorm + norms[r][w]),
                                },
                                DEPTH,
                            );
                        }
                    }
                }
            }
        });
    })?;
    let mut out = BufWriter::new(io::stdout().lock());
    for workers in &mut replies {
        for w in workers {
            w.finish_limit(DEPTH);
            ensure!(w.0.len() == DEPTH, "Short worker prefix");
            for h in &w.0 {
                out.write_all(&u32::try_from(h.id)?.to_le_bytes())?;
                out.write_all(&h.score.to_le_bytes())?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

// The selected lists define a query-specific, dense address space. Workers
// already know offsets from scanning. Only replay needs the inverse offsets.
struct Directory {
    ids: Vec<Vec<u32>>,
    offset: Vec<usize>,
}

impl Directory {
    fn new(input: &Input) -> Self {
        let mut ids: Vec<_> = input
            .counts
            .iter()
            .map(|&n| Vec::with_capacity(n))
            .collect();
        let mut offset = Vec::with_capacity(input.assignments.len());
        for (id, &j) in input.assignments.iter().enumerate() {
            offset.push(ids[j].len());
            ids[j].push(id as u32);
        }
        Self { ids, offset }
    }
}

#[derive(Default)]
struct Packet {
    bytes: Vec<u8>,
    bits: usize,
}
impl Packet {
    fn put(&mut self, value: u64, width: usize) {
        debug_assert!(value < (1u64 << width));
        for i in (0..width).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            self.bytes[self.bits / 8] |= (((value >> i) & 1) as u8) << (7 - self.bits % 8);
            self.bits += 1;
        }
    }
    fn read(&self, pos: &mut usize, width: usize) -> u64 {
        assert!(*pos + width <= self.bits);
        let mut value = 0;
        for _ in 0..width {
            value = (value << 1) | u64::from((self.bytes[*pos / 8] >> (7 - *pos % 8)) & 1);
            *pos += 1;
        }
        value
    }
}

// Monotone float keys preserve signed zero and all mantissa bits.
fn key(s: f32) -> u32 {
    let bits = s.to_bits();
    if s.is_sign_negative() {
        !bits
    } else {
        bits ^ (1 << 31)
    }
}
fn score(key: u32) -> f32 {
    f32::from_bits(if key >> 31 == 0 {
        !key
    } else {
        key ^ (1 << 31)
    })
}

#[derive(Clone, Copy)]
enum Placement {
    Lists,
    Stripe(usize),
    Shard { start: usize, len: usize },
}

struct Route<'a> {
    placement: Placement,
    lists: Vec<usize>,
    starts: Vec<usize>,
    id_bits: usize,
    directory: &'a Directory,
    assignments: &'a [usize],
    bytes: usize,
}
fn width(n: usize) -> usize {
    (usize::BITS - (n - 1).leading_zeros()) as usize
}

impl<'a> Route<'a> {
    fn new(input: &'a Input, directory: &'a Directory, selected: &[usize]) -> Self {
        Self::for_worker(input, directory, selected, Placement::Lists)
    }
    fn for_worker(
        input: &'a Input,
        directory: &'a Directory,
        selected: &[usize],
        placement: Placement,
    ) -> Self {
        let mut packet = Packet::default();
        let list_bits = width(input.counts.len());
        for &j in selected {
            packet.put(j as u64, list_bits);
        }
        let mut pos = 0;
        let lists: Vec<_> = (0..selected.len())
            .map(|_| packet.read(&mut pos, list_bits) as usize)
            .collect();
        assert_eq!(lists, selected);
        let mut starts = vec![0];
        for &j in &lists {
            let n = input.counts[j];
            let local = match placement {
                Placement::Stripe(w) => n / P + usize::from(w < n % P),
                Placement::Lists => n,
                Placement::Shard { .. } => unreachable!(),
            };
            starts.push(starts.last().unwrap() + local);
        }
        let id_bits = width(match placement {
            Placement::Shard { len, .. } => len,
            _ => *starts.last().unwrap(),
        });
        Self {
            placement,
            lists,
            starts,
            id_bits,
            directory,
            assignments: &input.assignments,
            bytes: packet.bytes.len(),
        }
    }
    fn address(&self, id: usize) -> usize {
        if let Placement::Shard { start, len } = self.placement {
            assert!((start..start + len).contains(&id));
            return id - start;
        }
        let list = self.assignments[id];
        let index = self.lists.binary_search(&list).expect("Unprobed list");
        let mut offset = self.directory.offset[id];
        if let Placement::Stripe(w) = self.placement {
            assert_eq!(offset % P, w);
            offset /= P;
        }
        self.starts[index] + offset
    }
    fn resolve(&self, address: usize) -> i64 {
        if let Placement::Shard { start, .. } = self.placement {
            return (start + address) as i64;
        }
        let i = self.starts.partition_point(|&start| start <= address) - 1;
        let mut offset = address - self.starts[i];
        if let Placement::Stripe(w) = self.placement {
            offset = offset * P + w;
        }
        self.directory.ids[self.lists[i]][offset] as i64
    }

    // Each gap has a self-delimiting order-12 Exp-Golomb code. The packet
    // includes a two-byte prefix count, plus padding up to the final byte.
    fn pack(&self, hits: &[Hit], budget: usize, relative: bool) -> Packet {
        let mut packet = Packet::default();
        packet.put(0, 16);
        let id_bits = if relative {
            self.id_bits
        } else {
            width(self.assignments.len())
        };
        let mut prev = 0;
        let mut count = 0u16;
        for h in hits {
            let current = key(h.score);
            let (value, bits) = if count == 0 {
                (u64::from(current), 32)
            } else {
                let code = u64::from(prev - current) + (1 << 12);
                (code, 2 * code.ilog2() as usize + 1 - 12)
            };
            if packet.bits + id_bits + bits > 8 * budget {
                break;
            }
            let id = h.id as usize;
            packet.put(if relative { self.address(id) } else { id } as u64, id_bits);
            packet.put(value, bits);
            count += 1;
            prev = current;
        }
        packet.bytes[..2].copy_from_slice(&count.to_be_bytes());
        packet
    }
    fn unpack(&self, packet: &Packet, relative: bool) -> Vec<Hit> {
        let mut pos = 0;
        let count = packet.read(&mut pos, 16);
        let mut prev = 0;
        let id_bits = if relative {
            self.id_bits
        } else {
            width(self.assignments.len())
        };
        let mut hits = Vec::with_capacity(count as usize);
        for i in 0..count {
            let address = packet.read(&mut pos, id_bits) as usize;
            let id = if relative {
                self.resolve(address)
            } else {
                address as i64
            };
            let current = if i == 0 {
                packet.read(&mut pos, 32) as u32
            } else {
                let mut exponent = 12;
                while packet.read(&mut pos, 1) == 0 {
                    exponent += 1;
                }
                let code = (1u64 << exponent) | packet.read(&mut pos, exponent);
                prev - (code - (1 << 12)) as u32
            };
            hits.push(Hit {
                id,
                score: score(current),
            });
            prev = current;
        }
        assert_eq!(pos, packet.bits);
        hits
    }
}

const METHODS: [&str; 4] = [
    "common_midpoint",
    "distance_midpoint",
    "distance_censored",
    "list_prior",
];
fn rank(
    workers: &[Vec<Hit>],
    q: &super::super::input::Query,
    sigma: &[f64; P],
    route: &Route,
    affinity: &[f32],
) -> [Quality; METHODS.len()] {
    let cutoff: [f32; P] = std::array::from_fn(|w| workers[w].last().unwrap().score);
    // For independent isotropic Gaussian differences, the coefficient of variation
    // of their sum over W coordinates is sqrt(2/W). Use the local cutoff
    // for the distance scale near the top-L boundary.
    let near = cutoff.map(|s| (s as f64).abs().max(1e-8) * (2. / W as f64).sqrt());
    let mut observed = BTreeMap::<i64, [Option<f32>; P]>::new();
    for (w, hits) in workers.iter().enumerate() {
        for h in hits {
            observed.entry(h.id).or_default()[w] = Some(h.score);
        }
    }
    let top = &q.exact[..K];
    let coverage = top.iter().filter(|id| observed.contains_key(id)).count() as f64 / K as f64;
    let mut lists: [Vec<Hit>; METHODS.len()] = Default::default();
    let best = route
        .lists
        .iter()
        .map(|&j| affinity[j])
        .fold(f32::NEG_INFINITY, f32::max);
    for (id, scores) in observed {
        let common = local_kmeans::common_estimates(&scores, &cutoff, sigma);
        let distance = local_kmeans::common_estimates(&scores, &cutoff, &near);
        let gap = (best - affinity[route.assignments[id as usize]]) / P as f32;
        let mut sums = [0f32; METHODS.len()];
        for w in 0..P {
            if let Some(value) = scores[w] {
                for s in &mut sums {
                    *s += value;
                }
            } else {
                let upper = cutoff[w] as f64;
                let midpoint = ((common[w] + upper) * 0.5) as f32;
                sums[0] += midpoint;
                sums[1] += ((distance[w] + upper) * 0.5) as f32;
                sums[2] += distance[w] as f32;
                sums[3] += midpoint - gap;
            }
        }
        for (list, score) in lists.iter_mut().zip(sums) {
            insert(list, Hit { id, score });
        }
    }
    lists.map(|list| Quality {
        coverage,
        overlap: list.iter().filter(|h| top.contains(&h.id)).count() as f64 / K as f64,
        recall: list.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
            / q.relevant.len() as f64,
        ..Default::default()
    })
}

const CASES: [(&str, usize, usize, bool); 10] = [
    ("fixed_10", 4640, 10, true),
    ("fixed_50", 7200, 50, true),
    ("fixed_100", 10400, 100, true),
    ("fixed_150", 13600, 150, true),
    ("route_10", 4640, DEPTH, true),
    ("route_50", 7200, DEPTH, true),
    ("route_100", 10400, DEPTH, true),
    ("route_lean", 12672, DEPTH, true),
    ("absolute_budget", 13600, DEPTH, false),
    ("route_budget", 13600, DEPTH, true),
];

#[derive(Default)]
struct Traffic {
    id_bits: usize,
    score_bits: usize,
    reply_bytes: usize,
    route_bytes: usize,
}
impl Traffic {
    fn add(&mut self, route: &Route, packet: &Packet, count: usize, relative: bool) {
        let width = if relative {
            route.id_bits
        } else {
            width(route.assignments.len())
        };
        self.id_bits += width * count;
        self.score_bits += packet.bits - 16 - width * count;
        self.reply_bytes += packet.bytes.len();
        self.route_bytes += route.bytes;
    }
}

struct Measurement {
    traffic: Traffic,
    quality: [Quality; METHODS.len()],
    bytes: usize,
    counts: [usize; P],
}

pub(crate) fn study(data: &Path, input: &Input) -> Result<()> {
    replay(data, input, CASES)
}

fn replay<const C: usize>(
    data: &Path,
    input: &Input,
    cases: [(&str, usize, usize, bool); C],
) -> Result<()> {
    use std::io::Read;
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    let stride = DEPTH * P * 8;
    ensure!(
        raw.len() == input.queries.len() * stride,
        "Wrong replay size"
    );
    let directory = Directory::new(input);
    let router = crate::index::Router::load(Path::new("artifacts/spherical-ivf"))?;
    let transform = rotation(data, input)?;
    let scales = local_kmeans::worker_scales(data, &transform)?;
    let rows: Vec<_> = raw
        .par_chunks_exact(stride)
        .zip(&input.queries)
        .map(|(bytes, q)| {
            let route = Route::new(input, &directory, &q.lists);
            let sigma = scales(&transform.apply(&q.vector));
            let mut affinity = vec![0.; input.counts.len()];
            for &j in &route.lists {
                affinity[j] = dot(&q.vector, &router.centers[j * D..(j + 1) * D]);
            }
            let workers: Vec<Vec<Hit>> = bytes
                .as_chunks::<{ DEPTH * 8 }>()
                .0
                .iter()
                .map(|chunk| {
                    chunk
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|pair| {
                            let id = u32::from_le_bytes(pair[..4].try_into().unwrap());
                            let score = f32::from_le_bytes(pair[4..].try_into().unwrap());
                            Hit {
                                id: id as i64,
                                score,
                            }
                        })
                        .collect()
                })
                .collect();
            let fixed = 52 + W * 4 + route.bytes;
            cases.map(|(_, budget, depth, relative)| {
                let mut traffic = Traffic::default();
                let mut total = fixed * P;
                let decoded: Vec<_> = workers
                    .iter()
                    .map(|hits| {
                        let packet = route.pack(&hits[..depth], budget / P - fixed, relative);
                        total += packet.bytes.len();
                        let prefix = route.unpack(&packet, relative);
                        traffic.add(&route, &packet, prefix.len(), relative);
                        if depth < DEPTH {
                            assert_eq!(prefix.len(), depth);
                        } else {
                            assert!(prefix.len() < DEPTH);
                        }
                        for (h, original) in prefix.iter().zip(hits) {
                            assert_eq!(h.id, original.id);
                            assert_eq!(h.score.to_bits(), original.score.to_bits());
                        }
                        prefix
                    })
                    .collect();
                assert!(total <= budget);
                Measurement {
                    traffic,
                    quality: rank(&decoded, q, &sigma, &route, &affinity),
                    bytes: total,
                    counts: std::array::from_fn(|w| decoded[w].len()),
                }
            })
        })
        .collect();
    let n = rows.len() as f64;
    for (i, (name, budget, _, _)) in cases.iter().enumerate() {
        let mut sizes: Vec<_> = rows.iter().map(|r| r[i].bytes).collect();
        sizes.sort_unstable();
        let mut counts: Vec<_> = rows.iter().flat_map(|r| r[i].counts).collect();
        counts.sort_unstable();
        let sum =
            |f: fn(&Traffic) -> usize| rows.iter().map(|r| f(&r[i].traffic)).sum::<usize>() as f64;
        let hits = counts.iter().sum::<usize>() as f64;
        let reference = match budget {
            4640 => 0,
            7200 => 1,
            10400 => 2,
            _ => 3,
        };
        let control: Vec<_> = rows.iter().map(|r| r[reference].quality[0]).collect();
        for (m, method) in METHODS.iter().enumerate() {
            let col: Vec<_> = rows.iter().map(|r| r[i].quality[m]).collect();
            let avg = |f: fn(&Quality) -> f64| col.iter().map(f).sum::<f64>() / n;
            println!(
                "{}",
                json!({
                    "id_bits_per_hit":sum(|t|t.id_bits)/hits,"score_bits_per_hit":sum(|t|t.score_bits)/hits,
                    "payload_per_worker":sum(|t|t.reply_bytes)/(P as f64*n),"route_bytes":sum(|t|t.route_bytes)/n,
                    "case":name,"method":method,"queries":rows.len(),"workers":P,
                    "global_k":input.counts.len(),"probes":input.queries[0].lists.len(),"layout":"rotation",
                    "budget":budget,"mean_bytes":sizes.iter().sum::<usize>() as f64/n,
                    "max_bytes":sizes.last(),"mean_hits":counts.iter().sum::<usize>() as f64/counts.len() as f64,
                    "min_hits":counts[0],"max_hits":counts.last(),"verified_hits":counts.iter().sum::<usize>(),
                    "coverage":avg(|q|q.coverage),"overlap":avg(|q|q.overlap),"recall":avg(|q|q.recall),
                    "vs_control":{"overlap":paired(&col,&control,|q|q.overlap),"recall":paired(&col,&control,|q|q.recall)}
                })
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stripe_and_shard_offsets_round_trip_across_uneven_lists() {
        let directory = Directory {
            ids: vec![(0..10).collect(), vec![10], (11..21).collect()],
            offset: (0..10).chain([0]).chain(0..10).collect(),
        };
        let assignments: Vec<_> = (0..21)
            .map(|i| match i {
                0..10 => 0,
                10 => 1,
                _ => 2,
            })
            .collect();
        let stripe = Route {
            placement: Placement::Stripe(1),
            lists: vec![0, 1, 2],
            starts: vec![0, 2, 2, 4],
            id_bits: width(4),
            directory: &directory,
            assignments: &assignments,
            bytes: 1,
        };
        for (position, id) in [1, 9, 12, 20].into_iter().enumerate() {
            assert_eq!(stripe.address(id), position);
            assert_eq!(stripe.resolve(position), id as i64);
        }
        let shard = Route {
            placement: Placement::Shard { start: 17, len: 4 },
            lists: vec![],
            starts: vec![0],
            bytes: 0,
            ..stripe
        };
        for id in 17..21 {
            assert_eq!(shard.address(id), id - 17);
            assert_eq!(shard.resolve(id - 17), id as i64);
        }
    }

    #[test]
    fn exact_prefix_survives_list_boundaries_ties_and_byte_caps() {
        let directory = Directory {
            ids: vec![vec![0, 3], vec![1], vec![2, 4, 5]],
            offset: vec![0, 0, 0, 1, 1, 2],
        };
        let route = Route {
            placement: Placement::Lists,
            lists: vec![0, 2],
            starts: vec![0, 2, 5],
            id_bits: width(5),
            directory: &directory,
            assignments: &[0, 1, 2, 0, 2, 2],
            bytes: 1,
        };
        let hits = [
            Hit { id: 3, score: 0.0 },
            Hit { id: 2, score: -0.0 },
            Hit {
                id: 0,
                score: -0.25,
            },
            Hit {
                id: 4,
                score: -0.25,
            },
            Hit {
                id: 5,
                score: -0.25000003,
            },
        ];
        assert_eq!(route.address(2), 2);
        assert_eq!(route.resolve(4), 5);
        for relative in [true, false] {
            let full = route.pack(&hits, 100, relative);
            for cap in 2..=full.bytes.len() {
                let packet = route.pack(&hits, cap, relative);
                assert!(packet.bytes.len() <= cap);
                let decoded = route.unpack(&packet, relative);
                assert_eq!(decoded.len() == hits.len(), cap == full.bytes.len());
                for (h, original) in decoded.iter().zip(hits) {
                    assert_eq!(h.id, original.id);
                    assert_eq!(h.score.to_bits(), original.score.to_bits());
                }
            }
        }
    }
}

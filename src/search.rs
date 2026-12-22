//! Persistent scatter/gather streams for a trusted private subnet.
//! The wire format is shared with the Python reference, including its 32-byte build digest.
use crate::{
    index::{insert, Hit, Router, Shard, K},
    wire,
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    path::Path,
    sync::Arc,
    time::Duration,
};

fn receive<const N: usize>(s: &mut TcpStream) -> Result<[u8; N]> {
    let mut b = [0; N];
    s.read_exact(&mut b)?;
    Ok(b)
}
fn handle(mut stream: TcpStream, r: &Router, shard: &Shard) -> Result<()> {
    stream.set_nodelay(true)?;
    loop {
        let mut digest = [0; 32];
        if stream.read(&mut digest[..1])? == 0 {
            return Ok(());
        }
        stream.read_exact(&mut digest[1..])?;
        ensure!(digest == r.digest, "Version mismatch");
        let requested = u32::from_be_bytes(receive(&mut stream)?);
        let k = (requested & !wire::COMPACT_FLAG) as usize;
        let n = u32::from_be_bytes(receive(&mut stream)?) as usize;
        ensure!(
            (1..=K).contains(&k) && n <= r.counts.len(),
            "Invalid request"
        );
        let mut payload = vec![0; 4 * (r.d + n)];
        stream.read_exact(&mut payload)?;
        let q: Vec<_> = payload[..4 * r.d]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        ensure!(q.iter().all(|x| x.is_finite()), "Nonfinite query");
        let mut lists: Vec<_> = payload[4 * r.d..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b) as usize)
            .collect();
        lists.sort_unstable();
        ensure!(lists.windows(2).all(|p| p[0] != p[1]), "Repeated list");
        let (mut hits, scanned) = shard.search(r, &q, &lists)?;
        hits.truncate(k);
        let compact = requested & wire::COMPACT_FLAG != 0 && hits.iter().all(|h| wire::fits(h.id));
        let id_bytes = if compact {
            wire::ID_BYTES
        } else {
            wire::LEGACY_ID_BYTES
        };
        let mut reply = Vec::with_capacity(12 + (id_bytes + 4) * hits.len());
        let count = hits.len() as u32 | if compact { wire::COMPACT_FLAG } else { 0 };
        reply.extend(count.to_be_bytes());
        reply.extend((scanned as u64).to_be_bytes());
        for h in &hits {
            wire::append_id(&mut reply, h.id, compact)?;
        }
        for h in &hits {
            reply.extend(h.score.to_le_bytes());
        }
        stream.write_all(&reply)?;
    }
}
pub fn serve(path: &Path, w: usize, addr: &str) -> Result<()> {
    let r = Arc::new(Router::load(path)?);
    let shard = Arc::new(Shard::load(path, &r, w)?);
    let listener = TcpListener::bind(addr)?;
    println!("READY {} {}", listener.local_addr()?.port(), r.sizes[w]);
    for stream in listener.incoming() {
        let client = stream?;
        let (router, worker) = (r.clone(), shard.clone());
        std::thread::spawn(move || {
            if let Err(e) = handle(client, &router, &worker) {
                eprintln!("{e}");
            }
        });
    }
    Ok(())
}

enum Node {
    Local(Shard),
    Remote(TcpStream),
}
impl Node {
    fn search(
        &mut self,
        r: &Router,
        q: &[f32],
        lists: &[usize],
        expected: usize,
    ) -> Result<(Vec<Hit>, usize)> {
        match self {
            Self::Local(s) => s.search(r, q, lists),
            Self::Remote(stream) => {
                let mut packet = Vec::with_capacity(40 + 4 * (q.len() + lists.len()));
                packet.extend(r.digest);
                packet.extend((K as u32 | wire::COMPACT_FLAG).to_be_bytes());
                packet.extend((lists.len() as u32).to_be_bytes());
                for x in q {
                    packet.extend(x.to_le_bytes());
                }
                for j in lists {
                    packet.extend((*j as u32).to_le_bytes());
                }
                stream.write_all(&packet)?;
                let header = receive::<12>(stream)?;
                let encoded = u32::from_be_bytes(header[..4].try_into()?);
                let compact = encoded & wire::COMPACT_FLAG != 0;
                let n = (encoded & !wire::COMPACT_FLAG) as usize;
                let id_bytes = if compact {
                    wire::ID_BYTES
                } else {
                    wire::LEGACY_ID_BYTES
                };
                let count = u64::from_be_bytes(header[4..].try_into()?) as usize;
                ensure!(count == expected && n == K.min(count), "Incomplete scan");
                let mut data = [0; (wire::LEGACY_ID_BYTES + 4) * K];
                stream.read_exact(&mut data[..n * (id_bytes + 4)])?;
                let mut hits = Vec::with_capacity(n);
                for i in 0..n {
                    let id = wire::decode_id(&data[id_bytes * i..id_bytes * (i + 1)], compact);
                    let a = id_bytes * n + 4 * i;
                    let score = f32::from_le_bytes(data[a..a + 4].try_into()?);
                    ensure!(score.is_finite(), "Nonfinite score");
                    hits.push(Hit { id, score });
                }
                Ok((hits, count))
            }
        }
    }
}
pub struct Coordinator {
    pub router: Router,
    nodes: Vec<Node>,
    pool: Option<rayon::ThreadPool>,
    failed: bool,
}
impl Coordinator {
    pub fn open(path: &Path, endpoints: &[String]) -> Result<Self> {
        let router = Router::load(path)?;
        let mut nodes = vec![];
        let mut pool = None;
        if endpoints.is_empty() {
            for w in 0..router.sizes.len() {
                nodes.push(Node::Local(Shard::load(path, &router, w)?));
            }
        } else {
            ensure!(
                endpoints.len() == router.sizes.len(),
                "One address per owner required"
            );
            for addr in endpoints {
                let timeout = Duration::from_secs(30);
                let s = TcpStream::connect_timeout(
                    &addr.to_socket_addrs()?.next().context("No endpoint")?,
                    timeout,
                )?;
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))?;
                s.set_nodelay(true)?;
                nodes.push(Node::Remote(s));
            }
            pool = Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(nodes.len())
                    .build()?,
            );
        }
        Ok(Self {
            router,
            nodes,
            pool,
            failed: false,
        })
    }
    pub fn search(&mut self, q: &[f32], probes: usize) -> Result<(Vec<Hit>, Vec<usize>)> {
        ensure!(!self.failed, "Reconnect after a failed RPC");
        let r = &self.router;
        let groups = r.route(q, probes)?;
        let scan = |(w, node): (usize, &mut Node)| -> Result<(Vec<Hit>, usize)> {
            let lists = &groups[w];
            if probes > 0 && lists.is_empty() {
                return Ok((vec![], 0));
            }
            let expected = if probes == 0 {
                r.sizes[w]
            } else {
                lists.iter().map(|&j| r.counts[j]).sum()
            };
            node.search(r, q, lists, expected)
        };
        self.failed = true;
        let parts: Vec<_> = if let Some(ref pool) = self.pool {
            pool.install(|| {
                self.nodes
                    .par_iter_mut()
                    .enumerate()
                    .map(scan)
                    .collect::<Result<Vec<_>>>()
            })?
        } else {
            self.nodes
                .iter_mut()
                .enumerate()
                .map(scan)
                .collect::<Result<_>>()?
        };
        let mut merged = Vec::with_capacity(K);
        let mut counts = Vec::with_capacity(parts.len());
        for (hits, count) in parts {
            for h in hits {
                insert(&mut merged, h)
            }
            counts.push(count);
        }
        self.failed = false;
        Ok((merged, counts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::small_index;
    #[test]
    fn route_ignores_empty_list_and_rejects_invalid_inputs() {
        let (r, shards) = small_index();
        assert!(r.route(&[-1., 0.], 1).unwrap().iter().all(Vec::is_empty));
        assert!(r.route(&[1., 0.], 4).is_err());
        assert!(r.route(&[f32::NAN, 0.], 0).is_err());
        assert!(shards[1].search(&r, &[1., 0.], &[0]).is_err());
    }
    #[test]
    fn two_workers_handle_successive_requests_and_version_failure() -> Result<()> {
        let (router, shards) = small_index();
        let mut nodes = Vec::new();
        let mut jobs = Vec::new();
        for shard in shards {
            let listener = TcpListener::bind(("127.0.0.1", 0))?;
            nodes.push(Node::Remote(TcpStream::connect(listener.local_addr()?)?));
            let (r, _) = small_index();
            jobs.push(std::thread::spawn(move || {
                handle(listener.accept().unwrap().0, &r, &shard)
            }));
        }
        let mut c = Coordinator {
            router,
            nodes,
            failed: false,
            pool: Some(rayon::ThreadPoolBuilder::new().num_threads(2).build()?),
        };
        let (exact, scans) = c.search(&[1., 0.], 0)?;
        assert_eq!(scans, [11, 2]);
        assert_eq!(
            exact.iter().map(|v| v.id).collect::<Vec<_>>(),
            (1..=10).collect::<Vec<_>>()
        );
        assert_eq!(c.search(&[1., 0.], 3)?.0, exact);
        assert_eq!(c.search(&[0., 1.], 1)?.1, [0, 2]);
        assert!(c.search(&[-1., 0.], 1)?.0.is_empty());
        c.router.digest[0] = 1;
        assert!(c.search(&[1., 0.], 1).is_err());
        assert!(c
            .search(&[0., 1.], 1)
            .unwrap_err()
            .to_string()
            .contains("Reconnect"));
        drop(c);
        let mut it = jobs.into_iter();
        assert!(it.next().unwrap().join().unwrap().is_err());
        it.next().unwrap().join().unwrap()?;
        Ok(())
    }
}

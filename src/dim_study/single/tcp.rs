//! Fixed eight-worker FP32 replay on a trusted, private subnet.
use super::{balanced, merge, Local};
use crate::{
    dim_study::{input::Input, queries},
    full::{D, LISTS, N, QUERIES},
    index::{dot, Hit, K},
    wire,
};
use anyhow::{bail, ensure, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use rayon::prelude::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

const P: usize = 8;
const WIDTH: usize = D / P;
const PROBES: usize = 64;
const LIMIT: usize = 100;

fn pack(dir: &Path, input: &Input, axes: &[usize]) -> Result<()> {
    fs::create_dir(dir)?;
    let mut files: Vec<_> = (0..P)
        .map(|w| File::create(dir.join(format!("{w}.bin"))).map(BufWriter::new))
        .collect::<std::io::Result<_>>()?;
    let mut status = Ok(());
    input.visit(Path::new("data"), |_, rows, labels| {
        if status.is_err() {
            return;
        }
        status = files
            .par_iter_mut()
            .zip(axes.par_chunks(WIDTH))
            .try_for_each(|(file, indices)| -> Result<()> {
                for (row, &j) in rows.as_chunks::<D>().0.iter().zip(labels) {
                    let part: [f32; WIDTH] = std::array::from_fn(|k| row[indices[k]]);
                    file.write_all(&(j as u16).to_le_bytes())?;
                    file.write_all(cast_slice(&part))?;
                }
                Ok(())
            });
    })?;
    status?;
    for (w, file) in files.iter_mut().enumerate() {
        file.write_all(&key(axes, w))?;
        file.flush()?;
    }
    Ok(())
}

fn key(axes: &[usize], w: usize) -> [u8; 32] {
    Sha256::digest(format!("single-v1:{axes:?}:{w}")).into()
}

type Lists = Vec<Vec<(u32, [f32; WIDTH])>>;

fn serve(path: &Path, addr: &str) -> Result<()> {
    let mut file = BufReader::new(File::open(path)?);
    let mut lists: Lists = vec![vec![]; LISTS];
    for id in 0..N {
        let mut tag = [0; 2];
        file.read_exact(&mut tag)?;
        let j = u16::from_le_bytes(tag) as usize;
        ensure!(j < LISTS, "Bad list");
        let mut x = [0.; WIDTH];
        file.read_exact(cast_slice_mut(&mut x))?;
        lists[j].push((u32::try_from(id)?, x));
    }
    let mut token = [0; 32];
    file.read_exact(&mut token)?;
    let listener = TcpListener::bind(addr)?;
    println!("READY");
    for conn in listener.incoming() {
        if let Err(e) = handle(conn?, &lists, token) {
            eprintln!("{e}")
        }
    }
    Ok(())
}

fn handle(mut s: TcpStream, lists: &Lists, token: [u8; 32]) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    loop {
        let mut header = [0; 40];
        if s.read(&mut header[..1])? == 0 {
            return Ok(());
        }
        s.read_exact(&mut header[1..])?;
        let requested = u32::from_le_bytes(header[32..36].try_into()?);
        let compact = requested & wire::COMPACT_FLAG != 0;
        ensure!(
            header[..32] == token
                && (requested & !wire::COMPACT_FLAG) == LIMIT as u32
                && header[36..] == (PROBES as u32).to_le_bytes(),
            "Bad request"
        );
        let mut q = [0.; WIDTH];
        let mut route = [0u32; PROBES];
        s.read_exact(cast_slice_mut(&mut q))?;
        s.read_exact(cast_slice_mut(&mut route))?;
        ensure!(
            route.windows(2).all(|a| a[0] < a[1])
                && route[PROBES - 1] < LISTS as u32
                && q.iter().all(|x: &f32| x.is_finite()),
            "Invalid route or query"
        );
        let mut local = Local::default();
        let mut count = 0u64;
        for j in route {
            for (id, x) in &lists[j as usize] {
                local.push(Hit {
                    id: i64::from(*id),
                    score: dot(x, &q),
                });
                count += 1;
            }
        }
        local.finish();
        ensure!(local.0.len() >= LIMIT, "Insufficient candidates");
        let id_bytes = if compact {
            wire::ID_BYTES
        } else {
            wire::LEGACY_ID_BYTES
        };
        let mut reply = Vec::with_capacity(12 + (id_bytes + 4) * LIMIT);
        reply.extend((LIMIT as u32 | if compact { wire::COMPACT_FLAG } else { 0 }).to_le_bytes());
        reply.extend(count.to_le_bytes());
        for h in &local.0[..LIMIT] {
            wire::append_id(&mut reply, h.id, compact)?;
            reply.extend(h.score.to_le_bytes());
        }
        s.write_all(&reply)?;
    }
}

fn request(
    s: &mut TcpStream,
    token: [u8; 32],
    part: &[f32],
    lists: &[usize],
    count: u64,
) -> Result<Local> {
    let mut packet = token.to_vec();
    packet.extend((LIMIT as u32 | wire::COMPACT_FLAG).to_le_bytes());
    packet.extend((PROBES as u32).to_le_bytes());
    packet.extend_from_slice(cast_slice(part));
    for &j in lists {
        packet.extend((j as u32).to_le_bytes());
    }
    s.write_all(&packet)?;
    let mut reply = [0; 12 + wire::HIT_BYTES * LIMIT];
    s.read_exact(&mut reply)?;
    ensure!(
        reply[..4] == (LIMIT as u32 | wire::COMPACT_FLAG).to_le_bytes()
            && reply[4..12] == count.to_le_bytes(),
        "Incomplete scan"
    );
    let mut hits = vec![];
    for h in reply[12..].as_chunks::<{ wire::HIT_BYTES }>().0 {
        let id = wire::decode_id(&h[..wire::ID_BYTES], true);
        let score = f32::from_le_bytes(h[wire::ID_BYTES..].try_into()?);
        ensure!((0..N as i64).contains(&id) && score.is_finite(), "Bad hit");
        hits.push(Hit { id, score });
    }
    Ok(Local(hits))
}

fn bench(hosts: &[String], input: &Input, axes: &[usize]) -> Result<()> {
    let mut clients = hosts
        .iter()
        .enumerate()
        .map(|(w, host)| -> Result<_> {
            let s = TcpStream::connect(host)?;
            s.set_nodelay(true)?;
            s.set_read_timeout(Some(Duration::from_secs(60)))?;
            Ok((s, key(axes, w)))
        })
        .collect::<Result<Vec<_>>>()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(P).build()?;
    for pass in 0..3 {
        let mut times = vec![];
        let (mut coverage, mut overlap, mut recall) = (0, 0, 0.);
        let mut digest = Sha256::new();
        for (i, q) in input.queries[..4].iter().chain(&input.queries).enumerate() {
            let count = q.lists.iter().map(|&j| input.counts[j] as u64).sum();
            let start = Instant::now();
            let v: Vec<_> = axes.iter().map(|&j| q.vector[j]).collect();
            let replies = pool.install(|| {
                clients
                    .par_iter_mut()
                    .zip(v.par_chunks(WIDTH))
                    .map(|((s, t), part)| request(s, *t, part, &q.lists, count))
                    .collect::<Result<Vec<_>>>()
            })?;
            let (hits, union) = merge(&replies, LIMIT);
            if i < 4 {
                continue;
            }
            times.push(start.elapsed().as_secs_f64() * 1000.);
            for h in &hits {
                digest.update(h.id.to_le_bytes());
            }
            coverage += q.exact.iter().filter(|id| union.contains_key(id)).count();
            overlap += hits.iter().filter(|h| q.exact.contains(&h.id)).count();
            recall += hits.iter().filter(|h| q.relevant.contains(&h.id)).count() as f64
                / q.relevant.len() as f64;
        }
        times.sort_by(f64::total_cmp);
        let total = (QUERIES * K) as f64;
        println!(
            "{}",
            json!({"pass":pass,"workers":P,"probes":PROBES,"limit":LIMIT,"queries":QUERIES,"coverage":coverage as f64/total,"overlap":overlap as f64/total,"recall":recall/QUERIES as f64,"p50_ms":times[QUERIES/2-1],"p95_ms":times[(QUERIES*95).div_ceil(100)-1],"id_bytes":wire::ID_BYTES,"application_bytes":P*(52+4*WIDTH+4*PROBES+wire::HIT_BYTES*LIMIT),"ordered_id_sha256":format!("{:x}",digest.finalize())})
        );
    }
    Ok(())
}

pub(in crate::dim_study) fn run(args: &[String]) -> Result<()> {
    ensure!(cfg!(target_endian = "little"), "Requires little endian");
    if let [op, path, addr] = args {
        if op == "tcp-worker" {
            return serve(Path::new(path), addr);
        }
    }
    let data = Path::new("data");
    let input = Input::open(
        data,
        Path::new("artifacts/cloud-mirror"),
        &queries(data)?,
        P,
        PROBES,
        QUERIES,
    )?;
    let axes = balanced(data, P)?;
    match args {
        [op, dir] if op == "tcp-pack" => pack(Path::new(dir), &input, &axes),
        [op, hosts @ ..] if op == "tcp-bench" && hosts.len() == P => bench(hosts, &input, &axes),
        _ => bail!(
            "Expected tcp-pack DIR, tcp-worker FILE IP:PORT, or tcp-bench with eight addresses"
        ),
    }
}

#[test]
fn replies_keep_worker_identity_and_rank_across_lists() -> Result<()> {
    let mut lists: Lists = vec![vec![]; LISTS];
    for i in 0..500 {
        lists[i % PROBES].push((i as u32, [i as f32; WIDTH]));
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let token = [7; 32];
    let worker = std::thread::spawn(move || handle(listener.accept().unwrap().0, &lists, token));
    let mut client = TcpStream::connect(addr)?;
    let route = (0..PROBES).collect::<Vec<_>>();
    for sign in [1., -1.] {
        let out = request(&mut client, token, &[sign; WIDTH], &route, 500)?;
        for (rank, h) in out.0.iter().enumerate() {
            let id = if sign > 0. { 499 - rank } else { rank };
            assert_eq!(h.id, id as i64);
            assert_eq!(h.score, sign * id as f32 * WIDTH as f32);
        }
    }
    drop(client);
    worker.join().unwrap()
}

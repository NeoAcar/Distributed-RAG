//! CPU-only OpenRouter backfill for the row-ordered BEIR MS MARCO mirror.
mod audit;
use anyhow::{anyhow, bail, ensure, Context, Result};
use arrow_array::{Array, LargeStringArray, RecordBatch, StringArray};
use base64::{engine::general_purpose::STANDARD, Engine};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;
use ureq::Agent;

const D: usize = 384;
const TOTAL: usize = 8_841_823;
const BLOCK: usize = 32768;
const FIRST: usize = 179 * BLOCK;
const MODEL: &str = "sentence-transformers/all-minilm-l6-v2";
const DIR: &str = "data/openrouter";
const CAP: f64 = 1.999;
const PRICE: f64 = 0.000000005;
const RAW: &str = "data/raw/corpus.parquet";

fn key() -> Result<String> {
    let env = fs::read_to_string(".env")?;
    for line in env.lines() {
        let s = line.trim().trim_start_matches("export ");
        if let Some((k, v)) = s.split_once('=') {
            if k.trim() == "OPENROUTER_API_KEY" {
                let key = v
                    .split('#')
                    .next()
                    .unwrap()
                    .trim()
                    .trim_matches(['\'', '"']);
                ensure!(
                    !key.is_empty()
                        && key
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
                    "Invalid API key format"
                );
                return Ok(key.to_owned());
            }
        }
    }
    bail!("Missing key in .env")
}
struct Budget {
    log: File,
    charged: f64,
}
impl Budget {
    fn open() -> Result<Self> {
        let path = Path::new(DIR).join("usage.jsonl");
        let log = OpenOptions::new().create(true).append(true).open(&path)?;
        let mut charged = 0.;
        for line in fs::read_to_string(path)?.lines() {
            charged += serde_json::from_str::<Value>(line)?["delta"]
                .as_f64()
                .context("Invalid ledger")?;
        }
        Ok(Self { log, charged })
    }
    fn book(&mut self, delta: f64, info: Value) -> Result<()> {
        ensure!(self.charged + delta <= CAP, "Run spending cap reached");
        writeln!(self.log, "{}", json!({"delta":delta,"info":info}))?;
        self.log.flush()?;
        self.charged += delta;
        Ok(())
    }
}
struct Client {
    http: Agent,
    auth: String,
    budget: Mutex<Budget>,
    tok: Tokenizer,
}
fn cell<'a>(batch: &'a RecordBatch, name: &str, i: usize) -> Result<&'a str> {
    let c = batch.column_by_name(name).context("Missing column")?;
    ensure!(c.is_valid(i), "Null value");
    if let Some(v) = c.as_any().downcast_ref::<StringArray>() {
        return Ok(v.value(i));
    }
    if let Some(v) = c.as_any().downcast_ref::<LargeStringArray>() {
        return Ok(v.value(i));
    }
    bail!("Expected a string")
}
fn read_rows(start: usize, len: usize) -> Result<RecordBatch> {
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(File::open(RAW)?)?
        .with_offset(start)
        .with_limit(len)
        .with_batch_size(len)
        .build()?;
    let batch = reader.next().context("Missing rows")??;
    ensure!(batch.num_rows() == len, "Short input");
    for i in 0..len {
        ensure!(
            cell(&batch, "_id", i)?.parse::<usize>()? == start + i,
            "Unexpected row order"
        );
    }
    Ok(batch)
}
fn parse_vectors(response: &Value, n: usize) -> Result<Vec<f32>> {
    ensure!(
        response["model"]
            .as_str()
            .unwrap_or_default()
            .eq_ignore_ascii_case(MODEL),
        "Unexpected model"
    );
    let data = response["data"].as_array().context("No embedding data")?;
    ensure!(data.len() == n, "Partial batch");
    let mut out = vec![0.; n * D];
    let mut seen = vec![false; n];
    for row in data {
        let i = row["index"].as_u64().context("Missing response index")? as usize;
        ensure!(i < n && !seen[i], "Invalid or duplicate response index");
        seen[i] = true;
        let x = &mut out[i * D..(i + 1) * D];
        if let Some(b64) = row["embedding"].as_str() {
            let bytes = STANDARD.decode(b64)?;
            ensure!(bytes.len() == 4 * D, "Wrong dimension");
            for (a, b) in x.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *a = f32::from_le_bytes(*b)
            }
        } else {
            let vals = row["embedding"].as_array().context("Missing values")?;
            ensure!(vals.len() == D, "Wrong dimension");
            for (a, b) in x.iter_mut().zip(vals) {
                *a = b.as_f64().context("Invalid float")? as f32;
            }
        }
        let norm = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt() as f32;
        ensure!(norm.is_finite() && norm > 1e-8, "Invalid vector");
        for f in x {
            *f /= norm;
        }
    }
    Ok(out)
}
impl Client {
    fn new() -> Result<Self> {
        let mut tok =
            Tokenizer::from_file("data/encoder/tokenizer.json").map_err(|e| anyhow!("{e}"))?;
        tok.with_padding(None);
        tok.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        let http = Agent::config_builder()
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(100)))
            .build()
            .into();
        Ok(Self {
            http,
            auth: format!("Bearer {}", key()?),
            budget: Mutex::new(Budget::open()?),
            tok,
        })
    }
    // Reserve two special tokens for CLS and SEP, as in the local encoder.
    fn input<'a>(&self, s: &'a str) -> Result<(&'a str, bool)> {
        let enc = self.tok.encode(s, false).map_err(|e| anyhow!("{e}"))?;
        if enc.len() <= 126 {
            return Ok((s, false));
        }
        let end = enc.get_offsets()[125].1;
        let short = s.get(..end).context("Invalid UTF-8 boundary")?;
        ensure!(!short.is_empty(), "Truncated empty passage");
        Ok((short, true))
    }
    fn request(&self, start: usize, input: &[&str]) -> Result<Vec<f32>> {
        let n = input.len();
        let payload =
            serde_json::to_vec(&json!({"model":MODEL,"input":input,"encoding_format":"base64"}))?;
        let reserve = PRICE * 512. * n as f64;
        self.budget
            .lock()
            .unwrap()
            .book(reserve, json!({"start":start,"n":n,"type":"reserved"}))?;
        let mut resp = self
            .http
            .post("https://openrouter.ai/api/v1/embeddings")
            .header("Authorization", self.auth.as_str())
            .header("Content-Type", "application/json")
            .send(&payload)
            .map_err(|e| anyhow!("API transport error: {e}"))?;
        let code = resp.status().as_u16();
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(32 * 1024 * 1024)
            .read_to_vec()?;
        if code != 200 {
            bail!("HTTP {code} for {n} inputs at {start}");
        }
        let response: Value = serde_json::from_slice(&bytes)?;
        let usage = &response["usage"];
        let tokens = usage["prompt_tokens"]
            .as_u64()
            .context("Missing token count")?;
        let cost = usage["cost"].as_f64().context("Missing cost")?;
        ensure!(
            cost >= 0. && cost <= reserve && cost <= tokens as f64 * PRICE + 1e-8,
            "Price or usage changed"
        );
        self.budget.lock().unwrap().book(cost-reserve,json!({"type":"confirmed","start":start,"n":n,"tokens":tokens,"cost":cost,"provider":response["provider"]}))?;
        parse_vectors(&response, n)
    }
    fn check(&self, start: usize, n: usize) -> Result<()> {
        ensure!(
            start + n <= FIRST && start / BLOCK == (start + n - 1) / BLOCK,
            "Choose one local block"
        );
        let batch = read_rows(start, n)?;
        let mut inputs = vec![];
        let mut truncated = vec![];
        for i in 0..n {
            let (s, long) = self.input(cell(&batch, "text", i)?)?;
            inputs.push(s);
            truncated.push(long);
        }
        let now = Instant::now();
        let y = self.request(start, &inputs)?;
        let mut f = File::open(cache_file(start / BLOCK * BLOCK))?;
        f.seek(SeekFrom::Start((128 + start % BLOCK * D * 4) as u64))?;
        let mut bytes = vec![0; 4 * n * D];
        f.read_exact(&mut bytes)?;
        let mut vals = vec![];
        for (x, z) in bytes
            .as_chunks::<{ 4 * D }>()
            .0
            .iter()
            .zip(y.as_chunks::<D>().0)
        {
            let dot = x
                .as_chunks::<4>()
                .0
                .iter()
                .zip(z)
                .map(|(a, b)| f32::from_le_bytes(*a) as f64 * *b as f64)
                .sum::<f64>();
            vals.push(dot);
        }
        let mean = vals.iter().sum::<f64>() / n as f64;
        let (worst, min) = vals
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let result = json!({"start":start,"n":n,"truncated":truncated.iter().filter(|&&b|b).count(),"seconds":now.elapsed().as_secs_f64(),"mean_cos":mean,"min_cos":min,"worst_row":start+worst,"worst_truncated":truncated[worst]});
        println!("{result}");
        ensure!(mean > 0.9999 && *min > 0.999, "Check failed");
        writeln!(
            OpenOptions::new()
                .append(true)
                .create(true)
                .open(Path::new(DIR).join("checks.jsonl"))?,
            "{result}"
        )?;
        Ok(())
    }
}
fn cache_file(start: usize) -> PathBuf {
    PathBuf::from(format!("data/rowcache/{start:09}.npy"))
}
const BATCH: usize = 1024;

fn part(start: usize) -> PathBuf {
    Path::new(DIR).join(format!("{start:09}.f32"))
}
fn header(n: usize) -> Vec<u8> {
    let mut h = b"\x93NUMPY\x01\x00\x76\x00".to_vec();
    h.extend_from_slice(
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({n}, {D}), }}").as_bytes(),
    );
    h.resize(127, b' ');
    h.push(b'\n');
    h
}
fn check_file(offset: usize) -> Result<()> {
    let n = BLOCK.min(TOTAL - offset);
    let mut f = File::open(cache_file(offset))?;
    ensure!(
        f.metadata()?.len() == (128 + n * D * 4) as u64,
        "Bad cache size at {offset}"
    );
    let mut h = [0; 128];
    f.read_exact(&mut h)?;
    ensure!(h[..] == header(n), "Invalid NPY header at {offset}");
    Ok(())
}
fn merge(offset: usize) -> Result<()> {
    let n = BLOCK.min(TOTAL - offset);
    let path = cache_file(offset);
    if path.exists() {
        return check_file(offset);
    }
    let tmp = path.with_extension("api.tmp");
    let mut out = File::create(&tmp)?;
    out.write_all(&header(n))?;
    for i in (offset..offset + n).step_by(BATCH) {
        let bytes = fs::read(part(i))?;
        ensure!(bytes.len() == BATCH.min(TOTAL - i) * D * 4, "Short file");
        out.write_all(&bytes)?;
    }
    out.sync_data()?;
    drop(out);
    fs::rename(tmp, path)?;
    check_file(offset)?;
    for i in (offset..offset + n).step_by(BATCH) {
        fs::remove_file(part(i))?;
    }
    Ok(())
}
fn fetch(client: &Client, start: usize, texts: &[&str]) -> Result<Vec<f32>> {
    for attempt in 0..5 {
        match client.request(start, texts) {
            Ok(x) => return Ok(x),
            Err(e) => {
                let message = e.to_string();
                if (message.starts_with("HTTP 422 ")
                    || message.starts_with("HTTP 413 ")
                    || message.starts_with("HTTP 400 "))
                    && texts.len() > 1
                {
                    let mid = texts.len() / 2;
                    let mut x = fetch(client, start, &texts[..mid])?;
                    x.extend(fetch(client, start + mid, &texts[mid..])?);
                    return Ok(x);
                }
                if !(message.starts_with("HTTP 429 ")
                    || message.starts_with("HTTP 5")
                    || message.starts_with("API transport")
                    || message.contains("timed out")
                    || message.starts_with("HTTP 408 "))
                {
                    return Err(e);
                }
                eprintln!("Retry {attempt} near {start}: {message}");
                std::thread::sleep(Duration::from_secs(
                    (2 << attempt) + ((start / BATCH) % 5) as u64,
                ));
            }
        }
    }
    bail!("Exhausted retries at {start}")
}
fn process(client: &Client, start: usize, batch: RecordBatch) -> Result<()> {
    let n = batch.num_rows();
    ensure!(n == BATCH.min(TOTAL - start), "Unexpected batch size");
    let mut texts = Vec::with_capacity(n);
    for i in 0..n {
        ensure!(
            cell(&batch, "_id", i)?.parse::<usize>()? == start + i,
            "Mismatched corpus ID"
        );
        texts.push(client.input(cell(&batch, "text", i)?)?.0);
    }
    let vecs = fetch(client, start, &texts)?;
    let bytes: Vec<u8> = vecs.into_iter().flat_map(f32::to_le_bytes).collect();
    let path = part(start);
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(tmp, path)?;
    Ok(())
}
fn run(client: &Client, workers: usize) -> Result<()> {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    ensure!((1..=32).contains(&workers), "Expected 1 to 32 threads");
    let checks = fs::read_to_string(Path::new(DIR).join("checks.jsonl"))?;
    ensure!(
        checks.lines().any(
            |l| serde_json::from_str::<Value>(l).is_ok_and(|v| v["min_cos"]
                .as_f64()
                .unwrap_or_default()
                > 0.999
                && v["n"].as_u64().unwrap_or_default() >= 512)
        ),
        "Complete a compatibility check first"
    );
    for i in (0..FIRST).step_by(BLOCK) {
        check_file(i)?;
    }
    let mut offset = FIRST;
    while offset < TOTAL && cache_file(offset).exists() {
        check_file(offset)?;
        offset += BLOCK.min(TOTAL - offset);
    }
    if offset == TOTAL {
        println!("Cache complete");
        return Ok(());
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(RAW)?)?;
    ensure!(
        builder.metadata().file_metadata().num_rows() == TOTAL as i64,
        "Unexpected corpus"
    );
    let reader = builder.with_batch_size(BATCH).with_offset(offset).build()?;
    let t = Instant::now();
    let mut completed = 0;
    let failed = AtomicBool::new(false);
    let (tx, rx) = mpsc::sync_channel::<(usize, RecordBatch)>(workers);
    let rx = Mutex::new(rx);
    let (done, events) = mpsc::channel::<Result<(usize, bool)>>();
    println!("Start row {offset} · {workers} threads · {BATCH} rows/request");
    std::thread::scope(|s| -> Result<()> {
        for _ in 0..workers {
            let done = done.clone();
            let rx = &rx;
            let failed = &failed;
            s.spawn(move || loop {
                let Ok((i, batch)) = rx.lock().unwrap().recv() else {
                    break;
                };
                if failed.load(Ordering::Relaxed) {
                    continue;
                }
                let result = process(client, i, batch).map(|_| (i, false));
                if result.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
                if done.send(result).is_err() {
                    break;
                }
            });
        }
        let stop = &failed;
        s.spawn(move || {
            for (ix, item) in reader.enumerate() {
                let i = offset + ix * BATCH;
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let batch = match item {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = done.send(Err(e.into()));
                        break;
                    }
                };
                if part(i)
                    .metadata()
                    .is_ok_and(|m| m.len() as usize == BATCH.min(TOTAL - i) * D * 4)
                {
                    if done.send(Ok((i, true))).is_err() {
                        break;
                    }
                } else if tx.send((i, batch)).is_err() {
                    break;
                }
            }
        });
        let mut counts = vec![0; TOTAL.div_ceil(BLOCK)];
        let mut errors = vec![];
        for event in events {
            let (start, existing) = match event {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("Stopped: {e}");
                    errors.push(e);
                    continue;
                }
            };
            let n = BATCH.min(TOTAL - start);
            let block = start / BLOCK;
            counts[block] += n;
            if !existing {
                completed += n;
            }
            if counts[block] == BLOCK.min(TOTAL - block * BLOCK) {
                if let Err(e) = merge(block * BLOCK) {
                    failed.store(true, Ordering::Relaxed);
                    errors.push(e);
                }
            }
            if completed % 8192 == 0 || n < BATCH {
                println!(
                    "{}",
                    json!({"row":start,"new_rows":completed,"rows_s":completed as f64/t.elapsed().as_secs_f64(),"elapsed":t.elapsed().as_secs_f64(),"reserved_or_spent":client.budget.lock().unwrap().charged})
                );
            }
        }
        if let Some(e) = errors.pop() {
            return Err(e);
        }
        for i in (FIRST..TOTAL).step_by(BLOCK) {
            check_file(i)?;
        }
        println!("Complete: {TOTAL} rows");
        Ok(())
    })
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["status"] {
        println!("{}", serde_json::to_string_pretty(&audit::status()?)?);
        return Ok(());
    }
    fs::create_dir_all(DIR)?;
    let lock = File::create(Path::new(DIR).join("run.lock"))?;
    fs2::FileExt::try_lock_exclusive(&lock).context("A backfill process is running")?;
    match args.as_slice() {
        [cmd] if cmd == "verify" => audit::verify(),
        [cmd, start, n] if cmd == "check" => {
            let start = start.parse::<usize>()?;
            let n = n.parse::<usize>()?;
            ensure!(n > 0 && n <= 1024 && start < FIRST, "Invalid check range");
            Client::new()?.check(start, n)
        }
        [cmd, workers] if cmd == "run" => {
            run(&Client::new()?, workers.parse()?)?;
            audit::verify()
        }
        _ => bail!("usage: status | check ROW COUNT | run THREADS | verify"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(index: usize, position: usize) -> Value {
        let mut v = vec![0u8; D * 4];
        v[4 * position..4 * position + 4].copy_from_slice(&2.0f32.to_le_bytes());
        json!({"index":index,"embedding":STANDARD.encode(v)})
    }
    #[test]
    fn order_and_norm() {
        let data = json!({"model":MODEL,"data":[row(1,2),row(0,1)]});
        let v = parse_vectors(&data, 2).unwrap();
        assert_eq!((v[1], v[D + 2]), (1., 1.));
        assert_eq!(v.iter().sum::<f32>(), 2.);
    }
    #[test]
    fn reject_duplicate_or_incomplete() {
        let data = json!({"model":MODEL,"data":[row(0,0),row(0,1)]});
        assert!(parse_vectors(&data, 2).is_err());
        assert!(parse_vectors(&data, 3).is_err());
    }
    #[test]
    fn reject_bad_numbers() {
        let zeros = STANDARD.encode(vec![0u8; 4 * D]);
        for v in [
            zeros,
            STANDARD.encode(f32::NAN.to_le_bytes().repeat(D)),
            STANDARD.encode([0; 4]),
        ] {
            assert!(parse_vectors(
                &json!({"model":MODEL,"data":[{"index":0,"embedding":v}]}),
                1
            )
            .is_err());
        }
    }
    #[test]
    fn full_and_partial_block_headers() {
        for n in [BLOCK, TOTAL % BLOCK] {
            let h = header(n);
            assert_eq!(h.len(), 128);
            assert!(h.ends_with(b"\n"));
            assert!(std::str::from_utf8(&h[10..])
                .unwrap()
                .contains(&format!("({n}, 384)")));
        }
    }
}

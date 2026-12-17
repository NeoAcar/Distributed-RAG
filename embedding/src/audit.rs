//! Offline checks. Neither status nor verify reads an API key.
use super::{cache_file, check_file, part, BATCH, BLOCK, D, DIR, FIRST, MODEL, TOTAL};
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufReader, Read},
    path::Path,
};

pub fn status() -> Result<Value> {
    let mut whole = 0;
    let mut partial = 0;
    let mut blocks = 0;
    for offset in (0..TOTAL).step_by(BLOCK) {
        let end = (offset + BLOCK).min(TOTAL);
        if cache_file(offset).exists() {
            check_file(offset)?;
            whole += end - offset;
            blocks += 1;
        } else {
            for row in (offset..end).step_by(BATCH) {
                let n = BATCH.min(end - row);
                if part(row)
                    .metadata()
                    .is_ok_and(|m| m.len() == (n * D * 4) as u64)
                {
                    partial += n;
                }
            }
        }
    }
    let mut spent = 0.;
    let mut paid_rows = 0;
    let mut tokens = 0;
    let mut reserve = 0.;
    let path = Path::new(DIR).join("usage.jsonl");
    if path.exists() {
        let data = fs::read_to_string(path)?;
        for line in data.split_inclusive('\n').filter(|l| l.ends_with('\n')) {
            let v: Value = serde_json::from_str(line)?;
            reserve += v["delta"].as_f64().unwrap_or_default();
            if v["info"]["type"] == "confirmed" {
                spent += v["info"]["cost"].as_f64().unwrap_or_default();
                tokens += v["info"]["tokens"].as_u64().unwrap_or_default();
                paid_rows += v["info"]["n"].as_u64().unwrap_or_default();
            }
        }
    }
    Ok(
        json!({"model":MODEL,"dimensions":D,"total":TOTAL,"blocks":blocks,
        "rows_in_blocks":whole,"rows_in_pending_blocks":partial,
        "remaining":TOTAL-whole-partial,"confirmed_input_rows_including_checks":paid_rows,
        "tokens_including_checks":tokens,"confirmed_usd":spent,"confirmed_and_reserved_usd":reserve}),
    )
}
pub fn verify() -> Result<()> {
    let summary = status()?;
    ensure!(summary["rows_in_blocks"] == TOTAL, "Incomplete row cache");
    let mut digest = Sha256::new();
    let mut worst = 0f64;
    let mut buf = vec![0u8; D * 4 * 512];
    for offset in (0..TOTAL).step_by(BLOCK) {
        let mut f = BufReader::new(File::open(cache_file(offset))?);
        let mut header = [0; 128];
        f.read_exact(&mut header)?;
        let mut remaining = BLOCK.min(TOTAL - offset);
        while remaining > 0 {
            let n = remaining.min(512);
            let data = &mut buf[..n * D * 4];
            f.read_exact(data)?;
            digest.update(&*data);
            for bytes in data.as_chunks::<{ 4 * D }>().0 {
                let norm2: f64 = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&v| f64::from(f32::from_le_bytes(v)).powi(2))
                    .sum();
                ensure!(norm2.is_finite(), "Nonfinite vector in block {offset}");
                worst = worst.max((norm2.sqrt() - 1.).abs());
            }
            remaining -= n;
        }
        ensure!(worst < 1e-5, "Norm check failed near {offset}");
    }
    let checks = fs::read_to_string(Path::new(DIR).join("checks.jsonl"))?;
    let checks: Vec<Value> = checks
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let report = json!({"summary":summary,"checks":checks,"local_rows":FIRST,"api_rows":TOTAL-FIRST,
      "max_abs_norm_error":worst,"vector_sha256":format!("{:x}",digest.finalize())});
    let out = Path::new("results/openrouter-backfill.json");
    fs::create_dir_all("results")?;
    fs::write(
        out.with_extension("tmp"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    fs::rename(out.with_extension("tmp"), out)?;
    println!("{report}");
    Ok(())
}

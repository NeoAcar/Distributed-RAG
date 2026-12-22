//! Turn the checked-in aggregate results into a portable, offline browser report.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn json_file(file: &str) -> Result<Value> {
    Ok(serde_json::from_str(
        &fs::read_to_string(format!("results/{file}.json")).with_context(|| file.to_string())?,
    )?)
}

// Benchmark CSV contains only unquoted tokens and numeric values.
fn curve(file: &str) -> Result<Value> {
    let data =
        fs::read_to_string(format!("results/{file}.csv")).with_context(|| file.to_string())?;
    let mut lines = data.lines();
    let header = lines
        .next()
        .context("Missing CSV header")?
        .split(',')
        .collect::<Vec<_>>();
    let mut rows = json!({});
    for line in lines {
        let fields = line.split(',').collect::<Vec<_>>();
        ensure!(fields.len() == header.len(), "Bad measurement in {file}");
        let mut row = json!({});
        for (k, v) in header.iter().zip(fields) {
            if let Ok(number) = v.parse::<f64>() {
                row[*k] = json!(number);
            } else {
                row[*k] = json!(v);
            }
        }
        let key = row["nprobe"].as_f64().context("Bad nprobe")?.to_string();
        ensure!(rows.get(&key).is_none(), "Duplicate row");
        rows[key] = row;
    }
    Ok(rows)
}

const MODES: [&str; 10] = [
    "direct",
    "lpt1",
    "lpt2",
    "lpt4",
    "lpt8",
    "roundrobin8",
    "contiguous8",
    "contiguous8b",
    "roundrobin8b",
    "lpt8b",
];
const PROBES: [&str; 6] = ["0", "4", "16", "64", "256", "1024"];

// LPT1-LPT9 are reserved device names on Windows, so the balanced sweeps are
// stored as lpt-1.csv ... lpt-8b.csv while the data keys stay lpt1 ... lpt8b.
fn sweep_file(mode: &str) -> String {
    match mode.strip_prefix("lpt") {
        Some(rest) => format!("full-cloud/lpt-{rest}"),
        None => format!("full-cloud/{mode}"),
    }
}

fn verify_curves(curves: &Value) -> Result<()> {
    let reference = &curves["direct"];
    for mode in MODES {
        let set = &curves[mode];
        ensure!(
            set.as_object()
                .is_some_and(|rows| rows.len() == PROBES.len()),
            "Incomplete sweep for {mode}"
        );
        let layout = mode.trim_end_matches('b');
        let owners = if mode == "direct" {
            1.
        } else {
            mode.trim_end_matches('b')
                .chars()
                .last()
                .unwrap()
                .to_digit(10)
                .unwrap() as f64
        };
        for p in PROBES {
            let (a, b) = (&reference[p], &set[p]);
            ensure!(
                b["path"] == if mode == "direct" { "direct" } else { "tcp" }
                    && b["rows"].as_f64() == Some(8841823.)
                    && b["queries"].as_f64() == Some(64.)
                    && b["nlist"].as_f64() == Some(1024.)
                    && b["owners"].as_f64() == Some(owners)
                    && b["p95_ms"].as_f64().is_some_and(|v| v > 0.)
                    && b["mean_busiest"].as_f64().is_some_and(|v| v > 0.),
                "Unexpected shape or missing timing for {mode}/{p}"
            );
            for key in ["ordered_id_sha256", "scan_sha256"] {
                ensure!(
                    b[key].as_str().is_some_and(
                        |s| s.len() == 64 && s.bytes().all(|ch| ch.is_ascii_hexdigit())
                    ),
                    "Missing digest for {mode}/{p}"
                );
            }
            for key in [
                "scanned",
                "ordered_id_sha256",
                "scan_sha256",
                "overlap",
                "recall",
                "mrr",
            ] {
                ensure!(
                    a[key] != Value::Null && a[key] == b[key],
                    "{key} differs at {mode}/{p}"
                );
            }
            if layout != mode {
                for metric in ["mean_busiest", "p95_busiest", "fanout"] {
                    ensure!(
                        b[metric] == curves[layout][p][metric],
                        "Repeat changed {metric} in {mode}/{p}"
                    );
                }
            }
        }
    }
    ensure!(
        reference["0"]["ordered_id_sha256"] == reference["1024"]["ordered_id_sha256"]
            && reference["0"]["overlap"].as_f64() == Some(1.)
            && reference["0"]["scanned"].as_f64() == Some(8841823.)
            && reference["1024"]["scan_sha256"] == reference["0"]["scan_sha256"],
        "All-list scan disagrees with exhaustive"
    );
    Ok(())
}

pub fn render() -> Result<()> {
    let freeze = json_file("full-cloud/freeze")?;
    let cache = json_file("openrouter-backfill")?;
    let mut data = json!({"audit":json_file("audit")?, "cache":cache, "freeze":freeze,"demo":json_file("full-cloud/demo")?, "replay":json_file("full-cloud/demo-replay")?});
    ensure!(
        freeze["vector_sha256"] == cache["vector_sha256"]
            && freeze["rows"] == 8841823
            && cache["summary"]["remaining"] == 0
            && data["audit"]["rows"] == freeze["rows"]
            && data["demo"]["scans"]
                .as_array()
                .is_some_and(|v| v.len() == 8)
            && data["replay"]["scans"]
                .as_array()
                .is_some_and(|v| v.len() == 1),
        "Index/cache mismatch"
    );
    for (name, workers) in [("local", 1), ("2", 2), ("4", 4), ("8", 8)] {
        let fit = json_file(&format!("full-cloud/fit-{name}"))?;
        let repeat = json_file(&format!("full-cloud/fit-{name}-repeat"))?;
        for field in [
            "mode",
            "spark",
            "hosts",
            "cores",
            "sample",
            "lists",
            "partitions",
            "seed",
            "solver",
            "init",
            "iterations",
            "sample_sha256",
            "centers_f32_sha256",
        ] {
            ensure!(
                !fit[field].is_null() && fit[field] == repeat[field],
                "Fit {field} changed for {name}"
            );
        }
        let assign = json_file(&format!("full-cloud/assign-{name}"))?;
        ensure!(
            fit["hosts"] == workers
                && [&fit, &repeat]
                    .iter()
                    .all(|run| run["fit_s"].as_f64().is_some_and(|t| t > 0.))
                && assign["assign_s"].as_f64().is_some_and(|t| t > 0.)
                && assign["hosts"] == workers
                && fit["iterations"] == 12
                && fit["sample"] == 131072
                && fit["lists"] == 1024
                && assign["rows"] == freeze["rows"]
                && assign["labels_sha256"] == freeze["labels_sha256"]
                && [&fit, &assign]
                    .iter()
                    .all(|v| v["centers_f32_sha256"] == freeze["centers_f32_sha256"])
                && (workers == 1 || fit["sample_sha256"] == data["fit"]["local"]["sample_sha256"]),
            "Build mismatch for {name}"
        );
        data["fit"][name] = fit;
        data["repeat"][name] = repeat;
        data["assign"][name] = assign;
    }
    for mode in MODES {
        data["paths"][mode] = curve(&sweep_file(mode))?;
    }
    verify_curves(&data["paths"])?;
    let payload = data.to_string().replace('<', "\\u003c");
    for (name, template) in [
        (
            "REPORT.html",
            include_str!("../scripts/report-template.html"),
        ),
        (
            "SLIDES.html",
            include_str!("../scripts/slides-template.html"),
        ),
        (
            "PRESENTATION.html",
            include_str!("../scripts/slides-template.html"),
        ),
    ] {
        fs::write(
            Path::new(name),
            template
                .replace(
                    "<!--STORY-->",
                    include_str!("../scripts/deck-template.html"),
                )
                .replace("/*RESULTS*/", &payload),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detects_partial_sweep_and_scan_disagreement() -> Result<()> {
        let mut curves = json!({});
        for mode in MODES {
            curves[mode] = curve(&sweep_file(mode))?;
        }
        verify_curves(&curves)?;
        let mut partial = curves.clone();
        partial["lpt4"]["16"] = Value::Null;
        ensure!(verify_curves(&partial).is_err());
        let mut altered_load = curves.clone();
        altered_load["lpt8b"]["64"]["mean_busiest"] = json!(1.);
        ensure!(verify_curves(&altered_load).is_err());
        curves["roundrobin8b"]["4"]["scan_sha256"] = json!("0".repeat(64));
        ensure!(verify_curves(&curves).is_err());
        Ok(())
    }
}

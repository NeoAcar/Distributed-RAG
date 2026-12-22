//! Local coded dimension splitting study. No writes to the course index.
mod bench;
mod cloud_eval;
mod global_spherical;
mod input;
mod interval;
mod layout;
mod search;
mod single;

use crate::{
    arrays,
    full::{D, LISTS, QUERIES},
};
use anyhow::{bail, ensure, Result};
use search::Scalar;
use serde_json::Value;
use std::{
    fs::{self, File},
    path::Path,
};

struct Queries {
    train: Vec<f32>,
    eval: Vec<f32>,
    labels: Vec<Value>,
}

fn queries(data: &Path) -> Result<Queries> {
    let paired = data.join("paired");
    let meta: Vec<Value> = serde_json::from_slice(&fs::read(paired.join("queries.json"))?)?;
    let (shape, q) = arrays::array::<f32>(File::open(paired.join("queries.npy"))?)?;
    ensure!(shape == [meta.len(), D], "Misaligned queries");
    let mut train = Vec::new();
    let mut eval = Vec::new();
    let mut labels = Vec::new();
    let mut ids = std::collections::HashSet::new();
    for (item, v) in meta.into_iter().zip(q.as_chunks::<D>().0) {
        ensure!(
            item["id"].as_i64().is_some_and(|id| ids.insert(id)),
            "Missing or duplicate query ID"
        );
        ensure!(
            (v.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 0.001,
            "Expected normalized queries"
        );
        match item["split"].as_str() {
            Some("validation") => train.extend_from_slice(v),
            Some("evaluation") => {
                eval.extend_from_slice(v);
                labels.push(item)
            }
            _ => bail!("Unexpected split"),
        }
    }
    ensure!(!train.is_empty() && labels.len() > 1, "Missing query split");
    Ok(Queries {
        train,
        eval,
        labels,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Method {
    Documents,
    Striped,
    Protected,
    Dimension,
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum Parity {
    Off,
    Recovery,
    Mean,
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pruning {
    Off,
    Norm,
    Bits(usize),
}
#[derive(Clone, Copy)]
struct Config {
    method: Method,
    permutation: &'static str,
    parity: Parity,
    pruning: Pruning,
}
impl Config {
    fn dimension(permutation: &'static str, parity: Parity, pruning: Pruning) -> Self {
        Self {
            method: Method::Dimension,
            permutation,
            parity,
            pruning,
        }
    }
    fn document(method: Method) -> Self {
        Self {
            method,
            permutation: "none",
            parity: if method == Method::Protected {
                Parity::Recovery
            } else {
                Parity::Off
            },
            pruning: Pruning::Off,
        }
    }
}

struct Options {
    workers: usize,
    probes: usize,
    queries: usize,
    repeats: usize,
    failures: Vec<Option<usize>>,
    configs: Vec<Config>,
    fp32: bool,
    integer: bool,
}

const HELP: &str = "distrag dim-study energy [--workers 2|4|8]   (default all)
distrag dim-study single|balance|pairs|missing|oracle [--workers 8] [--probes 64] [--queries 64|all]
distrag dim-study ivf-reference (8 workers, 64 probes, all queries)
distrag dim-study cosine-selection (8 workers, 64 probes, all queries)
distrag dim-study global-spherical build|baselines|old-baselines|suite|cosine|probes|cluster-evidence|15x|parity|parity-predict|fault-rewrite|reply-scan|reply-study|baseline-scan|fair-replies|grid-scan|geometry-score|projection-scan|projection-study
distrag dim-study probes (8 workers, all queries)
distrag dim-study estimates (8 workers, 64 probes, all queries)
distrag dim-study local-kmeans 1024|256 (8 workers, 64 probes, all queries)
distrag dim-study score-errors 1024|256 (8 workers, 64 probes, all queries)
distrag dim-study predict 256 (8 workers, 64 probes, all queries)
distrag dim-study spherical 256 (8 workers, 64 probes, all queries)
distrag dim-study euclidean 256 (8 workers, 64 probes, all queries)
distrag dim-study euclidean-predict|euclidean-spherical-predict 256
distrag dim-study cluster-geometry|euclidean-geometry (8 workers, 64 probes, all queries, local K=256)
distrag dim-study pairs --queries all [--workers 8]  (top 10 and 100, scripts/dim-truth.py)
distrag dim-study tcp-pack DIR | tcp-worker FILE IP:PORT | tcp-bench HOST:PORT ...
distrag dim-study suite [common options]
distrag dim-study bench [common options] [method options]

Common options (first value is default)
  --workers 8|4|2  --probes 64 (0 exhaustive)  --queries 64 (1..64)
  --precision int16|both|fp32  --failed none|all|parity|ID  --repeats 1

Method options
  --method dimension|documents|striped|protected
  --permutation learned|contiguous|magnitude|random
  --parity mean|recovery|off  --bits 0|2|4|8  --bounds off|norm

The suite compares document baselines and coded variants. Only int16 uses
pruning. An FP32 reference is always computed. Use both to also benchmark
the uncompressed FP32 methods (requires more memory).
Failures include a healthy control. IDs are zero-based. Output is JSON Lines.";

fn workers(s: &str) -> Result<usize> {
    let p = s.parse()?;
    ensure!(matches!(p, 2 | 4 | 8), "Expected 2, 4 or 8 workers");
    Ok(p)
}

fn options(args: &[String]) -> Result<Options> {
    let suite = args[0] == "suite";
    ensure!(suite || args[0] == "bench", "{HELP}");
    let (mut p, mut probes, mut n, mut repeats) = (8, 64, QUERIES, 1);
    let (mut failed, mut precision) = ("none", "int16");
    let mut method = Method::Dimension;
    let mut permutation = "learned";
    let mut parity = Parity::Mean;
    let mut bits = 0;
    let mut norm = false;
    let mut dim_options = false;
    ensure!(args.len() % 2 == 1, "{HELP}");
    for pair in args[1..].as_chunks::<2>().0 {
        let v = pair[1].as_str();
        match pair[0].as_str() {
            "--workers" => p = workers(v)?,
            "--probes" => probes = v.parse()?,
            "--queries" => n = v.parse()?,
            "--repeats" => repeats = v.parse()?,
            "--failed" => failed = v,
            "--precision" => precision = v,
            "--method" if !suite => {
                method = match v {
                    "dimension" => Method::Dimension,
                    "documents" => Method::Documents,
                    "striped" => Method::Striped,
                    "protected" => Method::Protected,
                    _ => bail!("{HELP}"),
                }
            }
            flag if !suite => {
                dim_options = true;
                match flag {
                    "--permutation" => {
                        permutation = layout::NAMES
                            .into_iter()
                            .find(|&x| x == v)
                            .ok_or_else(|| anyhow::anyhow!("Unknown permutation"))?
                    }
                    "--parity" => {
                        parity = match v {
                            "mean" => Parity::Mean,
                            "recovery" => Parity::Recovery,
                            "off" => Parity::Off,
                            _ => bail!("{HELP}"),
                        }
                    }
                    "--bits" => bits = v.parse()?,
                    "--bounds" => {
                        norm = match v {
                            "off" => false,
                            "norm" => true,
                            _ => bail!("{HELP}"),
                        }
                    }
                    _ => bail!("{HELP}"),
                }
            }
            _ => bail!("{HELP}"),
        }
    }
    ensure!(
        (1..=QUERIES).contains(&n) && probes <= LISTS && repeats > 0,
        "Invalid query, probe or repeat count"
    );
    ensure!(
        matches!(precision, "both" | "fp32" | "int16"),
        "Invalid precision"
    );
    ensure!(
        !dim_options || method == Method::Dimension,
        "Dimension options require dimension search"
    );
    ensure!(
        matches!(bits, 0 | 2 | 4 | 8) && !(norm && bits != 0),
        "Choose one pruning method"
    );
    ensure!(
        precision != "fp32" || (!norm && bits == 0),
        "Certificates require int16"
    );
    let mut failures = vec![None];
    match failed {
        "none" => (),
        "all" => failures.extend((0..=p).map(Some)),
        "parity" => failures.push(Some(p)),
        _ => {
            let w = failed.parse()?;
            ensure!(w < p, "Worker outside 0..{p}");
            failures.push(Some(w));
        }
    }
    let configs = if suite {
        let mut cases = vec![
            Config::document(Method::Documents),
            Config::document(Method::Striped),
            Config::document(Method::Protected),
            Config::dimension("contiguous", Parity::Off, Pruning::Off),
            Config::dimension("contiguous", Parity::Recovery, Pruning::Off),
            Config::dimension("contiguous", Parity::Mean, Pruning::Off),
            Config::dimension("learned", Parity::Mean, Pruning::Off),
            Config::dimension("learned", Parity::Mean, Pruning::Norm),
        ];
        for name in ["contiguous", "learned"] {
            for b in [2, 4, 8] {
                cases.push(Config::dimension(name, Parity::Mean, Pruning::Bits(b)));
            }
        }
        cases
    } else if method == Method::Dimension {
        let pruning = if norm {
            Pruning::Norm
        } else if bits == 0 {
            Pruning::Off
        } else {
            Pruning::Bits(bits)
        };
        vec![Config::dimension(permutation, parity, pruning)]
    } else {
        vec![Config::document(method)]
    };
    ensure!(
        failed != "parity" || configs.iter().any(|c| c.parity != Parity::Off),
        "This configuration has no parity worker"
    );
    Ok(Options {
        workers: p,
        probes,
        queries: n,
        repeats,
        failures,
        configs,
        fp32: precision != "int16",
        integer: precision != "fp32",
    })
}

fn single_options(args: &[String], available: usize) -> Result<(usize, usize, usize)> {
    ensure!(args.len() % 2 == 1, "{HELP}");
    let (mut p, mut n, mut probes) = (8, QUERIES, 64);
    for [flag, value] in args[1..].as_chunks::<2>().0 {
        match flag.as_str() {
            "--workers" => p = workers(value)?,
            "--probes" => probes = value.parse()?,
            "--queries" if value == "all" => n = available,
            "--queries" => n = value.parse()?,
            _ => bail!("{HELP}"),
        }
    }
    let max = available;
    ensure!(
        (1..=max).contains(&n) && probes <= LISTS,
        "Invalid query or probe count"
    );
    Ok((p, n, probes))
}

pub fn run(args: &[String]) -> Result<()> {
    let data = Path::new("data");
    match args.first().map(String::as_str) {
        None | Some("-h" | "--help" | "help") => println!("{HELP}"),
        Some("tcp-pack" | "tcp-worker" | "tcp-bench") => single::tcp::run(args)?,
        Some("global-spherical") => global_spherical::run(data, &args[1..])?,
        Some("cosine-selection") if args.len() == 1 => {
            let q = queries(data)?;
            let index = input::Input::open(
                data,
                Path::new("artifacts/cloud-mirror"),
                &q,
                8,
                64,
                q.labels.len(),
            )?;
            single::cosine_selection::run(data, &index, false, false)?;
        }
        Some("ivf-reference") if args.len() == 1 => {
            let q = queries(data)?;
            let index = input::Input::open(
                data,
                Path::new("artifacts/cloud-mirror"),
                &q,
                8,
                64,
                q.labels.len(),
            )?;
            single::ivf_reference(data, &index)?;
        }
        Some("cluster-geometry" | "euclidean-geometry") if args.len() == 1 => {
            let q = queries(data)?;
            let path = Path::new("artifacts/cloud-mirror");
            let index = input::Input::open(data, path, &q, 8, 64, q.labels.len())?;
            single::local_kmeans::geometry::run(data, &index, args[0] == "euclidean-geometry")?;
        }
        Some(
            "local-kmeans"
            | "score-errors"
            | "predict"
            | "spherical"
            | "euclidean"
            | "euclidean-predict"
            | "euclidean-spherical-predict",
        ) if args.len() == 2 => {
            let k: usize = args[1].parse()?;
            ensure!([1024, 256].contains(&k), "Use 1024 or 256 local clusters");
            let q = queries(data)?;
            let path = Path::new("artifacts/cloud-mirror");
            let index = input::Input::open(data, path, &q, 8, 64, q.labels.len())?;
            single::local_kmeans::run(data, &index, k, &args[0])?;
        }
        Some("estimates") if args.len() == 1 => {
            let q = queries(data)?;
            let path = Path::new("artifacts/cloud-mirror");
            let index = input::Input::open(data, path, &q, 8, 64, q.labels.len())?;
            single::estimates::run(data, &index, path)?;
        }
        Some("probes") if args.len() == 1 => {
            let q = queries(data)?;
            let path = Path::new("artifacts/cloud-mirror");
            let index = input::Input::open(data, path, &q, 8, 128, q.labels.len())?;
            single::probes::run(data, &index, path)?;
        }
        Some("cloud-pack" | "cloud-worker" | "cloud-bench") => {
            cloud_eval::run(&args[0], &args[1..])?;
        }
        Some("single" | "balance" | "pairs" | "missing" | "oracle") => {
            let q = queries(data)?;
            let (p, n, probes) = single_options(args, q.labels.len())?;
            let index =
                input::Input::open(data, Path::new("artifacts/cloud-mirror"), &q, p, probes, n)?;
            single::run(data, &index, p, &args[0])?;
        }
        Some("energy") => {
            let ps = match &args[1..] {
                [] => vec![2, 4, 8],
                [flag, p] if flag == "--workers" => vec![workers(p)?],
                _ => bail!("{HELP}"),
            };
            let q = queries(data)?;
            for p in ps {
                layout::report(&q.train, &q.eval, p)
            }
        }
        _ => {
            let opts = options(args)?;
            let q = queries(data)?;
            let index = input::Input::open(
                data,
                Path::new("artifacts/cloud-mirror"),
                &q,
                opts.workers,
                opts.probes,
                opts.queries,
            )?;
            bench::run(data, &index, &opts, &q.train)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(args: &str) -> Result<Options> {
        options(
            &args
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn expanded_retrieval_and_pairs_accept_all_queries() {
        let args =
            |mode: &str, n: &str| vec![mode.to_owned(), "--queries".to_owned(), n.to_owned()];
        assert_eq!(
            single_options(&args("pairs", "all"), 3490).unwrap(),
            (8, 3490, 64)
        );
        assert_eq!(single_options(&args("pairs", "512"), 3490).unwrap().1, 512);
        assert!(single_options(&args("pairs", "3491"), 3490).is_err());
        assert_eq!(
            single_options(&args("balance", "all"), 3490).unwrap().1,
            3490
        );
    }

    #[test]
    fn single_failure_selection_and_invalid_combinations() {
        let opts = parse("bench --workers 4 --failed all --bits 4 --probes 0").unwrap();
        assert_eq!(
            opts.failures,
            vec![None, Some(0), Some(1), Some(2), Some(3), Some(4)]
        );
        for args in [
            "bench --workers 16",
            "bench --workers 2 --failed 2",
            "bench --bits 3",
            "bench --failed parity --parity off",
            "bench --precision fp32 --bits 4",
            "bench --bounds norm --bits 8",
            "bench --method documents --parity mean",
            "bench --queries 65",
            "suite --probes 1025",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
    }
}
